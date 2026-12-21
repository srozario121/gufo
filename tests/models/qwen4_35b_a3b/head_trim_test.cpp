#include "src/families/qwen/qwen4exp_engine/head_trim.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/runtime/quant/ggml_dequant.hpp"

namespace q4 = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr float kInf = std::numeric_limits<float>::infinity();

// Qwen4-35B-A3B's vocabulary (tokenizer_config.json): 248,320 rows, the 33
// added tokens from 248,044; <tool_call> is 248,058 and </tool_call> 248,059.
constexpr std::uint32_t kQwen4Vocab = 248320;
constexpr std::int32_t kFirstAdded = 248044;
constexpr std::int32_t kAdded = 33;
constexpr std::int32_t kToolCall = 248058;
constexpr std::int32_t kToolCallEnd = 248059;
constexpr std::int32_t kImEnd = 248046;

constexpr std::size_t kCols = 512;

// The two head formats the trim reads in their GGUF rows: Q6_K (UD-Q4_K_XL;
// 256 values per 210-byte block: ql 128, qh 64, scales 16, d f16 at 208) and
// Q8_0 (UD-Q8_K_XL; 32 values per 34-byte block: d f16 at 0, then 32 int8).
struct HeadFormat {
  const char* name;
  std::size_t block_values;
  std::size_t block_bytes;
  std::size_t scale_offset;
  void (*dequantize)(const void*, float*, std::size_t);
  [[nodiscard]] std::size_t RowBytes() const {
    return kCols / block_values * block_bytes;
  }
};
const HeadFormat kQ6K{"Q6_K", 256, 210, 208, gufo::quant::DequantizeQ6_K};
const HeadFormat kQ8_0{"Q8_0", 32, 34, 0, gufo::quant::DequantizeQ8_0};

// A SYNTHETIC head, test data only: random codes and scales, and a small
// finite f16 block scale.
std::vector<std::uint8_t> SyntheticHead(const HeadFormat& f,
                                        std::uint32_t rows,
                                        std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<std::uint8_t> head(std::size_t{rows} * f.RowBytes());
  for (auto& b : head)
    b = static_cast<std::uint8_t>(byte(rng));
  for (std::size_t block = 0; block < head.size() / f.block_bytes; ++block) {
    // d = 2^-10 * (1 + mantissa/1024): exponent field 5 (biased 15).
    const std::uint16_t d =
        static_cast<std::uint16_t>((5u << 10) | (byte(rng) << 2));
    std::memcpy(head.data() + block * f.block_bytes + f.scale_offset, &d,
                sizeof(d));
  }
  return head;
}

// The scalar oracle of one head row: dequantize, then a double-precision dot.
float RowDot(const HeadFormat& f, const std::uint8_t* row,
             std::span<const float> x) {
  std::array<float, kCols> w{};
  f.dequantize(row, w.data(), kCols);
  double acc = 0.0;
  for (std::size_t i = 0; i < kCols; ++i)
    acc += static_cast<double>(w[i]) * x[i];
  return static_cast<float>(acc);
}

std::vector<float> Project(const HeadFormat& f, const std::uint8_t* head,
                           std::uint32_t rows, std::span<const float> x) {
  std::vector<float> out(rows);
  for (std::uint32_t r = 0; r < rows; ++r)
    out[r] = RowDot(f, head + std::size_t{r} * f.RowBytes(), x);
  return out;
}

}  // namespace

// The set is sorted, deduplicated and clipped to the vocabulary; the special
// tokens join it; the compact copy is padded to a whole tile.
void CheckPlan() {
  const std::vector<std::int32_t> set{500, 3, 3, -1, 1000, 77, 5000};
  const std::vector<std::int32_t> special{999, 77, 998};
  const auto plan = q4::PlanHeadTrim(1000, set, special);
  Require(plan.from_set == 3, "distinct in-range set IDs");
  Require(plan.added_special == 2, "special tokens the set lacks");
  Require((plan.ids == std::vector<std::int32_t>{3, 77, 500, 998, 999}),
          "ascending compact rows");
  for (std::size_t row = 0; row < plan.ids.size(); ++row)
    Require(plan.inverse[static_cast<std::size_t>(plan.ids[row])] ==
                static_cast<std::int32_t>(row),
            "inverse maps back to the compact row");
  Require(plan.inverse[4] == -1 && plan.inverse[0] == -1, "unscored rows");
  Require(plan.padded_rows == q4::kHeadTrimRowAlign, "padded to a tile");
}

// Every control token, <tool_call> and the stop token are scored even when the
// set file leaves them out (the engine passes the tokenizer's special and stop
// tokens as `special`).
void CheckControlTokensAlwaysScored() {
  std::vector<std::int32_t> set;
  for (std::int32_t id = 0; id < 4096; ++id)
    set.push_back(id);
  std::vector<std::int32_t> special;
  for (std::int32_t id = kFirstAdded; id < kFirstAdded + kAdded; ++id)
    special.push_back(id);
  const auto plan = q4::PlanHeadTrim(kQwen4Vocab, set, special);
  Require(plan.added_special == static_cast<std::size_t>(kAdded),
          "all added tokens join the set");
  for (const auto id : {kToolCall, kToolCallEnd, kImEnd})
    Require(plan.inverse[static_cast<std::size_t>(id)] >= 0,
            "<tool_call>, </tool_call> and <|im_end|> are scored");
  Require(plan.inverse[kFirstAdded + kAdded] == -1,
          "an unused padding id stays unscored");
  // A logit row whose best token is <tool_call> keeps it after the trim.
  std::vector<float> scored(plan.ids.size(), 0.0F);
  scored[static_cast<std::size_t>(plan.inverse[kToolCall])] = 9.0F;
  std::vector<float> full(kQwen4Vocab);
  q4::HeadTrimExpand(scored, plan.inverse, full);
  Require(std::max_element(full.begin(), full.end()) - full.begin() ==
              kToolCall,
          "<tool_call> stays the argmax");
}

// The runs cover the set exactly, and the gathered compact head projects to
// the same bits as the full head on every scored row; expanded logits are
// -infinity elsewhere.
void CheckCompactRowsBitIdentical(const HeadFormat& f) {
  constexpr std::uint32_t kRows = 3000;
  const std::size_t kRowBytes = f.RowBytes();
  const auto head = SyntheticHead(f, kRows, 1);
  std::vector<std::int32_t> set;
  std::mt19937 rng(7);
  for (std::int32_t id = 0; id < static_cast<std::int32_t>(kRows); ++id)
    if (id < 400 || rng() % 3 == 0)
      set.push_back(id);
  const std::vector<std::int32_t> special{2990, 2999};
  const auto plan = q4::PlanHeadTrim(kRows, set, special);
  const auto runs = q4::HeadTrimRuns(plan.ids);
  std::size_t covered = 0;
  for (const auto& run : runs) {
    for (std::uint32_t k = 0; k < run.count; ++k)
      Require(plan.ids[run.compact_row + k] == run.first_id +
                                                   static_cast<std::int32_t>(k),
              "a run maps consecutive ids to consecutive compact rows");
    covered += run.count;
  }
  Require(covered == plan.ids.size(), "the runs cover every scored id");
  Require(runs.front().first_id == 0 && runs.front().count >= 400,
          "a contiguous range is one run");

  std::vector<std::uint8_t> compact(std::size_t{plan.padded_rows} * kRowBytes);
  q4::HeadTrimGather(head.data(), kRowBytes, runs, plan.padded_rows,
                     compact.data());
  for (std::size_t r = plan.ids.size(); r < plan.padded_rows; ++r)
    for (std::size_t b = 0; b < kRowBytes; ++b)
      Require(compact[r * kRowBytes + b] == 0, "padding rows are zero");
  Require(kRowBytes == (f.block_bytes == 34 ? 544u : 420u),
          "the row size of the format (Q8_0 2048 wide: 2176 B, Q6_K 1680 B)");

  std::vector<float> x(kCols);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  for (auto& v : x)
    v = normal(rng);
  const auto full = Project(f, head.data(), kRows, x);
  const auto scored = Project(f, compact.data(), plan.padded_rows, x);
  Require(std::any_of(full.begin(), full.end(),
                      [](float v) { return v != 0.0F; }),
          "the synthetic head projects to non-zero logits");
  std::vector<float> expanded(kRows);
  q4::HeadTrimExpand(scored, plan.inverse, expanded);
  for (std::uint32_t id = 0; id < kRows; ++id) {
    if (plan.inverse[id] < 0) {
      Require(expanded[id] == -kInf, "an unscored token is -infinity");
      continue;
    }
    Require(std::memcmp(&expanded[id], &full[id], sizeof(float)) == 0,
            "a scored row's logit is bit-identical to the full head's");
  }

  // The fallback gives the full head's row back, with or without skipping the
  // scored rows.
  for (const bool skip : {false, true}) {
    std::vector<float> row = expanded;
    q4::HeadTrimFallbackRow(full, plan.inverse, skip, row);
    Require(std::memcmp(row.data(), full.data(), kRows * sizeof(float)) == 0,
            "a fallback row equals the full head bit for bit");
  }
}

void CheckThreshold() {
  const std::vector<float> confident{10.0F, 0.0F, 0.0F, 0.0F};
  const float p = q4::HeadTrimTopProbability(confident);
  Require(p > 0.99F && p <= 1.0F, "a dominant row is confident");
  const std::vector<float> flat{1.0F, 1.0F, 1.0F, 1.0F};
  Require(std::fabs(q4::HeadTrimTopProbability(flat) - 0.25F) < 1e-6F,
          "a flat row of four has top probability 1/4");
  Require(!q4::HeadTrimNeedsFallback(p, 0.25F), "confident: no fallback");
  Require(q4::HeadTrimNeedsFallback(0.2F, 0.25F), "under 0.25: fallback");
  Require(!q4::HeadTrimNeedsFallback(0.25F, 0.25F),
          "at the threshold: no fallback");
  Require(!q4::HeadTrimNeedsFallback(0.01F, 0.0F), "threshold 0: never");
  Require(q4::HeadTrimNeedsFallback(q4::HeadTrimTopProbability(
                                        std::vector<float>{NAN, 1.0F}),
                                    0.25F),
          "a NaN row falls back");
  Require(q4::HeadTrimNeedsFallback(
              q4::HeadTrimTopProbability(std::vector<float>{-kInf, -kInf}),
              0.25F),
          "a row with no finite logit falls back");
  Require(q4::HeadTrimNeedsFallback(1.0F - 1e-7F, 1.0F),
          "threshold 1.0 flags every row short of certainty");
}

// Only an unflagged mismatching row ends a greedy chain; the flags after it
// are cleared, its own flag and the ones before it stay.
void CheckDiscardAware() {
  {
    std::vector<std::int32_t> flags{0, 1, 0, 1, 1};
    const std::vector<std::int32_t> argmax{10, 11, 99, 13, 14};
    const std::vector<std::int32_t> next{10, 11, 12, 13, -1};
    Require(q4::HeadTrimDiscardScan(flags, argmax, next) == 2,
            "two flags past the rejection are cleared");
    Require((flags == std::vector<std::int32_t>{0, 1, 0, 0, 0}),
            "the flags before the rejection stay");
  }
  {
    std::vector<std::int32_t> flags{1, 0, 1};
    const std::vector<std::int32_t> argmax{99, 5, 6};
    const std::vector<std::int32_t> next{4, 5, -1};
    Require(q4::HeadTrimDiscardScan(flags, argmax, next) == 0,
            "a flagged mismatch is uncertain and ends nothing");
    Require((flags == std::vector<std::int32_t>{1, 0, 1}), "flags unchanged");
  }
  {
    std::vector<std::int32_t> flags{0, 1};
    const std::vector<std::int32_t> argmax{-1, 3};
    const std::vector<std::int32_t> next{7, -1};
    Require(q4::HeadTrimDiscardScan(flags, argmax, next) == 0,
            "a row with no scored argmax ends nothing");
  }
}

// Skip-scored reads exactly the complement of the compact set.
void CheckSkipScored() {
  const auto plan = q4::PlanHeadTrim(20, std::vector<std::int32_t>{1, 2, 5},
                                     std::vector<std::int32_t>{19});
  const auto unscored = q4::HeadTrimUnscoredIds(plan.inverse);
  Require(unscored.size() + plan.ids.size() == 20, "a partition of the vocab");
  for (const auto id : unscored)
    Require(plan.inverse[static_cast<std::size_t>(id)] < 0,
            "only unscored ids are read again");
  Require(unscored.front() == 0 && unscored.back() == 18,
          "ascending, and the special token is not re-read");
}

int main() {
  try {
    CheckPlan();
    CheckControlTokensAlwaysScored();
    CheckCompactRowsBitIdentical(kQ6K);
    CheckCompactRowsBitIdentical(kQ8_0);
    CheckThreshold();
    CheckDiscardAware();
    CheckSkipScored();
  } catch (const std::exception& e) {
    std::cerr << "qwen4_35b_a3b head_trim_test: " << e.what() << '\n';
    return 1;
  }
  std::cout << "qwen4_35b_a3b head_trim_test: ok\n";
  return 0;
}
