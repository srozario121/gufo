// The decode-width projection over packed F16 rows (f16_pack.hpp,
// SmallGemmPacked) against the same projection over the F16 rows themselves
// (SmallGemm, WeightType::kF16): the packed form rebuilds each weight as the
// float its F16 value widens to and keeps the lane mapping and accumulation
// order, so both must produce the same bytes at every token count (1-16:
// the one-row sixteen-step launch, the four-step ones and the grouped
// eight-row launch with its tail). The rows carry what the format has to
// survive: zeros of both signs, F16 subnormals, values that force a raw
// block (more than 14 binades below a block's largest, and mantissas a BF16
// value cannot have), and whole raw rows. Before the device runs, the host
// decode of the packed copy is checked against every weight. Also: the packed
// pair launch against the pair launch on the F16 rows, and the shift switch
// (GUFO_F16_SHIFT_DECODE) on against off for SmallGemm, the pair launch and
// the fused router with its selection.
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/f16_pack.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

namespace {

namespace q = gufo::models::qwen4exp::rocm;
namespace m4 = gufo::models::qwen4exp;

int failures = 0;

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

std::uint32_t Next(std::uint32_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

void* Upload(const void* host, std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  CheckHip(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice), "hipMemcpy");
  return p;
}

/// An F16 value that came from a BF16 one of magnitude about 2^exponent.
std::uint16_t Bf16Half(std::uint32_t* seed, int exponent) {
  const std::uint32_t mantissa = Next(seed) & 0x7FU;
  const std::uint32_t sign = Next(seed) & 1U;
  const std::uint32_t bits = (sign << 31) |
                             (static_cast<std::uint32_t>(exponent + 127) << 23) |
                             (mantissa << 16);
  return std::bit_cast<std::uint16_t>(
      static_cast<_Float16>(std::bit_cast<float>(bits)));
}

/// Rows of weights near 2^-6 with the cases the packed form must carry.
std::vector<std::uint16_t> Weights(std::size_t rows, std::size_t k,
                                   std::uint32_t seed) {
  std::vector<std::uint16_t> w(rows * k);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = Bf16Half(&seed, -6 - static_cast<int>(Next(&seed) % 6));
  const auto at = [&](std::size_t row, std::size_t col) -> std::uint16_t& {
    return w[(row % rows) * k + col % k];
  };
  at(0, 3) = 0x0000;                    // +0
  at(0, 37) = 0x8000;                   // -0
  at(1, 5) = Bf16Half(&seed, -17);      // an F16 subnormal, within 14 binades
  at(1, 70) = Bf16Half(&seed, -19);
  at(2, 9) = Bf16Half(&seed, -24);      // below the range: a raw block
  at(2, 200) = 0x3555;                  // ten mantissa bits: a raw block
  at(3, 64) = 0x0001;                   // the smallest subnormal: raw
  for (std::size_t c = 0; c < 32; ++c)  // a block of zeros only
    at(4, 96 + c) = c % 2 == 0 ? 0x0000 : 0x8000;
  if (rows >= 64) {  // a whole row of raw blocks, within the reserve
    for (std::size_t c = 0; c < k; c += 32)
      at(5, c) = 0x3555;
  }
  // Large values beside small ones in one block.
  at(6, 130) = Bf16Half(&seed, 3);
  at(6, 131) = Bf16Half(&seed, -11);
  return w;
}

void Case(std::uint32_t rows, std::uint32_t k, std::uint32_t seed) {
  const std::vector<std::uint16_t> w = Weights(rows, k, seed);
  std::vector<std::uint8_t> packed(m4::PackedF16Bytes(rows, k));
  const auto used = m4::PackF16Rows(w.data(), rows, k, packed.data());
  if (!used) {
    std::fprintf(stderr, "%ux%u: the rows did not pack\n", rows, k);
    ++failures;
    return;
  }
  // The host decode of every weight.
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t i = 0; i < k; ++i) {
      if (m4::PackedF16Bits(packed.data(), rows, k, row, i) !=
          m4::F16Bits(w[row * k + i])) {
        std::fprintf(stderr, "%ux%u: host decode differs at row %zu col %zu\n",
                     rows, k, row, i);
        ++failures;
        return;
      }
    }
  }
  constexpr std::uint32_t kMaxTokens = 16;
  std::vector<float> x(std::size_t{kMaxTokens} * k);
  std::uint32_t xs = seed ^ 0x9E3779B9U;
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(Next(&xs) % 4001) - 2000) / 1000.0F;
  void* dw = Upload(w.data(), w.size() * 2);
  void* dp = Upload(packed.data(), packed.size());
  void* dx = Upload(x.data(), x.size() * 4);
  const std::size_t out_bytes = std::size_t{kMaxTokens} * rows * 4;
  void* da = nullptr;
  void* db = nullptr;
  CheckHip(hipMalloc(&da, out_bytes), "hipMalloc");
  CheckHip(hipMalloc(&db, out_bytes), "hipMalloc");
  std::vector<std::uint8_t> ha(out_bytes);
  std::vector<std::uint8_t> hb(out_bytes);
  for (std::uint32_t tokens = 1; tokens <= kMaxTokens; ++tokens) {
    const std::size_t bytes = std::size_t{tokens} * rows * 4;
    CheckHip(hipMemset(da, 0xA5, out_bytes), "hipMemset");
    CheckHip(hipMemset(db, 0x5A, out_bytes), "hipMemset");
    q::SmallGemm(dw, q::WeightType::kF16, static_cast<const float*>(dx),
                 static_cast<float*>(da), tokens, rows, k, nullptr);
    if (!q::SmallGemmPacked(dp, static_cast<const float*>(dx),
                            static_cast<float*>(db), tokens, rows, k,
                            nullptr)) {
      std::fprintf(stderr, "%ux%u: the packed route refused %u tokens\n", rows,
                   k, tokens);
      ++failures;
      continue;
    }
    CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
    CheckHip(hipMemcpy(ha.data(), da, bytes, hipMemcpyDeviceToHost), "read");
    CheckHip(hipMemcpy(hb.data(), db, bytes, hipMemcpyDeviceToHost), "read");
    if (std::memcmp(ha.data(), hb.data(), bytes) != 0) {
      std::fprintf(stderr, "%ux%u: %u tokens differ from the F16 rows\n", rows,
                   k, tokens);
      ++failures;
    }
  }
  std::printf("%ux%u: %zu raw block(s) of %zu\n", rows, k, *used,
              std::size_t{rows} * (k / 32));
  CheckHip(hipFree(dw), "hipFree");
  CheckHip(hipFree(dp), "hipFree");
  CheckHip(hipFree(dx), "hipFree");
  CheckHip(hipFree(da), "hipFree");
  CheckHip(hipFree(db), "hipFree");
}

/// One decode row of two projections of one input: the packed pair launch
/// against the pair launch on the F16 rows (the shared expert's gate and up).
void PairCase(std::uint32_t rows, std::uint32_t k, std::uint32_t seed) {
  const std::vector<std::uint16_t> wa = Weights(rows, k, seed);
  const std::vector<std::uint16_t> wb = Weights(rows, k, seed + 101U);
  std::vector<std::uint8_t> pa(m4::PackedF16Bytes(rows, k));
  std::vector<std::uint8_t> pb(m4::PackedF16Bytes(rows, k));
  if (!m4::PackF16Rows(wa.data(), rows, k, pa.data()) ||
      !m4::PackF16Rows(wb.data(), rows, k, pb.data())) {
    std::fprintf(stderr, "pair %ux%u: the rows did not pack\n", rows, k);
    ++failures;
    return;
  }
  std::vector<float> x(k);
  std::uint32_t xs = seed ^ 0x51ED270BU;
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(Next(&xs) % 4001) - 2000) / 1000.0F;
  void* da = Upload(wa.data(), wa.size() * 2);
  void* db = Upload(wb.data(), wb.size() * 2);
  void* dpa = Upload(pa.data(), pa.size());
  void* dpb = Upload(pb.data(), pb.size());
  void* dx = Upload(x.data(), x.size() * 4);
  const std::size_t bytes = std::size_t{rows} * 4;
  void* out[4] = {};
  for (void*& o : out) {
    CheckHip(hipMalloc(&o, bytes), "hipMalloc");
    CheckHip(hipMemset(o, 0x3C, bytes), "hipMemset");
  }
  const auto* fx = static_cast<const float*>(dx);
  const bool plain = q::SmallGemmPair(
      da, db, q::WeightType::kF16, fx, static_cast<float*>(out[0]),
      static_cast<float*>(out[1]), 1, rows, rows, k, nullptr);
  const bool packed = q::SmallGemmPairPacked(
      dpa, dpb, fx, static_cast<float*>(out[2]), static_cast<float*>(out[3]), 1,
      rows, rows, k, nullptr);
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  std::vector<std::uint8_t> host[4];
  for (int i = 0; i < 4; ++i) {
    host[i].resize(bytes);
    CheckHip(hipMemcpy(host[i].data(), out[i], bytes, hipMemcpyDeviceToHost),
             "read");
  }
  if (!plain || !packed || host[0] != host[2] || host[1] != host[3]) {
    std::fprintf(stderr, "pair %ux%u: the packed pair differs\n", rows, k);
    ++failures;
  }
  if (q::SmallGemmPairPacked(dpa, dpb, fx, static_cast<float*>(out[2]),
                             static_cast<float*>(out[3]), 2, rows, rows, k,
                             nullptr)) {
    std::fprintf(stderr, "the packed pair took two rows\n");
    ++failures;
  }
  for (void* p : {da, db, dpa, dpb, dx, out[0], out[1], out[2], out[3]})
    CheckHip(hipFree(p), "hipFree");
}

/// The shift switch: SmallGemm and the pair launch over plain F16 rows with
/// the floats rebuilt by shifts against the same launches with the
/// conversion, at 1-16 rows; and the fused router with its selection.
void ShiftCase(std::uint32_t rows, std::uint32_t k, std::uint32_t seed) {
  const std::vector<std::uint16_t> w = Weights(rows, k, seed);
  constexpr std::uint32_t kMaxTokens = 16;
  std::vector<float> x(std::size_t{kMaxTokens} * k);
  std::uint32_t xs = seed ^ 0x2545F491U;
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(Next(&xs) % 4001) - 2000) / 1000.0F;
  void* dw = Upload(w.data(), w.size() * 2);
  void* dx = Upload(x.data(), x.size() * 4);
  const auto* fx = static_cast<const float*>(dx);
  const std::size_t out_bytes = std::size_t{kMaxTokens} * rows * 4;
  void* out[2] = {};
  for (void*& o : out)
    CheckHip(hipMalloc(&o, out_bytes), "hipMalloc");
  std::vector<std::uint8_t> host[2];
  for (std::uint32_t tokens = 1; tokens <= kMaxTokens; ++tokens) {
    const std::size_t bytes = std::size_t{tokens} * rows * 4;
    for (int on = 0; on < 2; ++on) {
      q::SetF16ShiftDecode(on == 1);
      CheckHip(hipMemset(out[on], on == 1 ? 0x77 : 0x11, out_bytes), "memset");
      q::SmallGemm(dw, q::WeightType::kF16, fx, static_cast<float*>(out[on]),
                   tokens, rows, k, nullptr);
      CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
      host[on].resize(bytes);
      CheckHip(hipMemcpy(host[on].data(), out[on], bytes,
                         hipMemcpyDeviceToHost),
               "read");
    }
    if (host[0] != host[1]) {
      std::fprintf(stderr, "shift %ux%u: %u tokens differ\n", rows, k, tokens);
      ++failures;
    }
  }
  // The pair launch (one row).
  void* pair[4] = {};
  for (void*& o : pair) {
    CheckHip(hipMalloc(&o, std::size_t{rows} * 4), "hipMalloc");
    CheckHip(hipMemset(o, 0, std::size_t{rows} * 4), "hipMemset");
  }
  for (int on = 0; on < 2; ++on) {
    q::SetF16ShiftDecode(on == 1);
    (void)q::SmallGemmPair(dw, dw, q::WeightType::kF16, fx,
                           static_cast<float*>(pair[2 * on]),
                           static_cast<float*>(pair[2 * on + 1]), 1, rows, rows,
                           k, nullptr);
  }
  CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
  std::vector<std::uint8_t> ph[4];
  for (int i = 0; i < 4; ++i) {
    ph[i].resize(std::size_t{rows} * 4);
    CheckHip(hipMemcpy(ph[i].data(), pair[i], ph[i].size(),
                       hipMemcpyDeviceToHost),
             "read");
  }
  if (ph[0] != ph[2] || ph[1] != ph[3]) {
    std::fprintf(stderr, "shift %ux%u: the pair launch differs\n", rows, k);
    ++failures;
  }
  q::SetF16ShiftDecode(false);
  for (void* p : {dw, dx, out[0], out[1], pair[0], pair[1], pair[2], pair[3]})
    CheckHip(hipFree(p), "hipFree");
}

/// The fused router (projection, then top-k) with the shift switch on and
/// off: the same logits, expert ids and weights.
void RouterShiftCase(std::uint32_t experts, std::uint32_t k,
                     std::uint32_t seed) {
  const std::uint32_t rows = experts + 1;  // the shared-expert gate row
  const std::vector<std::uint16_t> w = Weights(rows, k, seed);
  constexpr std::uint32_t kTopK = 8;
  std::vector<float> x(std::size_t{8} * k);
  std::uint32_t xs = seed ^ 0x6C8E9CF5U;
  for (float& v : x)
    v = static_cast<float>(static_cast<int>(Next(&xs) % 4001) - 2000) / 1000.0F;
  void* dw = Upload(w.data(), w.size() * 2);
  void* dx = Upload(x.data(), x.size() * 4);
  void* state = nullptr;
  CheckHip(hipMalloc(&state, q::RouterFusedStateBytes()), "hipMalloc");
  CheckHip(hipMemset(state, 0, q::RouterFusedStateBytes()), "hipMemset");
  const std::size_t logit_bytes = std::size_t{8} * rows * 4;
  const std::size_t pick_bytes = std::size_t{8} * kTopK * 4;
  for (std::uint32_t tokens = 1; tokens <= 8; ++tokens) {
    std::vector<std::uint8_t> got[2][3];
    bool ran = true;
    for (int on = 0; on < 2; ++on) {
      q::SetF16ShiftDecode(on == 1);
      void* logits = nullptr;
      void* ids = nullptr;
      void* weights = nullptr;
      CheckHip(hipMalloc(&logits, logit_bytes), "hipMalloc");
      CheckHip(hipMalloc(&ids, pick_bytes), "hipMalloc");
      CheckHip(hipMalloc(&weights, pick_bytes), "hipMalloc");
      CheckHip(hipMemset(logits, 0, logit_bytes), "hipMemset");
      CheckHip(hipMemset(ids, 0, pick_bytes), "hipMemset");
      CheckHip(hipMemset(weights, 0, pick_bytes), "hipMemset");
      ran = ran && q::RouterFused(dw, q::WeightType::kF16,
                                  static_cast<const float*>(dx),
                                  static_cast<float*>(logits),
                                  static_cast<std::int32_t*>(ids),
                                  static_cast<float*>(weights), tokens, rows, k,
                                  experts, kTopK, state, nullptr);
      CheckHip(hipDeviceSynchronize(), "hipDeviceSynchronize");
      void* src[3] = {logits, ids, weights};
      const std::size_t size[3] = {logit_bytes, pick_bytes, pick_bytes};
      for (int i = 0; i < 3; ++i) {
        got[on][i].resize(size[i]);
        CheckHip(hipMemcpy(got[on][i].data(), src[i], size[i],
                           hipMemcpyDeviceToHost),
                 "read");
        CheckHip(hipFree(src[i]), "hipFree");
      }
    }
    if (!ran || got[0][0] != got[1][0] || got[0][1] != got[1][1] ||
        got[0][2] != got[1][2]) {
      std::fprintf(stderr, "router shift %ux%u: %u tokens differ\n", rows, k,
                   tokens);
      ++failures;
    }
  }
  q::SetF16ShiftDecode(false);
  for (void* p : {dw, dx, state})
    CheckHip(hipFree(p), "hipFree");
}

/// Host only: a tensor whose raw blocks exceed the reserve is not packed, and
/// a K that is not whole four-step passes is refused by the route.
void RefusalCases() {
  const std::size_t rows = 8;
  const std::size_t k = 512;
  std::vector<std::uint16_t> w(rows * k, 0x3555);  // every block raw
  std::vector<std::uint8_t> packed(m4::PackedF16Bytes(rows, k));
  if (m4::PackF16Rows(w.data(), rows, k, packed.data())) {
    std::fprintf(stderr, "rows past the raw reserve packed\n");
    ++failures;
  }
  float x = 0.0F;
  float out = 0.0F;
  if (q::SmallGemmPacked(packed.data(), &x, &out, 1, 1, 96, nullptr)) {
    std::fprintf(stderr, "the packed route took K = 96\n");
    ++failures;
  }
}

}  // namespace

int main() try {
  RefusalCases();
  Case(2048, 4096, 11U);   // SSM output: sixteen steps at one token
  Case(2304, 2048, 12U);   // 2048+ rows, K one whole sixteen-step pass
  Case(513, 2560, 13U);    // K whole four-step passes only, a partial block
  Case(64, 512, 14U);      // the narrowest K the route takes
  Case(7, 1024, 15U);      // fewer rows than a launch block
  PairCase(512, 2048, 21U);   // the shared expert's gate and up
  PairCase(640, 2560, 22U);
  ShiftCase(2048, 4096, 31U);  // sixteen steps at one token
  ShiftCase(513, 2560, 32U);   // four steps
  ShiftCase(96, 768, 33U);     // two whole steps
  ShiftCase(7, 100, 34U);      // the bounds-checked path
  RouterShiftCase(256, 2048, 41U);
  RouterShiftCase(512, 2560, 42U);
  if (failures != 0) {
    std::fprintf(stderr, "%d packed projection check(s) failed\n", failures);
    return 1;
  }
  std::printf("packed projection: every token count matches the F16 rows\n");
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}
