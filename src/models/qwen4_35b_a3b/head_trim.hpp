#ifndef GUFO_MODELS_QWEN4_35B_A3B_HEAD_TRIM_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_HEAD_TRIM_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

namespace gufo::models::qwen4_35b_a3b {

/// Trimmed target output head (--vocab-trim-set), the Qwen4 port of the
/// Flash-Next extension's head trim. The target head scores only the rows of a
/// token-ID set, gathered once at load into a compact device copy of the head
/// the executor projects (DeviceModel::head_trim_source: the Q6_K head of
/// UD-Q4_K_XL, or the Q8_0 head of UD-Q8_K_XL). Every other token is
/// "not a candidate" (logit -infinity) for the argmax, the sampler, penalties
/// and logit_bias. When the best probability over the scored rows is below a
/// threshold, that row re-runs the full head, so its token is chosen over the
/// whole vocabulary. The MTP draft keeps its own tables (draft_vocab.hpp): only
/// the target head is trimmed.
///
/// A scored row's logits are bit-identical to the full head's: the compact
/// copy holds the same bytes and the projection computes each weight row on
/// its own (one wave per row: mul_mat_vec_q6k_dense, or for Q8_0 the vector
/// GEMV the full head runs at up to eight rows; wider Q8_0 calls keep the full
/// head). The trim is still not
/// lossless: a confident winner outside the set is not caught by the fallback.
inline constexpr float kHeadTrimDefaultThreshold = 0.5F;

/// Compact rows are padded to a multiple of this. Padding rows are zero and
/// never read back.
inline constexpr std::uint32_t kHeadTrimRowAlign = 256;

/// Most logit rows one head projection can flag: a wide verification chain
/// (Executor::kWideRows) or a decode batch of 8 sessions by 8 rows.
inline constexpr std::uint32_t kHeadTrimMaxRows = 64;

struct HeadTrimPlan {
  /// Compact row -> token ID, ascending.
  std::vector<std::int32_t> ids;
  /// Token ID -> compact row, -1 for a row that is not scored.
  std::vector<std::int32_t> inverse;
  /// Compact rows including padding.
  std::uint32_t padded_rows{0};
  std::size_t from_set{0};       ///< distinct in-range IDs of the set file
  std::size_t added_special{0};  ///< special tokens the set did not list
};

/// `set` is the parsed ID file, `special` the vocabulary's special tokens
/// (chat, thinking and tool-call markers such as <tool_call>, and the stop
/// tokens), which are always scored: a head without the stop token could never
/// end a turn, and one without <tool_call> could never call a tool. IDs
/// outside [0, vocab) are ignored.
[[nodiscard]] inline HeadTrimPlan PlanHeadTrim(
    std::uint32_t vocab, std::span<const std::int32_t> set,
    std::span<const std::int32_t> special) {
  HeadTrimPlan plan;
  plan.inverse.assign(vocab, -1);
  std::vector<bool> in(vocab, false);
  for (const auto id : set) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= vocab ||
        in[static_cast<std::size_t>(id)])
      continue;
    in[static_cast<std::size_t>(id)] = true;
    ++plan.from_set;
  }
  for (const auto id : special) {
    if (id < 0 || static_cast<std::uint32_t>(id) >= vocab ||
        in[static_cast<std::size_t>(id)])
      continue;
    in[static_cast<std::size_t>(id)] = true;
    ++plan.added_special;
  }
  for (std::uint32_t id = 0; id < vocab; ++id) {
    if (!in[id])
      continue;
    plan.inverse[id] = static_cast<std::int32_t>(plan.ids.size());
    plan.ids.push_back(static_cast<std::int32_t>(id));
  }
  const auto rows = static_cast<std::uint32_t>(plan.ids.size());
  plan.padded_rows =
      (rows + kHeadTrimRowAlign - 1) / kHeadTrimRowAlign * kHeadTrimRowAlign;
  return plan;
}

/// One contiguous run of the compact copy: token IDs [first_id, first_id +
/// count) land in compact rows [compact_row, compact_row + count).
struct HeadTrimRun {
  std::int32_t first_id{0};
  std::uint32_t compact_row{0};
  std::uint32_t count{0};
};

/// The copies that build the compact head from `ids` (ascending): one per run
/// of consecutive token IDs, so the load gathers whole row ranges.
[[nodiscard]] inline std::vector<HeadTrimRun> HeadTrimRuns(
    std::span<const std::int32_t> ids) {
  std::vector<HeadTrimRun> runs;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (!runs.empty() &&
        runs.back().first_id + static_cast<std::int32_t>(runs.back().count) ==
            ids[i]) {
      ++runs.back().count;
      continue;
    }
    runs.push_back({ids[i], static_cast<std::uint32_t>(i), 1});
  }
  return runs;
}

/// Host reference of the compact copy: `row_bytes` per row, padding rows zero.
inline void HeadTrimGather(const std::uint8_t* head, std::size_t row_bytes,
                           std::span<const HeadTrimRun> runs,
                           std::uint32_t padded_rows, std::uint8_t* compact) {
  std::memset(compact, 0, std::size_t{padded_rows} * row_bytes);
  for (const auto& run : runs)
    std::memcpy(compact + std::size_t{run.compact_row} * row_bytes,
                head + static_cast<std::size_t>(run.first_id) * row_bytes,
                std::size_t{run.count} * row_bytes);
}

/// The best probability over the scored rows, 1 / sum(exp(x - max)): the
/// device kernel's quantity, at temperature 1. NaN when a logit is NaN or no
/// row is finite.
[[nodiscard]] inline float HeadTrimTopProbability(
    std::span<const float> scored) {
  float maximum = -std::numeric_limits<float>::infinity();
  bool bad = false;
  for (const float v : scored) {
    if (std::isnan(v))
      bad = true;
    else
      maximum = std::max(maximum, v);
  }
  if (bad || !std::isfinite(maximum))
    return std::numeric_limits<float>::quiet_NaN();
  double sum = 0.0;
  for (const float v : scored)
    sum += std::exp(static_cast<double>(v) - static_cast<double>(maximum));
  return static_cast<float>(1.0 / sum);
}

/// A position falls back to the full head when its top probability is below
/// the threshold or is not a number. A threshold of 0 or less never falls
/// back.
[[nodiscard]] inline bool HeadTrimNeedsFallback(float top_probability,
                                                float threshold) {
  return threshold > 0.0F && !(top_probability >= threshold);
}

/// Compact logits to full-vocabulary logits: a scored token keeps its value,
/// every other token is -infinity. ExpandHeadLogits does the same.
inline void HeadTrimExpand(std::span<const float> scored,
                           std::span<const std::int32_t> inverse,
                           std::span<float> full) {
  for (std::size_t id = 0; id < full.size(); ++id) {
    const auto row = id < inverse.size() ? inverse[id] : -1;
    full[id] = row >= 0 ? scored[static_cast<std::size_t>(row)]
                        : -std::numeric_limits<float>::infinity();
  }
}

/// The full-head fallback of one row: a flagged row takes the full head's
/// logits for every token it did not score (--vocab-trim-fallback-skip-
/// scored) or for every token; a scored token's value is the same either way,
/// so both give the full head's row. HeadFallback does the same on the device.
inline void HeadTrimFallbackRow(std::span<const float> full_head_row,
                                std::span<const std::int32_t> inverse,
                                bool skip_scored, std::span<float> out) {
  for (std::size_t id = 0; id < out.size(); ++id)
    if (!skip_scored || inverse[id] < 0)
      out[id] = full_head_row[id];
}

/// Discard-aware flagging (--vocab-trim-discard-aware), greedy form. One
/// verification chain of `flags.size()` rows: row j predicts the token after
/// chain token j, and is accepted iff its argmax equals chain token j + 1;
/// the rows after the first rejected one are never used. `argmax[j]` is the
/// argmax token of row j over the scored rows (-1 when it has none), `next[j]`
/// the draft token row j is judged against (chain token j + 1; the last row
/// has none). A flagged row is uncertain, so only an UNFLAGGED row whose
/// argmax differs from its draft token ends the chain: the flags of every row
/// after it are cleared (the mismatching row itself is the correction row and
/// keeps its flag). Returns how many set flags were cleared. HeadChainDiscard
/// does the same on the device.
inline std::uint32_t HeadTrimDiscardScan(std::span<std::int32_t> flags,
                                         std::span<const std::int32_t> argmax,
                                         std::span<const std::int32_t> next) {
  std::uint32_t cleared = 0;
  const std::size_t rows = flags.size();
  for (std::size_t j = 0; j + 1 < rows; ++j) {
    if (flags[j] != 0 || argmax[j] < 0 || argmax[j] == next[j])
      continue;
    for (std::size_t q = j + 1; q < rows; ++q) {
      if (flags[q] != 0)
        ++cleared;
      flags[q] = 0;
    }
    break;
  }
  return cleared;
}

/// The token ids NOT in the compact set, ascending (--vocab-trim-fallback-
/// skip-scored): the head rows the full pass still has to read, because the
/// compact projection already scored the others.
[[nodiscard]] inline std::vector<std::int32_t> HeadTrimUnscoredIds(
    std::span<const std::int32_t> inverse) {
  std::vector<std::int32_t> unscored;
  for (std::size_t id = 0; id < inverse.size(); ++id)
    if (inverse[id] < 0)
      unscored.push_back(static_cast<std::int32_t>(id));
  return unscored;
}

/// Head projections the trimmed target made and how many fell back; read from
/// the device counters.
struct HeadTrimStats {
  std::uint64_t rows{0};        ///< target logit rows scored compactly
  std::uint64_t fallbacks{0};   ///< of those, rows re-run on the full head
  std::uint64_t full_reads{0};  ///< full-head passes (one per projection with
                                ///< a fallback row, however many it holds)
};

}  // namespace gufo::models::qwen4_35b_a3b

#endif  // GUFO_MODELS_QWEN4_35B_A3B_HEAD_TRIM_HPP_
