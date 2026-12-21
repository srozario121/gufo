#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROLLBACK_ROWS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROLLBACK_ROWS_HPP_

#include <algorithm>
#include <cstdint>
#include <iterator>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Proper prefixes one verification segment may snapshot: a pass of at most
/// eight rows (the decode arithmetic) keeps one rollback row per row after
/// its first. A chain longer than eight rows (the depth probe's MTP chains,
/// or a wide copy) verifies through ForwardWide, whose later segments roll
/// back through executor-owned rows, so this stays at seven whatever
/// kMaxMtpDraftTokens is: ForwardWide's segment length is this plus one.
inline constexpr std::uint32_t kMaxRollbackRows = 7;
static_assert(kMaxRollbackRows == kMaxBatchedMtpDraftTokens,
              "a batched or narrow chain snapshots one row per draft");

/// Stable per-prefix rollback addresses. Growing the depth does not move
/// existing buffers or invalidate graphs captured for a smaller batch.
/// Kernels take it by value and read only rows[t] for t below the pass's
/// rollback depth; the rows past it stay null.
struct RollbackRows {
  float* rows[kMaxRollbackRows]{};
};
static_assert(std::size(RollbackRows{}.rows) + 1 == 8,
              "ForwardWide's segments are eight rows (Executor::Rollback)");

/// Whether a session may grow its rollback rows to `depth` (EnsureRollback):
/// fewer rows than the longest kVerify batch (Executor::max_verify, which
/// grammar rows reach without a drafter), within RollbackRows, and no speculative
/// batch pending.
[[nodiscard]] constexpr bool RollbackDepthAllowed(
    std::uint32_t depth, std::uint32_t max_verify,
    std::uint32_t pending_spec_tokens) noexcept {
  return depth < max_verify && depth <= std::size(RollbackRows{}.rows) &&
         pending_spec_tokens == 0;
}

/// The rollback rows a speculative pass of `rows` rows asks EnsureRollback
/// for: one per proper prefix of its first eight-row segment (ForwardBatch,
/// ForwardWide). Rows past the first segment roll back through
/// executor-owned rows.
[[nodiscard]] constexpr std::uint32_t SpeculativeRollbackDepth(
    std::uint32_t rows) noexcept {
  return rows == 0 ? 0 : std::min(rows, kMaxRollbackRows + 1) - 1;
}

/// Whether an executor of this verifier width may verify a chain wider than
/// it (ForwardWide: a session's wide copy, or an MTP chain past seven
/// drafts). A wide chain's first segment takes all seven rollback rows, which
/// RollbackDepthAllowed grants only at the full eight-row verifier, so below
/// a draft limit of seven (verifier width limit + 1) copies keep the verifier
/// width.
[[nodiscard]] constexpr bool WideCopyAllowed(
    std::uint32_t max_speculative) noexcept {
  return max_speculative == kMaxRollbackRows + 1;
}
static_assert(WideCopyAllowed(kMaxRollbackRows + 1) &&
                  RollbackDepthAllowed(SpeculativeRollbackDepth(64),
                                       kMaxRollbackRows + 1, 0),
              "a wide chain's first segment fits the eight-row verifier");

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROLLBACK_ROWS_HPP_
