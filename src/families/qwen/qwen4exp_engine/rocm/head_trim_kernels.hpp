#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HEAD_TRIM_KERNELS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HEAD_TRIM_KERNELS_HPP_

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

// Launchers of the trimmed output head (head_trim.hpp), in
// kernels_head_trim.hip.cpp.
namespace gufo::models::qwen4exp::rocm {

/// Trimmed output head (head_trim.hpp). Copies Q8_0 rows `ids[0..n)` of `src`
/// (row_bytes apart) to the first n rows of `dst`.
void GatherRows(const void* src, const std::int32_t* ids, void* dst,
                std::uint32_t n, std::size_t row_bytes, hipStream_t stream);

/// Compact logits (`rows` rows, `stride` floats apart) to full-vocabulary
/// logits: out[r][id] = compact[r][inverse[id]], or -infinity where
/// inverse[id] < 0.
void ExpandHeadLogits(const float* compact, const std::int32_t* inverse,
                      float* out, std::uint32_t rows, std::uint32_t vocab,
                      std::uint32_t stride, hipStream_t stream);

/// flags[r] = 1 when the best probability over the first `scored` compact
/// logits of row r is below `threshold` (or not a number). counters[0] counts
/// rows, counters[1] flagged rows.
///
/// With `argmax_tokens` (and `ids`, compact row -> token), also writes the
/// argmax token of the scored rows of each row, -1 when none is finite: the
/// largest finite logit, the lowest token among equals, as the verification
/// argmax picks it over the expanded row.
void HeadConfidence(const float* compact, std::uint32_t rows,
                    std::uint32_t scored, std::uint32_t stride, float threshold,
                    std::int32_t* flags, unsigned long long* counters,
                    hipStream_t stream, const std::int32_t* ids = nullptr,
                    std::int32_t* argmax_tokens = nullptr);

/// How the rows of one verification chain treat their fallback flag
/// (--vocab-trim-discard-aware).
inline constexpr std::uint32_t kHeadChainInline = 0;   ///< read now (default)
inline constexpr std::uint32_t kHeadChainDiscard = 1;  ///< greedy discard rule
inline constexpr std::uint32_t kHeadChainLazy = 2;     ///< read when needed
inline constexpr std::uint32_t kHeadChainMaxSegments = 8;
/// The chains of one head call: segment b covers rows first[b] ..
/// first[b] + rows[b] - 1 of the call, and tokens[first[b] + j] is the input
/// token of its row j (so tokens[first[b] + j + 1] is the draft row j is
/// judged against).
struct HeadChains {
  std::uint32_t count{0};
  std::uint32_t first[kHeadChainMaxSegments]{};
  std::uint32_t rows[kHeadChainMaxSegments]{};
  std::uint32_t mode[kHeadChainMaxSegments]{};
  const std::int32_t* tokens{nullptr};
};

/// Applies the chains' modes to the flags of HeadConfidence (one thread; the
/// call has at most 64 rows). kHeadChainDiscard clears the flags after the
/// first unflagged row whose argmax token differs from its draft token (host
/// reference: HeadTrimDiscardScan); kHeadChainLazy moves every set flag of
/// its rows to `defer` and clears it, so the full-head pass skips the row;
/// `defer[r]` is rewritten for all `total_rows` rows. When `timing` is not
/// null the cleared and deferred flags are added to its counters
/// (kHeadTimingDiscarded, kHeadTimingDeferred).
void HeadChainPolicy(const HeadChains& chains,
                     const std::int32_t* argmax_tokens, std::int32_t* flags,
                     std::int32_t* defer, std::uint32_t total_rows,
                     unsigned long long* timing, hipStream_t stream);

/// For each row r with flags[r] != 0 (at most 64 rows), recomputes all
/// `vocab` logits of the Q8_0 head `w` from x[r] (cols floats) into
/// out[r][0..vocab), with the dense projection's activation quantization
/// (int8 per 32 values, half scale). Reads the head once for all flagged rows
/// and does nothing when none is flagged; counters[2] counts the passes that
/// did. `scratch` holds rows * (cols / 32) * 36 bytes. It is
/// FullHeadQuantize and one FullHeadRead over all rows.
void FullHeadFallback(const void* w, std::size_t row_bytes, std::uint32_t cols,
                      std::uint32_t vocab, const float* x,
                      const std::int32_t* flags, std::uint32_t rows, float* out,
                      unsigned long long* counters, void* scratch,
                      hipStream_t stream);
/// The two halves of FullHeadFallback. Quantize the activations of the rows
/// flagged in `flags` into `scratch`; FullHeadRead then computes the logits of
/// the head rows [begin, end) for the rows flagged in ITS `flags`, which may
/// be a subset of the quantized ones (a second tier). A row's logits are the
/// same bits whichever rows share the pass or how the head is split. `counters`
/// may be null; otherwise counters[2] counts passes that had a flagged row.
/// With `list` (token ids, ascending), [begin, end) indexes the list instead of
/// the head: only the rows it names are read, and the other tokens of `out`
/// are left alone (--vocab-trim-fallback-skip-scored: the list holds the
/// tokens the compact projection did not score).
void FullHeadQuantize(const float* x, const std::int32_t* flags,
                      std::uint32_t cols, std::uint32_t rows, void* scratch,
                      hipStream_t stream);
void FullHeadRead(const void* w, std::size_t row_bytes, std::uint32_t cols,
                  std::uint32_t vocab, std::uint32_t begin, std::uint32_t end,
                  const std::int32_t* flags, std::uint32_t rows, float* out,
                  unsigned long long* counters, const void* scratch,
                  hipStream_t stream, const std::int32_t* list = nullptr);

/// Second tier of the fallback (--vocab-trim-tier2). For each row r with
/// flags_in[r] != 0, whose logits out[r][0..tier2_rows) were just recomputed
/// by FullHeadRead and whose other scored tokens keep their compact values:
/// flags_out[r] = 1 when the best probability over out[r][0..tier2_rows) and
/// the compact logits [tail_begin, scored) (the scored tokens at or above
/// tier2_rows; compact rows are in ascending token order) is under
/// `threshold` or not a number, else 0. Rows not flagged in flags_in get 0.
void HeadTier2Confidence(const float* out, std::uint32_t vocab,
                         const float* compact, std::uint32_t stride,
                         std::uint32_t tail_begin, std::uint32_t scored,
                         std::uint32_t tier2_rows, float threshold,
                         const std::int32_t* flags_in, std::int32_t* flags_out,
                         std::uint32_t rows, hipStream_t stream);

/// Device timestamps for HeadProject's phases (--vocab-trim-timing). `timing`
/// holds `kHeadTimingCounters` counters then five timestamps. The stamp
/// kernels write the device's constant wall clock (wall_clock64) to
/// timestamp `slot`; the finish kernel, the last in the call, reads the
/// stamps, adds the phase durations, the call count and the flagged-row bucket
/// of the full-head pass to the counters (one atomic add each), so the sums
/// survive graph replay. Slots: 0 start, 4 right after 0 (the gap floor),
/// 1 after the compact projection, 2 after the expansion, 3 after the
/// confidence check, 5 after the second tier. Without `fallback` the call ends
/// after the expansion.
inline constexpr std::uint32_t kHeadTimingCounters = 21;
inline constexpr std::uint32_t kHeadTimingDiscarded = 15;
inline constexpr std::uint32_t kHeadTimingDeferred = 16;
inline constexpr std::uint32_t kHeadTimingTier2Calls = 17;  ///< passes
inline constexpr std::uint32_t kHeadTimingTier2Rows = 18;   ///< rows re-scored
inline constexpr std::uint32_t kHeadTimingTier2Ticks = 19;
inline constexpr std::uint32_t kHeadTimingEscalated = 20;  ///< rows to tier 3
inline constexpr std::uint32_t kHeadTimingStamps = 6;
void HeadTimingStamp(unsigned long long* timing, std::uint32_t slot,
                     hipStream_t stream);
/// `stage_only` closes a deferred full-head pass run after the call (lazy
/// chains): slot 3 was stamped just before it, and only the full-head pass'
/// bucket and the total are added, not the call. With the second tier,
/// stamp 5 follows the tier-2 pass and the confidence check over it:
/// `tier1_flags` (the rows the tier re-scored) is then given, `flags` are the
/// rows that went on to the full matrix, phase d starts at stamp 5 and the
/// tier's time (stamp 3 to 5), passes, rows and escalations are added.
void HeadTimingFinish(unsigned long long* timing, const std::int32_t* flags,
                      std::uint32_t rows, bool fallback, hipStream_t stream,
                      bool stage_only = false,
                      const std::int32_t* tier1_flags = nullptr);

/// Row log (--vocab-trim-rowlog; HeadRowLogStats layout). One thread each, so
/// the sums survive graph replay. HeadRowLogCall records one head call of
/// `rows` rows serving `sessions` sessions at `site`; HeadRowLogFlags adds the
/// number of set flags among the first `rows` to word `word` of the site
/// (kRowLogFlagged or kRowLogFlaggedFinal); HeadRowLogChain records one
/// verification round of `rows` rows of which `keep` were kept.
void HeadRowLogCall(unsigned long long* log, std::uint32_t site,
                    std::uint32_t rows, std::uint32_t sessions,
                    hipStream_t stream);
void HeadRowLogFlags(unsigned long long* log, std::uint32_t site,
                     std::uint32_t word, const std::int32_t* flags,
                     std::uint32_t rows, hipStream_t stream);
void HeadRowLogChain(unsigned long long* log, std::uint32_t rows,
                     std::uint32_t keep, hipStream_t stream);

/// Measurement counters for the fallback (--vocab-trim-counters;
/// HeadCounterStats). For each row with flags[r] != 0, after the fallback has
/// replaced `out` row r (`vocab` logits): whether the argmax over the full row
/// differs from the argmax over the first `scored` compact logits of that row
/// (`ids` maps a compact row to its token), the softmax mass of the tokens with
/// inverse[id] < 0, and the thresholds that mass passes. rowinfo[r] = 1 when
/// the argmax changed, else 0. counters[0..4] are added to.
void HeadCountFlagged(const float* compact, std::uint32_t stride,
                      std::uint32_t scored, const std::int32_t* ids,
                      const float* out, std::uint32_t vocab,
                      const std::int32_t* inverse, const std::int32_t* flags,
                      std::int32_t* rowinfo, std::uint32_t rows,
                      unsigned long long* counters, hipStream_t stream);

/// One verification round (a chain of `rows` rows starting at row `first` of
/// the last head call): of the flagged rows, how many sit at or past the
/// `keep` kept positions. counters[5..10] are added to.
void HeadRecordChain(const std::int32_t* flags, const std::int32_t* rowinfo,
                     std::uint32_t first, std::uint32_t rows,
                     std::uint32_t keep, unsigned long long* counters,
                     hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_ROCM_HEAD_TRIM_KERNELS_HPP_
