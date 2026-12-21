#include "src/families/qwen/qwen4exp_engine/rocm/head_trim_kernels.hpp"

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// The trimmed output head's kernels (head_trim.hpp, head_trim_kernels.hpp):
// row gathers, the expansion to full-vocabulary logits, the confidence
// check, the full-head fallback over a Q8_0 head and its measurement
// counters, timing and row log. Only a model that turns the trim on
// launches them.

namespace gufo::models::qwen4exp::rocm {

// ---- Trimmed output head (head_trim.hpp) ----

__global__ void GatherRowsKernel(const std::uint8_t* src,
                                 const std::int32_t* ids, std::uint8_t* dst,
                                 std::size_t row_bytes) {
  const std::uint8_t* from =
      src + static_cast<std::size_t>(ids[blockIdx.x]) * row_bytes;
  std::uint8_t* to = dst + static_cast<std::size_t>(blockIdx.x) * row_bytes;
  if (row_bytes % 4 == 0) {
    for (std::size_t i = threadIdx.x; i < row_bytes / 4; i += blockDim.x)
      reinterpret_cast<std::uint32_t*>(to)[i] =
          reinterpret_cast<const std::uint32_t*>(from)[i];
  } else {
    for (std::size_t i = threadIdx.x; i < row_bytes; i += blockDim.x)
      to[i] = from[i];
  }
}

void GatherRows(const void* src, const std::int32_t* ids, void* dst,
                std::uint32_t n, std::size_t row_bytes, hipStream_t stream) {
  if (n == 0)
    return;
  hipLaunchKernelGGL(GatherRowsKernel, dim3(n), dim3(kThreads), 0, stream,
                     static_cast<const std::uint8_t*>(src), ids,
                     static_cast<std::uint8_t*>(dst), row_bytes);
}

__global__ void ExpandHeadLogitsKernel(const float* compact,
                                       const std::int32_t* inverse, float* out,
                                       std::uint32_t vocab,
                                       std::uint32_t stride) {
  const std::uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= vocab)
    return;
  const std::int32_t row = inverse[id];
  out[static_cast<std::size_t>(blockIdx.y) * vocab + id] =
      row >= 0 ? compact[static_cast<std::size_t>(blockIdx.y) * stride + row]
               : -INFINITY;
}

void ExpandHeadLogits(const float* compact, const std::int32_t* inverse,
                      float* out, std::uint32_t rows, std::uint32_t vocab,
                      std::uint32_t stride, hipStream_t stream) {
  hipLaunchKernelGGL(ExpandHeadLogitsKernel, dim3(Blocks(vocab), rows),
                     dim3(kThreads), 0, stream, compact, inverse, out, vocab,
                     stride);
}

__global__ void HeadConfidenceKernel(const float* compact, std::uint32_t n,
                                     std::uint32_t stride, float threshold,
                                     std::int32_t* flags,
                                     unsigned long long* counters,
                                     const std::int32_t* ids,
                                     std::int32_t* argmax_tokens) {
  __shared__ float shared[kThreads];
  __shared__ float shared_best[kThreads];
  __shared__ std::int32_t shared_index[kThreads];
  const float* row = compact + static_cast<std::size_t>(blockIdx.x) * stride;
  const bool want_argmax = argmax_tokens != nullptr;
  constexpr std::int32_t kNone = 0x7fffffff;
  float maximum = -INFINITY;
  float best = -INFINITY;
  std::int32_t best_index = kNone;
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float v = row[i];
    maximum = fmaxf(maximum, v);
    // The verification argmax takes finite values only, strictly greater, so
    // among equals the lowest index (ascending within one thread's stride).
    if (want_argmax && isfinite(v) && v > best) {
      best = v;
      best_index = static_cast<std::int32_t>(i);
    }
  }
  shared[threadIdx.x] = maximum;
  shared_best[threadIdx.x] = best;
  shared_index[threadIdx.x] = best_index;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step) {
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + step]);
      if (want_argmax) {
        const float other = shared_best[threadIdx.x + step];
        const std::int32_t other_index = shared_index[threadIdx.x + step];
        if (other > shared_best[threadIdx.x] ||
            (other == shared_best[threadIdx.x] &&
             other_index < shared_index[threadIdx.x])) {
          shared_best[threadIdx.x] = other;
          shared_index[threadIdx.x] = other_index;
        }
      }
    }
    __syncthreads();
  }
  maximum = shared[0];
  const std::int32_t winner = shared_index[0];
  __syncthreads();
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x)
    sum += expf(row[i] - maximum);
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared[threadIdx.x] += shared[threadIdx.x + step];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    // NaN (a NaN logit, or no finite row) is "not confident": it falls back.
    const float probability = 1.0F / shared[0];
    const bool fall_back = !(probability >= threshold);
    flags[blockIdx.x] = fall_back ? 1 : 0;
    atomicAdd(&counters[0], 1ULL);
    if (fall_back)
      atomicAdd(&counters[1], 1ULL);
    if (want_argmax)
      argmax_tokens[blockIdx.x] = winner == kNone ? -1 : ids[winner];
  }
}

void HeadConfidence(const float* compact, std::uint32_t rows,
                    std::uint32_t scored, std::uint32_t stride, float threshold,
                    std::int32_t* flags, unsigned long long* counters,
                    hipStream_t stream, const std::int32_t* ids,
                    std::int32_t* argmax_tokens) {
  hipLaunchKernelGGL(HeadConfidenceKernel, dim3(rows), dim3(kThreads), 0,
                     stream, compact, scored, stride, threshold, flags,
                     counters, ids, argmax_tokens);
}

// One thread applies every chain's mode (head_trim.hpp, HeadTrimDiscardScan
// is the host reference of the discard rule).
__global__ void HeadChainPolicyKernel(HeadChains chains,
                                      const std::int32_t* argmax_tokens,
                                      std::int32_t* flags, std::int32_t* defer,
                                      std::uint32_t total_rows,
                                      unsigned long long* timing) {
  if (threadIdx.x != 0 || blockIdx.x != 0)
    return;
  for (std::uint32_t r = 0; r < total_rows; ++r)
    defer[r] = 0;
  unsigned long long discarded = 0;
  unsigned long long deferred = 0;
  for (std::uint32_t b = 0; b < chains.count && b < kHeadChainMaxSegments;
       ++b) {
    const std::uint32_t first = chains.first[b];
    const std::uint32_t rows = chains.rows[b];
    if (first + rows > total_rows)
      continue;
    if (chains.mode[b] == kHeadChainDiscard) {
      for (std::uint32_t j = 0; j + 1 < rows; ++j) {
        const std::int32_t token = argmax_tokens[first + j];
        if (flags[first + j] != 0 || token < 0 ||
            token == chains.tokens[first + j + 1])
          continue;
        for (std::uint32_t q = j + 1; q < rows; ++q) {
          if (flags[first + q] != 0)
            ++discarded;
          flags[first + q] = 0;
        }
        break;
      }
    } else if (chains.mode[b] == kHeadChainLazy) {
      for (std::uint32_t j = 0; j < rows; ++j) {
        if (flags[first + j] == 0)
          continue;
        defer[first + j] = 1;
        flags[first + j] = 0;
        ++deferred;
      }
    }
  }
  if (timing != nullptr) {
    if (discarded != 0)
      atomicAdd(&timing[kHeadTimingDiscarded], discarded);
    if (deferred != 0)
      atomicAdd(&timing[kHeadTimingDeferred], deferred);
  }
}

void HeadChainPolicy(const HeadChains& chains,
                     const std::int32_t* argmax_tokens, std::int32_t* flags,
                     std::int32_t* defer, std::uint32_t total_rows,
                     unsigned long long* timing, hipStream_t stream) {
  hipLaunchKernelGGL(HeadChainPolicyKernel, dim3(1), dim3(1), 0, stream, chains,
                     argmax_tokens, flags, defer, total_rows, timing);
}

// The fallback reproduces the dense projection's arithmetic so a re-run row
// matches what the full head computes there: activations quantized per 32
// values to int8 with a half scale (quantize_q8_1), an integer dot per block
// against the Q8_0 weights, and d_w * d_x * sumi added in float. Only the
// order of the per-block sums differs from the vector kernel.
//
// The integer dot is exact, so how it is computed (here four int8 products per
// instruction) cannot change a result; the float side keeps one fixed order:
// lane l adds blocks l, l + 16, l + 32, ... in turn, then the sixteen lanes
// are folded by the same shuffle tree. Every flagged row's logits are
// therefore the same bits as the kernel this replaced (head_trim_ops_test
// holds that one as the reference).
constexpr unsigned kFallbackMaxRows = 64;

// Row r of the quantized activations: `blocks` * 32 int8 values, then (after
// all `rows` rows' values) one float per block holding the half-rounded scale.
__global__ void QuantizeFallbackRowsKernel(const float* x,
                                           const std::int32_t* flags,
                                           std::uint32_t cols,
                                           std::uint32_t rows,
                                           std::uint8_t* xq) {
  const std::uint32_t r = blockIdx.y;
  if (flags[r] == 0)
    return;
  const std::uint32_t blocks = cols / 32;
  const std::uint32_t j = blockIdx.x;
  const unsigned i = threadIdx.x;
  const float xi = x[static_cast<std::size_t>(r) * cols + j * 32 + i];
  float amax = fabsf(xi);
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, __shfl_xor(amax, offset, 32));
  const float d = amax / 127.0F;
  const std::int8_t q = amax == 0.0F ? static_cast<std::int8_t>(0)
                                     : static_cast<std::int8_t>(roundf(xi / d));
  reinterpret_cast<std::int8_t*>(
      xq)[(static_cast<std::size_t>(r) * blocks + j) * 32 + i] = q;
  if (i == 0) {
    auto* scales =
        reinterpret_cast<float*>(xq + std::size_t{rows} * blocks * 32);
    scales[static_cast<std::size_t>(r) * blocks + j] =
        __half2float(__float2half(d));
  }
}

// Sixteen weight rows per block, sixteen lanes per row. A block does nothing
// when no row is flagged, so the launch is the whole cost of a confident step.
// The flagged rows go through in groups of kFallbackGroup so a block reads
// each weight block once per group instead of once per flagged row.
constexpr unsigned kFallbackRowsPerBlock = 16;
constexpr unsigned kFallbackGroup = 4;

__global__ void FullHeadFallbackKernel(
    const std::uint8_t* w, std::size_t row_bytes, std::uint32_t cols,
    std::uint32_t vocab, std::uint32_t begin, std::uint32_t end,
    const std::int32_t* list, const std::uint8_t* xq, const std::int32_t* flags,
    std::uint32_t rows, float* out, unsigned long long* counters) {
  __shared__ std::int32_t active[kFallbackMaxRows];
  __shared__ std::int32_t active_count;
  if (threadIdx.x == 0) {
    std::int32_t count = 0;
    for (std::uint32_t r = 0; r < rows && r < kFallbackMaxRows; ++r)
      if (flags[r] != 0)
        active[count++] = static_cast<std::int32_t>(r);
    active_count = count;
    if (count != 0 && blockIdx.x == 0 && counters != nullptr)
      atomicAdd(&counters[2], 1ULL);
  }
  __syncthreads();
  if (active_count == 0)
    return;
  const unsigned lane = threadIdx.x & 15U;
  const std::uint32_t at =
      begin + blockIdx.x * kFallbackRowsPerBlock + (threadIdx.x >> 4);
  const bool valid = at < end;
  // With a list the pass reads only the head rows it names, in order.
  const std::uint32_t v = valid && list != nullptr ? list[at] : at;
  const std::uint8_t* row =
      w + static_cast<std::size_t>(valid ? v : 0) * row_bytes;
  const std::uint32_t blocks = cols / 32;
  const auto* scales =
      reinterpret_cast<const float*>(xq + std::size_t{rows} * blocks * 32);
  for (std::int32_t g = 0; g < active_count; g += kFallbackGroup) {
    const std::int32_t group =
        min<std::int32_t>(kFallbackGroup, active_count - g);
    float acc[kFallbackGroup] = {0.0F, 0.0F, 0.0F, 0.0F};
    for (std::uint32_t j = lane; j < blocks; j += 16) {
      const std::uint8_t* block = row + static_cast<std::size_t>(j) * 34;
      // 34-byte blocks: the weights are only 2-byte aligned.
      const auto* q = reinterpret_cast<const std::uint16_t*>(block + 2);
      int wq[8];
#pragma unroll
      for (int i = 0; i < 8; ++i)
        wq[i] =
            static_cast<int>(static_cast<std::uint32_t>(q[2 * i]) |
                             (static_cast<std::uint32_t>(q[2 * i + 1]) << 16));
      const float dw = __half2float(*reinterpret_cast<const __half*>(block));
#pragma unroll
      for (unsigned k = 0; k < kFallbackGroup; ++k) {
        if (static_cast<std::int32_t>(k) >= group)
          break;
        const std::size_t at =
            static_cast<std::size_t>(active[g + k]) * blocks + j;
        const auto* xs = reinterpret_cast<const int4*>(xq + at * 32);
        const int4 lo = xs[0];
        const int4 hi = xs[1];
        const int xv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          sumi = __builtin_amdgcn_sudot4(true, wq[i], true, xv[i], sumi, false);
        const float dx = scales[at];
        acc[k] += dw * dx * static_cast<float>(sumi);
      }
    }
#pragma unroll
    for (unsigned k = 0; k < kFallbackGroup; ++k) {
      if (static_cast<std::int32_t>(k) >= group)
        break;
      float sum = acc[k];
      for (int offset = 8; offset > 0; offset >>= 1)
        sum += __shfl_down(sum, offset, 16);
      if (lane == 0 && valid)
        out[static_cast<std::size_t>(active[g + k]) * vocab + v] = sum;
    }
  }
}

void FullHeadQuantize(const float* x, const std::int32_t* flags,
                      std::uint32_t cols, std::uint32_t rows, void* scratch,
                      hipStream_t stream) {
  hipLaunchKernelGGL(QuantizeFallbackRowsKernel, dim3(cols / 32, rows),
                     dim3(32), 0, stream, x, flags, cols, rows,
                     static_cast<std::uint8_t*>(scratch));
}

void FullHeadRead(const void* w, std::size_t row_bytes, std::uint32_t cols,
                  std::uint32_t vocab, std::uint32_t begin, std::uint32_t end,
                  const std::int32_t* flags, std::uint32_t rows, float* out,
                  unsigned long long* counters, const void* scratch,
                  hipStream_t stream, const std::int32_t* list) {
  if (end <= begin)
    return;
  hipLaunchKernelGGL(
      FullHeadFallbackKernel,
      dim3((end - begin + kFallbackRowsPerBlock - 1) / kFallbackRowsPerBlock),
      dim3(kFallbackRowsPerBlock * 16), 0, stream,
      static_cast<const std::uint8_t*>(w), row_bytes, cols, vocab, begin, end,
      list, static_cast<const std::uint8_t*>(scratch), flags, rows, out,
      counters);
}

void FullHeadFallback(const void* w, std::size_t row_bytes, std::uint32_t cols,
                      std::uint32_t vocab, const float* x,
                      const std::int32_t* flags, std::uint32_t rows, float* out,
                      unsigned long long* counters, void* scratch,
                      hipStream_t stream) {
  FullHeadQuantize(x, flags, cols, rows, scratch, stream);
  FullHeadRead(w, row_bytes, cols, vocab, 0, vocab, flags, rows, out, counters,
               scratch, stream);
}

// The second tier of the fallback (--vocab-trim-tier2): a flagged row that was
// re-scored over the first `tier2_rows` token ids has, as its scored set, those
// tokens plus the compact set's tokens at or above them (compact rows
// `tail_begin` .. `scored`; the ids are ascending). The row's logits are
// already in `out` (the tier-2 values below `tier2_rows`, the expanded compact
// values elsewhere, minus infinity for the rest), so its top probability is
// read from `out[0 .. tier2_rows)` and the compact tail. flags_out[r] = 1 when
// it is still under `threshold` (or not a number): the row goes on to the full
// matrix. Rows not flagged in flags_in get 0.
__global__ void HeadTier2ConfidenceKernel(
    const float* out, std::uint32_t vocab, const float* compact,
    std::uint32_t stride, std::uint32_t tail_begin, std::uint32_t scored,
    std::uint32_t tier2_rows, float threshold, const std::int32_t* flags_in,
    std::int32_t* flags_out) {
  const std::uint32_t r = blockIdx.x;
  if (flags_in[r] == 0) {
    if (threadIdx.x == 0)
      flags_out[r] = 0;
    return;
  }
  __shared__ float shared[kThreads];
  const float* low = out + static_cast<std::size_t>(r) * vocab;
  const float* tail = compact + static_cast<std::size_t>(r) * stride;
  float maximum = -INFINITY;
  for (std::uint32_t i = threadIdx.x; i < tier2_rows; i += blockDim.x)
    maximum = fmaxf(maximum, low[i]);
  for (std::uint32_t i = tail_begin + threadIdx.x; i < scored; i += blockDim.x)
    maximum = fmaxf(maximum, tail[i]);
  shared[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared[threadIdx.x] =
          fmaxf(shared[threadIdx.x], shared[threadIdx.x + step]);
    __syncthreads();
  }
  maximum = shared[0];
  __syncthreads();
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < tier2_rows; i += blockDim.x)
    sum += expf(low[i] - maximum);
  for (std::uint32_t i = tail_begin + threadIdx.x; i < scored; i += blockDim.x)
    sum += expf(tail[i] - maximum);
  shared[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared[threadIdx.x] += shared[threadIdx.x + step];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float probability = 1.0F / shared[0];
    flags_out[r] = !(probability >= threshold) ? 1 : 0;
  }
}

void HeadTier2Confidence(const float* out, std::uint32_t vocab,
                         const float* compact, std::uint32_t stride,
                         std::uint32_t tail_begin, std::uint32_t scored,
                         std::uint32_t tier2_rows, float threshold,
                         const std::int32_t* flags_in, std::int32_t* flags_out,
                         std::uint32_t rows, hipStream_t stream) {
  hipLaunchKernelGGL(HeadTier2ConfidenceKernel, dim3(rows), dim3(kThreads), 0,
                     stream, out, vocab, compact, stride, tail_begin, scored,
                     tier2_rows, threshold, flags_in, flags_out);
}

// ---- Device timing of the trimmed head ----

// Counter layout (head_trim.hpp, HeadTimingStats::kCounterCount):
// 0 calls, 1 fallback calls, 2 a, 3 b, 4 c, 5 total, 6 gap, 7..10 d calls,
// 11..14 d ticks; the timestamps follow at kHeadTimingCounters.
__global__ void HeadTimingStampKernel(unsigned long long* timing,
                                      std::uint32_t slot) {
  if (threadIdx.x == 0)
    timing[kHeadTimingCounters + slot] =
        static_cast<unsigned long long>(wall_clock64());
}

void HeadTimingStamp(unsigned long long* timing, std::uint32_t slot,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HeadTimingStampKernel, dim3(1), dim3(1), 0, stream, timing,
                     slot);
}

__global__ void HeadTimingFinishKernel(unsigned long long* timing,
                                       const std::int32_t* flags,
                                       const std::int32_t* tier1_flags,
                                       std::uint32_t rows, int fallback,
                                       int stage_only) {
  if (threadIdx.x != 0)
    return;
  const unsigned long long now =
      static_cast<unsigned long long>(wall_clock64());
  const unsigned long long* s = timing + kHeadTimingCounters;
  if (stage_only == 0) {
    atomicAdd(&timing[0], 1ULL);
    atomicAdd(&timing[6], s[4] - s[0]);
    atomicAdd(&timing[2], s[1] - s[4]);
    atomicAdd(&timing[5], now - s[0]);
    if (fallback == 0) {
      atomicAdd(&timing[3], now - s[1]);
      return;
    }
    atomicAdd(&timing[1], 1ULL);
    atomicAdd(&timing[3], s[2] - s[1]);
    atomicAdd(&timing[4], s[3] - s[2]);
  } else {
    atomicAdd(&timing[5], now - s[3]);
  }
  // Phase d starts after the second tier (stamp 5) when there is one.
  unsigned long long start = s[3];
  if (tier1_flags != nullptr) {
    std::uint32_t tier2_rows = 0;
    std::uint32_t escalated = 0;
    for (std::uint32_t r = 0; r < rows; ++r) {
      tier2_rows += tier1_flags[r] != 0 ? 1U : 0U;
      escalated += flags[r] != 0 ? 1U : 0U;
    }
    start = s[5];
    atomicAdd(&timing[kHeadTimingTier2Ticks], s[5] - s[3]);
    if (tier2_rows != 0) {
      atomicAdd(&timing[kHeadTimingTier2Calls], 1ULL);
      atomicAdd(&timing[kHeadTimingTier2Rows],
                static_cast<unsigned long long>(tier2_rows));
      atomicAdd(&timing[kHeadTimingEscalated],
                static_cast<unsigned long long>(escalated));
    }
  }
  std::uint32_t flagged = 0;
  for (std::uint32_t r = 0; r < rows; ++r)
    flagged += flags[r] != 0 ? 1U : 0U;
  const std::uint32_t bucket = flagged < 3U ? flagged : 3U;
  atomicAdd(&timing[7 + bucket], 1ULL);
  atomicAdd(&timing[11 + bucket], now - start);
}

void HeadTimingFinish(unsigned long long* timing, const std::int32_t* flags,
                      std::uint32_t rows, bool fallback, hipStream_t stream,
                      bool stage_only, const std::int32_t* tier1_flags) {
  hipLaunchKernelGGL(HeadTimingFinishKernel, dim3(1), dim3(1), 0, stream,
                     timing, flags, tier1_flags, rows, fallback ? 1 : 0,
                     stage_only ? 1 : 0);
}

// ---- Measurement counters of the fallback ----

// Counter layout (head_trim.hpp, HeadCounterStats::kCounterCount):
// 0 flagged, 1 argmax changed, 2 mass (fixed point 2^-32), 3 mass > 0.05,
// 4 mass > 0.2, 5 chains, 6 chain rows, 7 chain flagged, 8 discarded flagged,
// 9 used changed, 10 discarded changed.
//
// Argmax: the largest value, the lowest index among equals (a NaN never wins).
__device__ inline void ArgmaxMerge(float& value, std::int32_t& index,
                                   float other_value,
                                   std::int32_t other_index) {
  if (other_value > value || (other_value == value && other_index < index)) {
    value = other_value;
    index = other_index;
  }
}

__global__ void HeadRowLogCallKernel(unsigned long long* log,
                                     std::uint32_t site, std::uint32_t rows,
                                     std::uint32_t sessions) {
  if (threadIdx.x != 0)
    return;
  unsigned long long* s = log + site * kRowLogSiteWords;
  atomicAdd(&s[kRowLogCalls], 1ULL);
  atomicAdd(&s[kRowLogRows], static_cast<unsigned long long>(rows));
  atomicAdd(&s[kRowLogSessions], static_cast<unsigned long long>(sessions));
  atomicAdd(&s[kRowLogRowHist + min(rows, kRowLogMaxRows)], 1ULL);
  atomicAdd(&s[kRowLogSessionHist + min(sessions, kRowLogMaxSessions)], 1ULL);
}

void HeadRowLogCall(unsigned long long* log, std::uint32_t site,
                    std::uint32_t rows, std::uint32_t sessions,
                    hipStream_t stream) {
  hipLaunchKernelGGL(HeadRowLogCallKernel, dim3(1), dim3(1), 0, stream, log,
                     site, rows, sessions);
}

__global__ void HeadRowLogFlagsKernel(unsigned long long* log,
                                      std::uint32_t site, std::uint32_t word,
                                      const std::int32_t* flags,
                                      std::uint32_t rows) {
  if (threadIdx.x != 0)
    return;
  unsigned long long n = 0;
  for (std::uint32_t r = 0; r < rows; ++r)
    n += flags[r] != 0 ? 1 : 0;
  atomicAdd(&log[site * kRowLogSiteWords + word], n);
}

void HeadRowLogFlags(unsigned long long* log, std::uint32_t site,
                     std::uint32_t word, const std::int32_t* flags,
                     std::uint32_t rows, hipStream_t stream) {
  hipLaunchKernelGGL(HeadRowLogFlagsKernel, dim3(1), dim3(1), 0, stream, log,
                     site, word, flags, rows);
}

__global__ void HeadRowLogChainKernel(unsigned long long* log,
                                      std::uint32_t rows, std::uint32_t keep) {
  if (threadIdx.x != 0)
    return;
  atomicAdd(&log[kRowLogChainRounds], 1ULL);
  atomicAdd(&log[kRowLogChainRows], static_cast<unsigned long long>(rows));
  atomicAdd(&log[kRowLogChainKept], static_cast<unsigned long long>(keep));
}

void HeadRowLogChain(unsigned long long* log, std::uint32_t rows,
                     std::uint32_t keep, hipStream_t stream) {
  hipLaunchKernelGGL(HeadRowLogChainKernel, dim3(1), dim3(1), 0, stream, log,
                     rows, keep);
}

__global__ void HeadCountFlaggedKernel(
    const float* compact, std::uint32_t stride, std::uint32_t scored,
    const std::int32_t* ids, const float* out, std::uint32_t vocab,
    const std::int32_t* inverse, const std::int32_t* flags,
    std::int32_t* rowinfo, unsigned long long* counters) {
  const std::uint32_t r = blockIdx.x;
  if (flags[r] == 0) {
    if (threadIdx.x == 0)
      rowinfo[r] = 0;
    return;
  }
  __shared__ float shared_value[kThreads];
  __shared__ std::int32_t shared_index[kThreads];
  const float* crow = compact + static_cast<std::size_t>(r) * stride;
  const float* frow = out + static_cast<std::size_t>(r) * vocab;
  constexpr std::int32_t kNone = 0x7fffffff;
  const auto block_argmax = [&](const float* row, std::uint32_t n, float& best,
                                std::int32_t& best_index) {
    float value = -INFINITY;
    std::int32_t index = kNone;
    for (std::uint32_t i = threadIdx.x; i < n; i += blockDim.x)
      ArgmaxMerge(value, index, row[i], static_cast<std::int32_t>(i));
    shared_value[threadIdx.x] = value;
    shared_index[threadIdx.x] = index;
    __syncthreads();
    for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
      if (threadIdx.x < step)
        ArgmaxMerge(shared_value[threadIdx.x], shared_index[threadIdx.x],
                    shared_value[threadIdx.x + step],
                    shared_index[threadIdx.x + step]);
      __syncthreads();
    }
    best = shared_value[0];
    best_index = shared_index[0];
    __syncthreads();
  };
  float scored_value = 0.0F;
  float full_value = 0.0F;
  std::int32_t scored_index = kNone;
  std::int32_t full_index = kNone;
  block_argmax(crow, scored, scored_value, scored_index);
  block_argmax(frow, vocab, full_value, full_index);
  // Softmax mass of the unscored tokens at temperature 1.
  const float maximum = full_value;
  float all = 0.0F;
  float unscored = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < vocab; i += blockDim.x) {
    const float e = expf(frow[i] - maximum);
    all += e;
    if (inverse[i] < 0)
      unscored += e;
  }
  shared_value[threadIdx.x] = all;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared_value[threadIdx.x] += shared_value[threadIdx.x + step];
    __syncthreads();
  }
  const float total = shared_value[0];
  __syncthreads();
  shared_value[threadIdx.x] = unscored;
  __syncthreads();
  for (unsigned step = kThreads / 2; step > 0; step >>= 1) {
    if (threadIdx.x < step)
      shared_value[threadIdx.x] += shared_value[threadIdx.x + step];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const std::int32_t scored_token =
        scored_index == kNone ? -1 : ids[scored_index];
    const bool changed = scored_token != full_index;
    const float mass = shared_value[0] / total;
    rowinfo[r] = changed ? 1 : 0;
    atomicAdd(&counters[0], 1ULL);
    if (changed)
      atomicAdd(&counters[1], 1ULL);
    if (mass >= 0.0F && mass <= 1.0F) {
      atomicAdd(&counters[2], static_cast<unsigned long long>(
                                  static_cast<double>(mass) * 4294967296.0));
      if (mass > 0.05F)
        atomicAdd(&counters[3], 1ULL);
      if (mass > 0.2F)
        atomicAdd(&counters[4], 1ULL);
    }
  }
}

void HeadCountFlagged(const float* compact, std::uint32_t stride,
                      std::uint32_t scored, const std::int32_t* ids,
                      const float* out, std::uint32_t vocab,
                      const std::int32_t* inverse, const std::int32_t* flags,
                      std::int32_t* rowinfo, std::uint32_t rows,
                      unsigned long long* counters, hipStream_t stream) {
  hipLaunchKernelGGL(HeadCountFlaggedKernel, dim3(rows), dim3(kThreads), 0,
                     stream, compact, stride, scored, ids, out, vocab, inverse,
                     flags, rowinfo, counters);
}

__global__ void HeadRecordChainKernel(const std::int32_t* flags,
                                      const std::int32_t* rowinfo,
                                      std::uint32_t first, std::uint32_t rows,
                                      std::uint32_t keep,
                                      unsigned long long* counters) {
  if (threadIdx.x != 0)
    return;
  atomicAdd(&counters[5], 1ULL);
  atomicAdd(&counters[6], static_cast<unsigned long long>(rows));
  for (std::uint32_t r = 0; r < rows; ++r) {
    if (flags[first + r] == 0)
      continue;
    const bool changed = rowinfo[first + r] != 0;
    atomicAdd(&counters[7], 1ULL);
    if (r >= keep) {
      atomicAdd(&counters[8], 1ULL);
      if (changed)
        atomicAdd(&counters[10], 1ULL);
    } else if (changed) {
      atomicAdd(&counters[9], 1ULL);
    }
  }
}

void HeadRecordChain(const std::int32_t* flags, const std::int32_t* rowinfo,
                     std::uint32_t first, std::uint32_t rows,
                     std::uint32_t keep, unsigned long long* counters,
                     hipStream_t stream) {
  hipLaunchKernelGGL(HeadRecordChainKernel, dim3(1), dim3(1), 0, stream, flags,
                     rowinfo, first, rows, keep, counters);
}


}  // namespace gufo::models::qwen4exp::rocm
