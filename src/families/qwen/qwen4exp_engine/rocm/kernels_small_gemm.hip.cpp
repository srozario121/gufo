#include <atomic>

#include "src/families/qwen/qwen4exp_engine/f16_pack.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

// qwen4exp decode-width projections (one to eight token rows) over F32, F16
// and BF16 weights: one wave per weight row, the row read once while the
// tokens accumulate in registers. They follow the operator formulas in
// reference.cpp.

namespace gufo::models::qwen4exp::rocm {

namespace {

/// -1 until first read; then 0 or 1 (GUFO_F16_SHIFT_DECODE or the override).
std::atomic<int> f16_shift_decode{-1};
/// Launches of the packed and of the shifted decode projections (diagnostic).
std::atomic<std::uint64_t> packed_launches{0};
std::atomic<std::uint64_t> shift_launches{0};

/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;

template<WeightType type, unsigned tokens, bool grouped = false,
         bool kWhole = false, unsigned kWideSteps = 0>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  SmallGemmRow<type, tokens, kWhole, kWideSteps>(w, x, out, m, k, row, lane);
}

/// Two projections of one input in one launch (the shared expert's gate and
/// up rows): waves of the first m_a rows run SmallGemmKernel's row for `a`,
/// the others for `b`, so each output is the same as its own launch.
template<WeightType type, unsigned tokens, bool kWhole>
__global__ void SmallGemmPairKernel(const void* a, const void* b,
                                    const float* x, float* out_a, float* out_b,
                                    std::uint32_t m_a, std::uint32_t m_b,
                                    std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row < m_a) {
    SmallGemmRow<type, tokens, kWhole>(a, x, out_a, m_a, k, row, lane);
  } else if (row - m_a < m_b) {
    SmallGemmRow<type, tokens, kWhole>(b, x, out_b, m_b, k, row - m_a, lane);
  }
}

/// SmallGemmKernel over packed F16 rows (f16_pack.hpp).
template<unsigned tokens, bool grouped, unsigned kSteps>
__global__ void SmallGemmPackedKernel(const std::uint8_t* packed,
                                      const float* x, float* out,
                                      std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  SmallGemmRowPacked<tokens, kSteps>(packed, x, out, m, k, row, lane);
}

/// SmallGemmPairKernel over two packed F16 projections: waves of the first
/// m_a rows run the packed row of `a`, the others of `b`.
__global__ void SmallGemmPairPackedKernel(const std::uint8_t* a,
                                          const std::uint8_t* b, const float* x,
                                          float* out_a, float* out_b,
                                          std::uint32_t m_a, std::uint32_t m_b,
                                          std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row < m_a) {
    SmallGemmRowPacked<1, 4>(a, x, out_a, m_a, k, row, lane);
  } else if (row - m_a < m_b) {
    SmallGemmRowPacked<1, 4>(b, x, out_b, m_b, k, row - m_a, lane);
  }
}

/// The step counts LaunchSmallGemm gives F16 rows of whole passes: sixteen
/// at one token on 2048+ rows of whole sixteen-step passes, else four.
template<unsigned tokens>
void LaunchSmallGemmPacked(const std::uint8_t* packed, const float* x,
                           float* out, std::uint32_t m, std::uint32_t k,
                           hipStream_t stream) {
  const dim3 grid((m + kSmallGemmRows - 1) / kSmallGemmRows);
  const dim3 block(kSmallGemmRows * 32);
  if constexpr (tokens == 1) {
    if (m >= 2048 && k % (32 * 4 * 16) == 0) {
      hipLaunchKernelGGL((SmallGemmPackedKernel<tokens, false, 16>), grid,
                         block, 0, stream, packed, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmPackedKernel<tokens, false, 4>), grid, block, 0,
                     stream, packed, x, out, m, k);
}

template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  if constexpr (type != WeightType::kQ8_0) {
    // Rows of whole four-step passes (K 2560: router and GDN alpha/beta in
    // F16, indexer in BF16) take the unchecked vector loads, four steps at a
    // time at any width: the same products in the same order.
    const bool aligned = (reinterpret_cast<std::uintptr_t>(w) |
                          reinterpret_cast<std::uintptr_t>(x)) %
                             16 ==
                         0;
    if constexpr ((type == WeightType::kF16 ||
                   type == WeightType::kF16Shift) &&
                  tokens == 1) {
      // F16 projections of 2048+ rows (BF16 ones uploaded as F16): a lane's
      // whole K stride in flight (2048: 16 loads; tg128 29.5 -> 31.9 tok/s
      // on UD-Q8_K_XL). Routers and gates stay below.
      if (aligned && m >= 2048 && k % (32 * 4 * 16) == 0) {
        hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 16>),
                           dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                           dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m,
                           k);
        return;
      }
    }
    if (aligned && k % (32 * 4 * 4) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
    // The hyper-connection up projection of either geometry is 256 or 320
    // wide: two whole steps still load four elements per lane at a time.
    if (aligned && k % (32 * 4 * 2) == 0) {
      hipLaunchKernelGGL((SmallGemmKernel<type, tokens, false, true, 2>),
                         dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                         dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
      return;
    }
  }
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

}  // namespace

bool SmallGemmPair(const void* a, const void* b, WeightType type,
                   const float* x, float* out_a, float* out_b,
                   std::uint32_t n_tokens, std::uint32_t m_a, std::uint32_t m_b,
                   std::uint32_t k, hipStream_t stream) {
  // One decode row of F16 projections whose K is whole four-step passes.
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a) |
                        reinterpret_cast<std::uintptr_t>(b) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (type != WeightType::kF16 || n_tokens != 1 || !aligned ||
      k % (32 * 4 * 4) != 0)
    return false;
  if (F16ShiftDecode()) {
    shift_launches.fetch_add(1, std::memory_order_relaxed);
    hipLaunchKernelGGL((SmallGemmPairKernel<WeightType::kF16Shift, 1, true>),
                       dim3((m_a + m_b + kSmallGemmRows - 1) / kSmallGemmRows),
                       dim3(kSmallGemmRows * 32), 0, stream, a, b, x, out_a,
                       out_b, m_a, m_b, k);
    return true;
  }
  hipLaunchKernelGGL((SmallGemmPairKernel<WeightType::kF16, 1, true>),
                     dim3((m_a + m_b + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, a, b, x, out_a,
                     out_b, m_a, m_b, k);
  return true;
}

F16DecodeLaunches F16DecodeLaunchCounts() {
  return {packed_launches.load(std::memory_order_relaxed),
          shift_launches.load(std::memory_order_relaxed)};
}

void CountF16ShiftLaunch() {
  shift_launches.fetch_add(1, std::memory_order_relaxed);
}

bool F16ShiftDecode() {
  int state = f16_shift_decode.load(std::memory_order_relaxed);
  if (state < 0) {
    // A refused value reads as off here; the upload refuses it by name.
    state = F16ShiftDecodeFromEnvironment().value_or(false) ? 1 : 0;
    f16_shift_decode.store(state, std::memory_order_relaxed);
  }
  return state == 1;
}

void SetF16ShiftDecode(bool on) {
  f16_shift_decode.store(on ? 1 : 0, std::memory_order_relaxed);
}

bool SmallGemmPairPacked(const void* a, const void* b, const float* x,
                         float* out_a, float* out_b, std::uint32_t n_tokens,
                         std::uint32_t m_a, std::uint32_t m_b, std::uint32_t k,
                         hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(a) |
                        reinterpret_cast<std::uintptr_t>(b) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (n_tokens != 1 || !aligned || k % (32 * 4 * 4) != 0)
    return false;
  packed_launches.fetch_add(1, std::memory_order_relaxed);
  hipLaunchKernelGGL(SmallGemmPairPackedKernel,
                     dim3((m_a + m_b + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream,
                     static_cast<const std::uint8_t*>(a),
                     static_cast<const std::uint8_t*>(b), x, out_a, out_b, m_a,
                     m_b, k);
  return true;
}

bool SmallGemmPacked(const void* packed, const float* x, float* out,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(packed) |
                        reinterpret_cast<std::uintptr_t>(x)) %
                           16 ==
                       0;
  if (!aligned || k % (32 * 4 * 4) != 0 || n_tokens == 0)
    return false;
  const auto* w = static_cast<const std::uint8_t*>(packed);
  packed_launches.fetch_add(1, std::memory_order_relaxed);
  std::uint32_t tokens = n_tokens;
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmPackedKernel<8, true, 4>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return true;
  }
  switch (tokens) {
    case 1:
      LaunchSmallGemmPacked<1>(w, x, out, m, k, stream);
      break;
    case 2:
      LaunchSmallGemmPacked<2>(w, x, out, m, k, stream);
      break;
    case 3:
      LaunchSmallGemmPacked<3>(w, x, out, m, k, stream);
      break;
    case 4:
      LaunchSmallGemmPacked<4>(w, x, out, m, k, stream);
      break;
    case 5:
      LaunchSmallGemmPacked<5>(w, x, out, m, k, stream);
      break;
    case 6:
      LaunchSmallGemmPacked<6>(w, x, out, m, k, stream);
      break;
    case 7:
      LaunchSmallGemmPacked<7>(w, x, out, m, k, stream);
      break;
    default:
      LaunchSmallGemmPacked<8>(w, x, out, m, k, stream);
      break;
  }
  return true;
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      if (F16ShiftDecode()) {
        shift_launches.fetch_add(1, std::memory_order_relaxed);
        return SmallGemmForType<WeightType::kF16Shift>(w, x, out, n_tokens, m,
                                                       k, stream);
      }
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kF16Shift:
      return SmallGemmForType<WeightType::kF16Shift>(w, x, out, n_tokens, m, k,
                                                     stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

}  // namespace gufo::models::qwen4exp::rocm
