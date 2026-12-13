// Times the decode-width F16 projection (SmallGemm over F16 weights, the
// route BF16 projections take after their upload) against a variant that
// reads an exact packed form of the same weights and rebuilds each one in
// registers (diagnostic; the engine does not use the packed form).
//
// The packed form, per 32 consecutive weights of a row: 32 bytes (sign in
// bit 7, the seven mantissa bits), 32 four-bit exponent offsets below the
// block's largest exponent (15 means zero) and one base byte. A block that
// does not fit (a non-zero value more than 14 binades below the largest, or
// a value that is not a BF16 one) keeps base 255 and its 32 F16 values in a
// side array, indexed by the block's first four bytes. Every F16 value that
// came from a BF16 one has at most eight significant bits, so the rebuilt
// float is the one __half2float gives and the output is the plain kernel's.
//
// packed_f16_bench [reps] [pool_mb] [burst]
//
// One line per shape and token count: the median launch time of each route
// (the engine's kernel, the packed one, and as a control this file's row
// body on the plain bytes)
// over a weight pool larger than the last-level cache, their ratio, the read
// rate of each on its own bytes, and whether every output matched bytewise.
// A timed sample is a burst of launches on consecutive pool slots (a single
// decode-width launch is tens of microseconds), reported per launch.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr unsigned kRowsPerBlock = 4;
constexpr std::uint32_t kRawBase = 255;

/// Bytes of one packed row of k weights: k sign-and-mantissa bytes, k / 2
/// offset bytes, k / 32 base bytes.
constexpr std::size_t PackedRowBytes(std::size_t k) {
  return k + k / 2 + k / 32;
}

/// SmallGemmRow's whole-pass path for F16 weights: the same lane-to-element
/// mapping, the same products and the same accumulation order. kPacked: the
/// four weights of a step are rebuilt from the packed row; otherwise they are
/// the plain F16 row's (the control: this body on the engine's own bytes).
/// Every load of a pass of kSteps steps is issued before any is used; the
/// rare raw block is read again where it is used, so no load waits on a
/// branch.
template<bool kPacked, unsigned tokens, unsigned kSteps>
__global__ void PackedGemmKernel(const std::uint8_t* w, const std::uint16_t* raw,
                                 const float* x, float* out, std::uint32_t m,
                                 std::uint32_t k) {
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  const std::uint8_t* sm =
      w + (kPacked ? PackedRowBytes(k) : std::size_t{k} * 2) * row;
  const std::uint8_t* nib = sm + k;
  const std::uint8_t* base = nib + k / 2;
  const std::uint32_t stride = warpSize * 4;
  float acc[tokens] = {};
  for (std::uint32_t i_base = lane * 4; i_base < k; i_base += stride * kSteps) {
    std::uint32_t s4[kSteps];
    std::uint32_t o4[kSteps];
    std::uint32_t bb[kSteps];
    ushort4 h4[kSteps];
    float xv[kSteps][tokens][4];
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      const std::uint32_t i0 = i_base + st * stride;
      if constexpr (kPacked) {
        s4[st] = reinterpret_cast<const std::uint32_t*>(
            static_cast<const void*>(sm))[i0 / 4];
        o4[st] = reinterpret_cast<const std::uint16_t*>(
            static_cast<const void*>(nib))[i0 / 4];
        bb[st] = base[i0 / 32];
      } else {
        h4[st] = reinterpret_cast<const ushort4*>(
            static_cast<const void*>(sm))[i0 / 4];
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        const float4 x4 = reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(j) * k)[i0 / 4];
        xv[st][j][0] = x4.x;
        xv[st][j][1] = x4.y;
        xv[st][j][2] = x4.z;
        xv[st][j][3] = x4.w;
      }
    }
#pragma unroll
    for (unsigned st = 0; st < kSteps; ++st) {
      float wv[4];
      if constexpr (kPacked) {
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          const std::uint32_t s = (s4[st] >> (8 * r)) & 0xFFU;
          const std::uint32_t o = (o4[st] >> (4 * r)) & 0xFU;
          const std::uint32_t sign = (s & 0x80U) << 24;
          const std::uint32_t bits =
              sign | ((bb[st] - o) << 23) | ((s & 0x7FU) << 16);
          wv[r] = __uint_as_float(o == 15U ? sign : bits);
        }
        if (__builtin_expect(bb[st] == kRawBase, 0)) {
          const std::uint32_t i0 = i_base + st * stride;
          const std::uint32_t index = reinterpret_cast<const std::uint32_t*>(
              static_cast<const void*>(sm))[(i0 & ~31U) / 4];
          h4[st] = reinterpret_cast<const ushort4*>(
              static_cast<const void*>(raw))[std::size_t{index} * 8 +
                                             (i0 & 31U) / 4];
          wv[0] = __half2float(__ushort_as_half(h4[st].x));
          wv[1] = __half2float(__ushort_as_half(h4[st].y));
          wv[2] = __half2float(__ushort_as_half(h4[st].z));
          wv[3] = __half2float(__ushort_as_half(h4[st].w));
        }
      } else {
        wv[0] = __half2float(__ushort_as_half(h4[st].x));
        wv[1] = __half2float(__ushort_as_half(h4[st].y));
        wv[2] = __half2float(__ushort_as_half(h4[st].z));
        wv[3] = __half2float(__ushort_as_half(h4[st].w));
      }
#pragma unroll
      for (unsigned j = 0; j < tokens; ++j) {
        float a = acc[j];
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
          a = __builtin_fmaf(wv[r], xv[st][j][r], a);
        }
        acc[j] = Materialize(a);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

/// A plain read of `bytes` (sixteen per thread per step), folded to one
/// value per block so the loads cannot be dropped: the read rate of the day.
__global__ void ReadKernel(const std::uint8_t* p, std::size_t bytes,
                           std::uint32_t* out) {
  const std::size_t words = bytes / 16;
  const std::size_t per_block = (words + gridDim.x - 1) / gridDim.x;
  const std::size_t first = std::size_t{blockIdx.x} * per_block;
  const std::size_t last = first + per_block < words ? first + per_block : words;
  std::uint32_t fold = 0;
  for (std::size_t i = first + threadIdx.x; i < last; i += blockDim.x) {
    const uint4 v =
        reinterpret_cast<const uint4*>(static_cast<const void*>(p))[i];
    fold ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  atomicXor(out + blockIdx.x, fold);
}

}  // namespace

/// The launch SmallGemm makes for F16 weights of whole passes: sixteen steps
/// in flight at one token on 2048+ rows, else four. `packed` reads the packed
/// row (and `raw`); otherwise `w` is the plain F16 row.
template<bool kPacked>
void LaunchLocal(const std::uint8_t* w, const std::uint16_t* raw,
                 const float* x, float* out, std::uint32_t tokens,
                 std::uint32_t m, std::uint32_t k, hipStream_t stream) {
  const dim3 grid((m + kRowsPerBlock - 1) / kRowsPerBlock);
  const dim3 block(kRowsPerBlock * 32);
  const bool wide = tokens == 1 && m >= 2048 && k % (32 * 4 * 16) == 0;
  if (k % (32 * 4 * 4) != 0) {
    throw std::logic_error("packed projection needs whole four-step passes");
  }
  if (wide) {
    hipLaunchKernelGGL((PackedGemmKernel<kPacked, 1, 16>), grid, block, 0,
                       stream, w, raw, x, out, m, k);
    return;
  }
  switch (tokens) {
    case 1:
      hipLaunchKernelGGL((PackedGemmKernel<kPacked, 1, 4>), grid, block, 0,
                         stream, w, raw, x, out, m, k);
      return;
    case 2:
      hipLaunchKernelGGL((PackedGemmKernel<kPacked, 2, 4>), grid, block, 0,
                         stream, w, raw, x, out, m, k);
      return;
    case 4:
      hipLaunchKernelGGL((PackedGemmKernel<kPacked, 4, 4>), grid, block, 0,
                         stream, w, raw, x, out, m, k);
      return;
    case 8:
      hipLaunchKernelGGL((PackedGemmKernel<kPacked, 8, 4>), grid, block, 0,
                         stream, w, raw, x, out, m, k);
      return;
    default:
      throw std::logic_error("packed projection bench takes 1, 2, 4 or 8 rows");
  }
}

void PackedGemm(const std::uint8_t* w, const std::uint16_t* raw, const float* x,
                float* out, std::uint32_t tokens, std::uint32_t m,
                std::uint32_t k, hipStream_t stream) {
  LaunchLocal<true>(w, raw, x, out, tokens, m, k, stream);
}

/// The control: the plain F16 row through this file's row body.
void LocalGemm(const std::uint8_t* w, const float* x, float* out,
               std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  LaunchLocal<false>(w, nullptr, x, out, tokens, m, k, stream);
}

void ReadBytes(const void* p, std::size_t bytes, std::uint32_t* out,
               hipStream_t stream) {
  hipLaunchKernelGGL(ReadKernel, dim3(1024), dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(p), bytes, out);
}

}  // namespace gufo::models::qwen4exp::rocm

namespace {

namespace q = gufo::models::qwen4exp::rocm;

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

float Uniform(std::uint32_t* state) {
  return (static_cast<float>(Next(state) >> 8) + 0.5F) / 16777216.0F;
}

/// Normal values of deviation 0.02 rounded to BF16 (eight significant bits)
/// and narrowed to F16, as a BF16 projection is at upload.
std::vector<_Float16> Weights(std::size_t count, std::uint32_t seed) {
  std::vector<_Float16> w(count);
  for (std::size_t i = 0; i < count; i += 2) {
    const float radius = 0.02F * std::sqrt(-2.0F * std::log(Uniform(&seed)));
    const float angle = 6.28318530718F * Uniform(&seed);
    const float pair[2] = {radius * std::cos(angle), radius * std::sin(angle)};
    for (std::size_t j = 0; j < 2 && i + j < count; ++j) {
      const std::uint32_t bits =
          (std::bit_cast<std::uint32_t>(pair[j]) + 0x8000U) & 0xFFFF0000U;
      w[i + j] = static_cast<_Float16>(std::bit_cast<float>(bits));
    }
  }
  return w;
}

std::vector<float> Activations(std::size_t count, std::uint32_t seed) {
  std::vector<float> x(count);
  for (auto& v : x)
    v = static_cast<float>(static_cast<int>(Next(&seed) % 2001) - 1000) /
        1000.0F;
  return x;
}

struct Packed {
  std::vector<std::uint8_t> rows;
  std::vector<std::uint16_t> raw;
  std::size_t blocks = 0;
  std::size_t flagged = 0;
};

/// Packs m rows of k F16 weights.
Packed Pack(const std::vector<_Float16>& w, std::size_t m, std::size_t k) {
  Packed p;
  const std::size_t row_bytes = q::PackedRowBytes(k);
  p.rows.assign(m * row_bytes, 0);
  for (std::size_t row = 0; row < m; ++row) {
    std::uint8_t* sm = p.rows.data() + row * row_bytes;
    std::uint8_t* nib = sm + k;
    std::uint8_t* base = nib + k / 2;
    for (std::size_t b = 0; b < k / 32; ++b) {
      const _Float16* v = w.data() + row * k + b * 32;
      std::uint32_t bits[32];
      std::uint32_t top = 0;
      bool fits = true;
      for (int i = 0; i < 32; ++i) {
        bits[i] = std::bit_cast<std::uint32_t>(static_cast<float>(v[i]));
        fits = fits && (bits[i] & 0xFFFFU) == 0;
        if ((bits[i] & 0x7FFFFFFFU) != 0)
          top = std::max(top, (bits[i] >> 23) & 0xFFU);
      }
      for (int i = 0; i < 32 && fits; ++i) {
        if ((bits[i] & 0x7FFFFFFFU) != 0)
          fits = top - ((bits[i] >> 23) & 0xFFU) <= 14;
      }
      fits = fits && top < 255;
      ++p.blocks;
      if (!fits) {
        const auto index = static_cast<std::uint32_t>(p.raw.size() / 32);
        std::memcpy(sm + b * 32, &index, 4);
        base[b] = 255;
        for (int i = 0; i < 32; ++i)
          p.raw.push_back(std::bit_cast<std::uint16_t>(v[i]));
        ++p.flagged;
        continue;
      }
      base[b] = static_cast<std::uint8_t>(top);
      for (int i = 0; i < 32; ++i) {
        const bool zero = (bits[i] & 0x7FFFFFFFU) == 0;
        const std::uint32_t offset = zero ? 15 : top - ((bits[i] >> 23) & 0xFFU);
        sm[b * 32 + i] = static_cast<std::uint8_t>(((bits[i] >> 24) & 0x80U) |
                                                    ((bits[i] >> 16) & 0x7FU));
        nib[(b * 32 + i) / 2] |=
            static_cast<std::uint8_t>(offset << (4 * (i % 2)));
      }
    }
  }
  if (p.raw.empty())
    p.raw.assign(32, 0);
  return p;
}

/// The host decode of the packed form, for the round-trip check.
bool RoundTrips(const Packed& p, const std::vector<_Float16>& w, std::size_t m,
                std::size_t k) {
  const std::size_t row_bytes = q::PackedRowBytes(k);
  for (std::size_t row = 0; row < m; ++row) {
    const std::uint8_t* sm = p.rows.data() + row * row_bytes;
    const std::uint8_t* nib = sm + k;
    const std::uint8_t* base = nib + k / 2;
    for (std::size_t i = 0; i < k; ++i) {
      const std::uint32_t b = base[i / 32];
      std::uint32_t bits;
      if (b == 255) {
        std::uint32_t index;
        std::memcpy(&index, sm + (i & ~std::size_t{31}), 4);
        bits = std::bit_cast<std::uint32_t>(static_cast<float>(
            std::bit_cast<_Float16>(p.raw[std::size_t{index} * 32 + i % 32])));
      } else {
        const std::uint32_t s = sm[i];
        const std::uint32_t o = (nib[i / 2] >> (4 * (i % 2))) & 0xFU;
        const std::uint32_t sign = (s & 0x80U) << 24;
        bits = o == 15 ? sign : sign | ((b - o) << 23) | ((s & 0x7FU) << 16);
      }
      if (bits != std::bit_cast<std::uint32_t>(static_cast<float>(w[row * k + i])))
        return false;
    }
  }
  return true;
}

void* Alloc(std::size_t bytes) {
  void* p = nullptr;
  CheckHip(hipMalloc(&p, bytes), "hipMalloc");
  return p;
}

float Median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Shape {
  const char* name;
  std::uint32_t m;
  std::uint32_t k;
};

}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 240;
  const std::size_t pool_bytes =
      (argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1536) << 20;
  const std::size_t burst = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 8;
  // Qwen4-35B-A3B's decode projections (rows x columns).
  const Shape shapes[] = {
      {"ssm_in", 12288, 2048},
      {"attn_qkv", 9216, 2048},
      {"ssm_out", 2048, 4096},
      {"attn_out", 2048, 4096},
  };
  const std::uint32_t token_counts[] = {1, 2, 4, 8};
  hipEvent_t start;
  hipEvent_t stop;
  CheckHip(hipEventCreate(&start), "hipEventCreate");
  CheckHip(hipEventCreate(&stop), "hipEventCreate");
  const auto timed = [&](const auto& launch) {
    float ms = 0.0F;
    CheckHip(hipEventRecord(start, nullptr), "hipEventRecord");
    launch();
    CheckHip(hipEventRecord(stop, nullptr), "hipEventRecord");
    CheckHip(hipEventSynchronize(stop), "hipEventSynchronize");
    CheckHip(hipEventElapsedTime(&ms, start, stop), "hipEventElapsedTime");
    return ms;
  };
  bool all_identical = true;
  bool all_local_identical = true;
  double ratio_sum = 0.0;
  double ratio8_sum = 0.0;
  std::uint32_t seed = 20261213U;
  for (const Shape& s : shapes) {
    const std::size_t count = std::size_t{s.m} * s.k;
    const std::vector<_Float16> host = Weights(count, seed++);
    const Packed packed = Pack(host, s.m, s.k);
    const bool round_trip = RoundTrips(packed, host, s.m, s.k);
    const std::size_t plain_bytes = count * 2;
    const std::size_t packed_bytes = packed.rows.size();
    const std::size_t raw_bytes = packed.raw.size() * 2;
    // Each slot is 16-byte aligned: plain rows; packed rows then the raw
    // blocks. Slots are distinct memory with the same contents.
    const std::size_t plain_slot = (plain_bytes + 15) / 16 * 16;
    const std::size_t packed_rows_slot = (packed_bytes + 15) / 16 * 16;
    const std::size_t packed_slot = packed_rows_slot + (raw_bytes + 15) / 16 * 16;
    const std::size_t slots = std::max<std::size_t>(4, pool_bytes / plain_slot);
    auto* plain = static_cast<std::uint8_t*>(Alloc(slots * plain_slot));
    auto* pack = static_cast<std::uint8_t*>(Alloc(slots * packed_slot));
    for (std::size_t i = 0; i < slots; ++i) {
      CheckHip(hipMemcpy(plain + i * plain_slot, host.data(), plain_bytes,
                         hipMemcpyHostToDevice),
               "upload plain");
      CheckHip(hipMemcpy(pack + i * packed_slot, packed.rows.data(),
                         packed_bytes, hipMemcpyHostToDevice),
               "upload packed");
      CheckHip(hipMemcpy(pack + i * packed_slot + packed_rows_slot,
                         packed.raw.data(), raw_bytes, hipMemcpyHostToDevice),
               "upload raw");
    }
    std::printf(
        "shape %s %ux%u slots %zu plain_mb %.1f packed_mb %.1f bits %.3f "
        "flagged %.5f round_trip %s\n",
        s.name, s.m, s.k, slots, plain_bytes / 1048576.0,
        (packed_bytes + raw_bytes) / 1048576.0,
        8.0 * (packed_bytes + raw_bytes) / count,
        static_cast<double>(packed.flagged) / packed.blocks,
        round_trip ? "exact" : "MISMATCH");
    all_identical = all_identical && round_trip;
    // The read rate of the day on the plain pool.
    {
      auto* fold = static_cast<std::uint32_t*>(Alloc(1024 * 4));
      CheckHip(hipMemset(fold, 0, 1024 * 4), "hipMemset");
      std::vector<float> ms;
      for (int i = 0; i < 5; ++i)
        ms.push_back(timed([&] {
          q::ReadBytes(plain, slots * plain_slot, fold, nullptr);
        }));
      std::printf("read %s pool_gb %.2f ms %.3f gbps %.1f\n", s.name,
                  slots * plain_slot / 1e9, Median(ms),
                  slots * plain_slot / 1e6 / Median(ms));
      CheckHip(hipFree(fold), "hipFree");
    }
    for (const std::uint32_t tokens : token_counts) {
      auto* x = static_cast<float*>(Alloc(std::size_t{tokens} * s.k * 4));
      const std::vector<float> hx = Activations(std::size_t{tokens} * s.k, 77U);
      CheckHip(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice),
               "upload x");
      const std::size_t out_bytes = std::size_t{tokens} * s.m * 4;
      auto* out_a = static_cast<float*>(Alloc(out_bytes));
      auto* out_b = static_cast<float*>(Alloc(out_bytes));
      auto* out_c = static_cast<float*>(Alloc(out_bytes));
      std::vector<std::uint8_t> ha(out_bytes);
      std::vector<std::uint8_t> hb(out_bytes);
      std::vector<std::uint8_t> hc(out_bytes);
      std::vector<float> ta;
      std::vector<float> tb;
      std::vector<float> tc;
      bool identical = true;
      bool local_identical = true;
      for (int rep = -4; rep < reps; ++rep) {
        const std::size_t first = static_cast<std::size_t>(rep + 4) * burst;
        const auto launch_a = [&] {
          for (std::size_t i = 0; i < burst; ++i) {
            const std::size_t slot = (first + i) % slots;
            q::SmallGemm(plain + slot * plain_slot, q::WeightType::kF16, x,
                         out_a, tokens, s.m, s.k, nullptr);
          }
        };
        const auto launch_b = [&] {
          for (std::size_t i = 0; i < burst; ++i) {
            const std::uint8_t* rows = pack + (first + i) % slots * packed_slot;
            q::PackedGemm(rows,
                          reinterpret_cast<const std::uint16_t*>(
                              static_cast<const void*>(rows + packed_rows_slot)),
                          x, out_b, tokens, s.m, s.k, nullptr);
          }
        };
        // Alternate which of the plain and packed routes goes first; each
        // reads slots last touched a whole pool ago. The control reads the
        // plain slots again on its own, later pool position.
        float a = 0.0F;
        float b = 0.0F;
        if (rep % 2 == 0) {
          a = timed(launch_a);
          b = timed(launch_b);
        } else {
          b = timed(launch_b);
          a = timed(launch_a);
        }
        float c = 0.0F;
        {
          c = timed([&] {
            for (std::size_t i = 0; i < burst; ++i) {
              const std::size_t slot = (first + slots / 2 + i) % slots;
              q::LocalGemm(plain + slot * plain_slot, x, out_c, tokens, s.m,
                           s.k, nullptr);
            }
          });
        }
        if (rep >= 0) {
          ta.push_back(a / static_cast<float>(burst));
          tb.push_back(b / static_cast<float>(burst));
          tc.push_back(c / static_cast<float>(burst));
        }
        CheckHip(hipMemcpy(ha.data(), out_a, out_bytes, hipMemcpyDeviceToHost),
                 "read a");
        CheckHip(hipMemcpy(hb.data(), out_b, out_bytes, hipMemcpyDeviceToHost),
                 "read b");
        CheckHip(hipMemcpy(hc.data(), out_c, out_bytes, hipMemcpyDeviceToHost),
                 "read c");
        // Each route against the engine's output of this same repetition.
        identical = identical && std::memcmp(ha.data(), hb.data(), out_bytes) == 0;
        local_identical =
            local_identical && std::memcmp(ha.data(), hc.data(), out_bytes) == 0;
      }
      const float ma = Median(ta);
      const float mb = Median(tb);
      const float mc = Median(tc);
      std::printf(
          "row %s tokens %u plain_ms %.4f packed_ms %.4f ratio %.4f "
          "plain_gbps %.1f packed_gbps %.1f local_ms %.4f local_ratio %.4f "
          "local_identical %s identical %s\n",
          s.name, tokens, ma, mb, mb / ma, plain_bytes / 1e6 / ma,
          (packed_bytes + raw_bytes) / 1e6 / mb, mc, mc / ma,
          local_identical ? "yes" : "NO", identical ? "yes" : "NO");
      all_identical = all_identical && identical;
      all_local_identical = all_local_identical && local_identical;
      if (tokens == 1)
        ratio_sum += mb / ma;
      if (tokens == 8)
        ratio8_sum += mb / ma;
      CheckHip(hipFree(x), "hipFree");
      CheckHip(hipFree(out_a), "hipFree");
      CheckHip(hipFree(out_b), "hipFree");
      CheckHip(hipFree(out_c), "hipFree");
    }
    CheckHip(hipFree(plain), "hipFree");
    CheckHip(hipFree(pack), "hipFree");
  }
  std::printf("summary R %.4f R8 %.4f local_identical %s identical %s\n",
              ratio_sum / 4.0, ratio8_sum / 4.0,
              all_local_identical ? "yes" : "NO", all_identical ? "yes" : "NO");
  return all_identical ? 0 : 1;
}
