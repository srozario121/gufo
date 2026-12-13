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
// decode of the packed copy is checked against every weight.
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
