#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_F16_PACK_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_F16_PACK_HPP_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4exp {

/// An exact packed form of F16 projection rows whose values came from BF16
/// ones (a BF16 projection uploaded as F16), read by the decode-width
/// projection in place of the F16 rows.
///
/// Such a value has at most eight significant bits, so it is a sign, seven
/// mantissa bits and an exponent. Per 32 consecutive weights of a row the
/// packed row holds 32 bytes (sign in bit 7, the mantissa below it), 32
/// four-bit exponent offsets below the block's largest exponent (15 means
/// zero) and one base byte: the row is k sign-and-mantissa bytes, then k / 2
/// offset bytes, then k / 32 base bytes. A block that does not fit (a
/// non-zero value more than 14 binades below the largest, a value with more
/// than eight significant bits, or a non-finite one) has base
/// kPackedF16RawBase and its 32 F16 values in a side array, indexed by the
/// block's first four bytes. The float the kernel rebuilds is the one the
/// F16 value widens to, so the projection's output does not change.
///
/// GUFO_F16_PACKED_DECODE=1 makes the upload keep this copy beside the F16
/// rows (which the prefill and wide routes still read): 12.3 bits a weight on
/// top of the 16. Unset or "0", nothing is packed and nothing reads it.
inline constexpr const char* kF16PackedDecodeEnv = "GUFO_F16_PACKED_DECODE";
inline constexpr std::uint32_t kPackedF16RawBase = 255;

/// Unset, empty or "0" is off and "1" is on; anything else is refused.
[[nodiscard]] inline std::optional<bool> F16PackedDecodeFromEnvironment() {
  const char* value = std::getenv(kF16PackedDecodeEnv);
  if (value == nullptr)
    return false;
  const std::string_view text{value};
  if (text.empty() || text == "0")
    return false;
  if (text == "1")
    return true;
  return std::nullopt;
}

/// GUFO_F16_SHIFT_DECODE=1: the decode-width projections that read plain F16
/// rows (SmallGemm, its shared-expert pair launch and the fused router)
/// rebuild each float from the F16 bits with shifts in place of the
/// conversion; a subnormal or non-finite value still takes the conversion.
/// The float is the same, so the output does not change. Unset or "0", the
/// same kernels launch as without it.
inline constexpr const char* kF16ShiftDecodeEnv = "GUFO_F16_SHIFT_DECODE";

/// Unset, empty or "0" is off and "1" is on; anything else is refused.
[[nodiscard]] inline std::optional<bool> F16ShiftDecodeFromEnvironment() {
  const char* value = std::getenv(kF16ShiftDecodeEnv);
  if (value == nullptr)
    return false;
  const std::string_view text{value};
  if (text.empty() || text == "0")
    return false;
  if (text == "1")
    return true;
  return std::nullopt;
}

/// Bytes of one packed row of k weights (k a multiple of 32).
[[nodiscard]] constexpr std::size_t PackedF16RowBytes(std::size_t k) noexcept {
  return k + k / 2 + k / 32;
}

/// Raw blocks reserved for `rows` rows of k weights: one block in 32, far
/// above what trained projections need (about one in 300). A tensor that
/// needs more is not packed.
[[nodiscard]] constexpr std::size_t PackedF16RawBlocks(std::size_t rows,
                                                       std::size_t k) noexcept {
  return std::max<std::size_t>(1, rows * (k / 32) / 32);
}

/// Device bytes of the packed copy: the rows, then the raw blocks.
[[nodiscard]] constexpr std::size_t PackedF16Bytes(std::size_t rows,
                                                   std::size_t k) noexcept {
  return rows * PackedF16RowBytes(k) + PackedF16RawBlocks(rows, k) * 64;
}

/// The widened bits of an F16 value (exact).
[[nodiscard]] inline std::uint32_t F16Bits(std::uint16_t half) noexcept {
  return std::bit_cast<std::uint32_t>(
      static_cast<float>(std::bit_cast<_Float16>(half)));
}

/// Packs `rows` rows of k F16 weights into `out` (PackedF16Bytes(rows, k)
/// bytes, zeroed here). Returns the raw blocks used, or nullopt when they
/// exceed the reserve (the tensor then stays unpacked).
[[nodiscard]] inline std::optional<std::size_t> PackF16Rows(
    const std::uint16_t* w, std::size_t rows, std::size_t k,
    std::uint8_t* out) {
  const std::size_t row_bytes = PackedF16RowBytes(k);
  const std::size_t reserve = PackedF16RawBlocks(rows, k);
  std::memset(out, 0, PackedF16Bytes(rows, k));
  std::uint8_t* raw = out + rows * row_bytes;
  std::size_t used = 0;
  for (std::size_t row = 0; row < rows; ++row) {
    std::uint8_t* sm = out + row * row_bytes;
    std::uint8_t* nib = sm + k;
    std::uint8_t* base = nib + k / 2;
    for (std::size_t b = 0; b < k / 32; ++b) {
      const std::uint16_t* v = w + row * k + b * 32;
      std::uint32_t bits[32];
      std::uint32_t top = 0;
      bool fits = true;
      for (int i = 0; i < 32; ++i) {
        bits[i] = F16Bits(v[i]);
        fits = fits && (bits[i] & 0xFFFFU) == 0;
        if ((bits[i] & 0x7FFFFFFFU) != 0)
          top = std::max(top, (bits[i] >> 23) & 0xFFU);
      }
      for (int i = 0; i < 32 && fits; ++i) {
        if ((bits[i] & 0x7FFFFFFFU) != 0)
          fits = top - ((bits[i] >> 23) & 0xFFU) <= 14;
      }
      fits = fits && top < kPackedF16RawBase;
      if (!fits) {
        if (used == reserve)
          return std::nullopt;
        const auto index = static_cast<std::uint32_t>(used);
        std::memcpy(sm + b * 32, &index, 4);
        base[b] = static_cast<std::uint8_t>(kPackedF16RawBase);
        std::memcpy(raw + used * 64, v, 64);
        ++used;
        continue;
      }
      base[b] = static_cast<std::uint8_t>(top);
      for (int i = 0; i < 32; ++i) {
        const bool zero = (bits[i] & 0x7FFFFFFFU) == 0;
        const std::uint32_t offset =
            zero ? 15U : top - ((bits[i] >> 23) & 0xFFU);
        sm[b * 32 + i] = static_cast<std::uint8_t>(((bits[i] >> 24) & 0x80U) |
                                                    ((bits[i] >> 16) & 0x7FU));
        nib[(b * 32 + i) / 2] |=
            static_cast<std::uint8_t>(offset << (4 * (i % 2)));
      }
    }
  }
  return used;
}

/// The widened bits of weight `i` of row `row` as the packed copy decodes it
/// (the host mirror of the kernel's unpack).
[[nodiscard]] inline std::uint32_t PackedF16Bits(const std::uint8_t* packed,
                                                 std::size_t rows,
                                                 std::size_t k, std::size_t row,
                                                 std::size_t i) noexcept {
  const std::size_t row_bytes = PackedF16RowBytes(k);
  const std::uint8_t* sm = packed + row * row_bytes;
  const std::uint8_t* nib = sm + k;
  const std::uint8_t* base = nib + k / 2;
  const std::uint32_t b = base[i / 32];
  if (b == kPackedF16RawBase) {
    std::uint32_t index;
    std::memcpy(&index, sm + (i & ~std::size_t{31}), 4);
    std::uint16_t half;
    std::memcpy(&half,
                packed + rows * row_bytes + std::size_t{index} * 64 +
                    (i % 32) * 2,
                2);
    return F16Bits(half);
  }
  const std::uint32_t s = sm[i];
  const std::uint32_t o = (nib[i / 2] >> (4 * (i % 2))) & 0xFU;
  const std::uint32_t sign = (s & 0x80U) << 24;
  return o == 15U ? sign : sign | ((b - o) << 23) | ((s & 0x7FU) << 16);
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_F16_PACK_HPP_
