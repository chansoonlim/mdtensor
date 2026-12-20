/**
 * @file
 * @brief Preserve binary32 results through a binary64 solve workspace.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
#include <cstdint>

namespace mdtensor::linalg::detail {

// A hardware conversion can treat a subnormal input as zero (DAZ).
// Its fraction counts exact units of 2^-149, normal in binary64.
constexpr double widen_float_result(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if (bits & 0x7f800000u)
        return value;
    const double mag = (bits & 0x007fffffu) * 0x1p-149;
    const auto sign = std::uint64_t{bits >> 31} << 63;
    return std::bit_cast<double>(sign | std::bit_cast<std::uint64_t>(mag));
}

// A hardware conversion can flush a subnormal result to zero (FTZ).
// Round finite, in-range magnitudes below 2^-126 to the nearest even
// number of 2^-149 units. The carry can produce the smallest normal.
constexpr float store_float_result(double value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    const auto exponent = unsigned(bits >> 52) & 0x7ffu;
    if (exponent >= 1023 - 126)
        return static_cast<float>(value);
    const auto sign = static_cast<std::uint32_t>(bits >> 63) << 31;
    if (exponent < 1023 - 150)
        return std::bit_cast<float>(sign);

    constexpr auto unit = std::uint64_t{1} << 52;
    const auto mantissa = unit | (bits & (unit - 1));
    const auto shift = 1023 + 52 - 149 - exponent;
    const auto half = std::uint64_t{1} << (shift - 1);
    auto q = static_cast<std::uint32_t>(mantissa >> shift);
    const auto remainder = mantissa & (2 * half - 1);
    if (remainder > half || (remainder == half && (q & 1u)))
        ++q;
    return std::bit_cast<float>(sign | q);
}

} // namespace mdtensor::linalg::detail
