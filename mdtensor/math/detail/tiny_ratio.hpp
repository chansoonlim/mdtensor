/**
 * @file
 * @brief Gradual underflow for division and near-zero angles.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <limits>

#include "../../core/base/floating.hpp"

namespace mdtensor::core::detail {

// For normal x and y a quotient below min() requires an exponent gap
// of at least bias - 1. Even denorm_min() / epsilon() is normal.
template <binary_float T> constexpr bool tiny_ratio_possible(T x, T y) {
    using L = std::numeric_limits<T>;
    constexpr int shift = L::digits - 1;
    const auto a = fp_magnitude(x) >> shift;
    const auto b = fp_magnitude(y) >> shift;
    return (a == 0 || a + L::max_exponent - 2 <= b) &&
           fp_magnitude(y) >= fp_magnitude(L::epsilon()) &&
           fp_magnitude(y) <= fp_magnitude(L::max());
}

// Compute the quotient times 2^64. Scale a large denominator down
// instead of scaling the numerator up to keep the reciprocal normal.
// The ratio is too small to alter the rounding of atan(ratio).
template <binary_float T> inline T tiny_ratio(T x, T y) {
    constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
    constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
    const bool negative = fp_negative(x) != fp_negative(y);
    const bool large = fp_magnitude(y) > fp_magnitude(T{0x1p64});
    const T numerator = large ? x : scale_up_64(x);
    const T denominator = large ? y * T{0x1p-64} : y;
    const T q = numerator / denominator;
    if (fp_magnitude(q) >= fp_magnitude(low))
        return q * T{0x1p-64};

    const T units = std::abs(q) / step;
    return fp_from_units<T>(units, negative, [=] {
        return std::fma(-units, std::abs(denominator),
                        std::abs(numerator) / step);
    });
}

} // namespace mdtensor::core::detail
