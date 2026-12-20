/**
 * @file
 * @brief Comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "floating.hpp"
#include "type/type.hpp"

namespace mdtensor::core {

namespace detail {

// Signed magnitude ordering preserves subnormals even when comparisons
// are folded into a hardware min/max instruction. Both zeros share a
// key, and unordered operands fail all three ordered predicates.
template <class T, class Compare>
constexpr bool fp_compare(T a, T b, Compare compare) noexcept {
    if constexpr (binary_float<T>) {
        constexpr auto infinity =
            fp_magnitude(std::numeric_limits<T>::infinity());
        const auto key = [](T x) {
            using S = std::make_signed_t<fp_uint<T>>;
            const auto n = static_cast<S>(fp_magnitude(x));
            return fp_negative(x) ? -n : n;
        };
        return fp_magnitude(a) <= infinity && fp_magnitude(b) <= infinity &&
               compare(key(a), key(b));
    } else {
        return compare(a, b);
    }
}

} // namespace detail

// NumPy compares integer pairs without losing signedness or precision.
// A floating operand selects the promoted floating dtype for both inputs,
// including its rounding of large integers.
[[nodiscard]] constexpr bool cmp_equal(const arithmetic_c auto &in1,
                                       const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a == b; });
    }
}

[[nodiscard]] constexpr bool
cmp_not_equal(const arithmetic_c auto &in1,
              const arithmetic_c auto &in2) noexcept {
    return !cmp_equal(in1, in2);
}

[[nodiscard]] constexpr bool cmp_less(const arithmetic_c auto &in1,
                                      const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a < b; });
    }
}

[[nodiscard]] constexpr bool
cmp_less_equal(const arithmetic_c auto &in1,
               const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a <= b; });
    }
}

[[nodiscard]] constexpr bool
cmp_greater(const arithmetic_c auto &in1,
            const arithmetic_c auto &in2) noexcept {
    return cmp_less(in2, in1);
}

[[nodiscard]] constexpr bool
cmp_greater_equal(const arithmetic_c auto &in1,
                  const arithmetic_c auto &in2) noexcept {
    return cmp_less_equal(in2, in1);
}

} // namespace mdtensor::core
