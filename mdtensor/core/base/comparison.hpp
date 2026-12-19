/**
 * @file
 * @brief Comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <compare>
#include <limits>
#include <utility>

#include "type/type.hpp"

namespace mdtensor::core {
namespace detail {

template <integral_c I, floating_c F>
[[nodiscard]] constexpr std::partial_ordering compare_mixed(I i, F f) noexcept {
    using real_t = promote_type_t<I, F>;
    using limits = std::numeric_limits<I>;

    if (f != f) {
        return std::partial_ordering::unordered;
    }
    if constexpr (limits::digits <= std::numeric_limits<real_t>::digits) {
        return static_cast<real_t>(i) <=> static_cast<real_t>(f);

    } else {
        // The exclusive upper bound is an exact power of two, even when
        // converting max() to F would round it up. Check before truncating.
        constexpr F upper = static_cast<F>(limits::max() / 2 + 1) * 2;
        constexpr F lower = limits::is_signed ? -upper : F{0};
        if (f < lower) {
            return std::partial_ordering::greater;
        }
        if (f >= upper) {
            return std::partial_ordering::less;
        }

        const I whole = static_cast<I>(f);
        if (i != whole) {
            return i <=> whole;
        }
        // Only the fractional part can still distinguish these values.
        return static_cast<F>(whole) <=> f;
    }
}

template <floating_c F, integral_c I>
[[nodiscard]] constexpr std::partial_ordering compare_mixed(F f, I i) noexcept {
    return 0 <=> compare_mixed(i, f);
}

} // namespace detail

[[nodiscard]] constexpr bool cmp_equal(const arithmetic_c auto &in1,
                                       const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_equal(+in1, +in2);

    } else if constexpr (floating_c<decltype(in1)> &&
                         floating_c<decltype(in2)>) {
        return in1 == in2;

    } else {
        return detail::compare_mixed(in1, in2) == 0;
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

    } else if constexpr (floating_c<decltype(in1)> &&
                         floating_c<decltype(in2)>) {
        return in1 < in2;

    } else {
        return detail::compare_mixed(in1, in2) < 0;
    }
}

[[nodiscard]] constexpr bool
cmp_less_equal(const arithmetic_c auto &in1,
               const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less_equal(+in1, +in2);

    } else if constexpr (floating_c<decltype(in1)> &&
                         floating_c<decltype(in2)>) {
        return in1 <= in2;

    } else {
        return detail::compare_mixed(in1, in2) <= 0;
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
