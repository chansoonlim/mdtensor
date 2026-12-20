/**
 * @file
 * @brief Scalar square root shared by math and linear algebra.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace mdtensor::ufunc::detail {

template <std::floating_point T>
using sqrt_work_type_t = std::conditional_t<
    (std::numeric_limits<T>::digits < std::numeric_limits<double>::digits),
    double,
    std::conditional_t<(std::numeric_limits<T>::digits <
                        std::numeric_limits<long double>::digits),
                       long double, T>>;

template <std::floating_point T>
[[nodiscard]]
constexpr T sqrt_constexpr_impl(T x) noexcept {
    using limits = std::numeric_limits<T>;

    static_assert(limits::radix == 2);
    static_assert(limits::has_infinity && limits::has_quiet_NaN);

    if (x != x || x == T{0} || x == limits::infinity()) {
        return x;
    }

    if (x < T{0}) {
        return limits::quiet_NaN();
    }

    T scale = T{1};

    while (x >= T{0x1p64}) {
        x *= T{0x1p-64};
        scale *= T{0x1p32};
    }

    while (x < T{0x1p-64}) {
        x *= T{0x1p64};
        scale *= T{0x1p-32};
    }

    while (x >= T{4}) {
        x *= T{0.25};
        scale *= T{2};
    }

    while (x < T{1}) {
        x *= T{4};
        scale *= T{0.5};
    }

    T current = T{2};

    for (std::size_t n = 0; n < limits::digits; n++) {
        const T next = (current + x / current) * T{0.5};

        if (next >= current) {
            break;
        }

        current = next;
    }

    return current * scale;
}

template <std::floating_point T>
[[nodiscard]]
constexpr T scalar_sqrt(T x) noexcept {
    // std::sqrt need not support constant evaluation until C++26.
    if (!std::is_constant_evaluated()) {
        return std::sqrt(x);
    }

    using work_t = sqrt_work_type_t<T>;

    return static_cast<T>(sqrt_constexpr_impl(static_cast<work_t>(x)));
}

} // namespace mdtensor::ufunc::detail
