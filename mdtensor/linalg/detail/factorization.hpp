/**
 * @file
 * @brief Arithmetic and pivot checks shared by numerical factorizations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <type_traits>

#include "../../core/core.hpp"

namespace mdtensor::linalg::detail {

// As in divide(), integral dtypes request floating division. Even a matrix
// with an exact integer inverse can require fractional elimination steps.
template <typename dtype, typename... Ts>
using factorization_type_t =
    std::conditional_t<core::integral_c<core::calc_type_t<dtype, Ts...>>,
                       double, core::calc_type_t<dtype, Ts...>>;

// Scale each matrix separately. Use the largest entry rather than a row
// sum so scaling a well-conditioned matrix cannot overflow the norm.
template <core::floating_c T>
[[nodiscard]] constexpr T pivot_tolerance(const auto &a) {
    using limits = std::numeric_limits<T>;
    using index_t = typename std::remove_cvref_t<decltype(a)>::index_type;
    T scale{};
    for (index_t i = 0; i < a.extent(0); i++) {
        for (index_t j = 0; j < a.extent(1); j++) {
            const T x = static_cast<T>(a(i, j));
            const T mag = x < 0 ? -x : x;
            if (!(mag <= limits::max())) {
                return limits::max();
            }
            if (mag > scale) {
                scale = mag;
            }
        }
    }
    return (static_cast<T>(a.extent(0)) * limits::epsilon()) * scale;
}

template <core::floating_c T>
[[nodiscard]] constexpr bool usable_pivot(T x, T tolerance) {
    const T mag = x < 0 ? -x : x;
    return mag > tolerance && mag <= std::numeric_limits<T>::max();
}

} // namespace mdtensor::linalg::detail
