/**
 * @file
 * @brief Arithmetic and pivot checks shared by numerical factorizations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <limits>
#include <type_traits>

#include "../../core/core.hpp"

namespace mdtensor::linalg::detail {

// The final two axes of A must match one another and, for solve,
// the row axis of B. The leading batch dimensions broadcast separately.
template <typename T, std::size_t from_end>
using trailing_axis_t = core::slice_extents_type_t<
    std::remove_cvref_t<T>::rank() - from_end, 1,
    typename std::remove_cvref_t<T>::extents_type>;

template <typename A, typename... Rows>
concept square_matrix_c =
    core::arithmetic_md_c<A> && (std::remove_cvref_t<A>::rank() >= 2) &&
    (!core::is_always_different_extents<trailing_axis_t<A, 2>,
                                       trailing_axis_t<A, 1>, Rows...>());

template <typename B>
inline constexpr std::size_t rhs_rank_v =
    std::remove_cvref_t<B>::rank() == 1 ? 1 : 2;

template <typename A, typename B>
concept solve_inputs_c =
    core::arithmetic_md_c<B> && (std::remove_cvref_t<B>::rank() >= 1) &&
    square_matrix_c<A, trailing_axis_t<B, rhs_rank_v<B>>>;

template <core::mdspan_c A, core::mdspan_c... B>
constexpr void check_square(const A &a, const B &...b) {
    core::assert_same_extents(
        core::slice_extents<A::rank() - 2, 1>(a.extents()),
        core::slice_extents_from_right<1>(a.extents()),
        core::slice_extents<B::rank() - rhs_rank_v<B>, 1>(b.extents())...);
}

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
