/**
 * @file
 * @brief Arithmetic and pivot checks shared by numerical factorizations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include "../../core/core.hpp"

namespace mdtensor::linalg::detail {

// The final two axes of A must match one another and, for solve,
// the row axis of B. The leading batch dimensions broadcast separately.
template <typename T, std::size_t from_end>
using trailing_axis_t =
    core::slice_extents_type_t<std::remove_cvref_t<T>::rank() - from_end, 1,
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

inline constexpr std::size_t factorization_stack_bytes = 64 * 1024;

// In each validated system the two axes of A, the RHS rows and the
// solution rows agree. dyn is the largest size_t, so any known size wins.
template <std::size_t RhsRows, core::mdspan_c A, core::mdspan_c X>
inline constexpr auto solve_order_v = std::min(
    {A::static_extent(0), A::static_extent(1), RhsRows, X::static_extent(0)});

// Only infer new static LU storage for small (up to 4 KiB) systems.
template <core::floating_c Work, std::size_t RhsRows, std::size_t Reserved = 0,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr auto solve_workspace_extents(const A &a, const X &) {
    using index_t = typename A::index_type;
    constexpr auto n = solve_order_v<RhsRows, A, X>;
    if constexpr (n > 0 && n <= 4096 / sizeof(Work) / n &&
                  n <= std::numeric_limits<index_t>::max() / n) {
        return core::extents<index_t, n, n>{};
    } else {
        // Bound existing static arrays too. Budget four scalar slots for
        // each row record, one for a pivot and two for refinement. Divide
        // before multiplying so even very large static axes are safe.
        constexpr auto rows = A::static_extent(0);
        constexpr auto aux =
            7 * std::max({sizeof(index_t), sizeof(Work), sizeof(long double)});
        static_assert(Reserved <= factorization_stack_bytes);
        constexpr auto budget =
            (factorization_stack_bytes - Reserved) / (rows ? rows : 1);
        if constexpr (rows != core::dyn &&
                      (budget < aux ||
                       (A::rank_dynamic() == 0 &&
                        rows > (budget - aux) / sizeof(Work)))) {
            return core::extents<index_t, core::dyn, core::dyn>{a.extent(0),
                                                                a.extent(1)};
        } else {
            return a.extents();
        }
    }
}

// As in divide(), integral dtypes request floating division. Even a matrix
// with an exact integer inverse can require fractional elimination steps.
template <typename dtype, typename... Ts>
using factorization_type_t =
    std::conditional_t<core::integral_c<core::calc_type_t<dtype, Ts...>>,
                       double, core::calc_type_t<dtype, Ts...>>;

template <core::floating_c T> [[nodiscard]] constexpr T magnitude(T value) {
    return value < 0 ? -value : value;
}

// Partial pivoting with L below the diagonal and U on and above it.
// Public LU uses unscaled rows. Solvers equilibrate their private copy
// first and move the row scales with the permutation.
// An optional column permutation enables complete pivoting on retry.
// Solvers can request a range check for the products used in elimination.
// Public LU only needs the factors in the requested storage type.
template <bool CheckRange = false, typename Score,
          typename Columns = std::nullptr_t>
constexpr bool factor_lu(auto &lu, auto &rows, const Score &score,
                         Columns *columns = nullptr) {
#if defined(__clang__) && __clang_major__ >= 12
    // A shared reciprocal rounds 3/5 upwards under fast-math, changing
    // cancellation during substitution. Preserve the division here.
#pragma float_control(precise, on)
#endif
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    using value_t = typename std::remove_cvref_t<decltype(lu)>::value_type;
    const index_t m = lu.extent(0), n = lu.extent(1);
    bool tiny = false;
    for (index_t i = 0; i < std::min(m, n); ++i) {
        index_t pivot = i;
        auto best = score(i, i);
        for (index_t j = i + 1; j < m; ++j) {
            const auto candidate = score(j, i);
            if (candidate > best) {
                best = candidate;
                pivot = j;
            }
        }
        if constexpr (!std::is_same_v<Columns, std::nullptr_t>) {
            index_t col = i;
            for (index_t j = i; j < m; ++j) {
                for (index_t k = i + 1; k < n; ++k) {
                    const auto candidate = score(j, k);
                    if (candidate > best) {
                        best = candidate;
                        pivot = j;
                        col = k;
                    }
                }
            }
            if (col != i) {
                for (index_t j = 0; j < m; ++j) {
                    std::swap(lu(j, i), lu(j, col));
                }
                std::swap((*columns)(i), (*columns)(col));
            }
        }
        if (pivot != i) {
            for (index_t j = 0; j < n; ++j) {
                std::swap(lu(i, j), lu(pivot, j));
            }
            std::swap(rows(i), rows(pivot));
        }
        if (lu(i, i) == 0) {
            continue;
        }

        // Each update is an outer product. Its smallest nonzero term
        // uses the smallest nonzero magnitude in each factor. Check the
        // row once per pivot, keeping the innermost loop unchanged.
        value_t threshold{};
        if constexpr (CheckRange) {
            value_t least = 1;
            for (index_t k = i + 1; k < n; ++k) {
                const auto v = magnitude(lu(i, k));
                if (v != 0)
                    least = std::min(least, v);
            }
            threshold = std::numeric_limits<value_t>::min() / least;
        }
        for (index_t j = i + 1; j < m; ++j) {
            const auto entry = lu(j, i);
            const auto multiplier = entry / lu(i, i);
            if constexpr (CheckRange) {
                tiny |= entry != 0 && magnitude(multiplier) < threshold;
            }
            lu(j, i) = multiplier;
            for (index_t k = i + 1; k < n; ++k) {
                lu(j, k) -= multiplier * lu(i, k);
            }
        }
    }
    return tiny;
}

template <bool CheckRange = false>
constexpr bool factor_lu(auto &lu, auto &rows) {
    return factor_lu<CheckRange>(
        lu, rows, [&](auto i, auto j) { return magnitude(lu(i, j)); });
}

} // namespace mdtensor::linalg::detail
