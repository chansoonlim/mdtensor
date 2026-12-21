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
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include "../../core/base/floating.hpp"
#include "../../core/core.hpp"
#include "../../math/detail/tiny_ratio.hpp"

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

// Validate the source before instantiating the eager view conversion.
template <typename T>
concept factor_view_source_c =
    (core::mdspan_c<T> &&
     std::constructible_from<std::remove_cvref_t<T>, T &>) ||
    requires(T &x) {
        { x.to_mdspan() } -> core::mdspan_c;
    };

template <typename T>
concept factor_input_c = !core::alias_output_c<T> && factor_view_source_c<T>;

// Validate lifetime before forming the view. Keep accepting lvalue
// adapters with a to_mdspan() member as well as tagged destinations.
template <typename Out, typename Calc, typename Shape>
concept factor_output_c =
    core::nullopt_t_c<Out> ||
    (core::detail::borrowed_source<Out &&> &&
     (core::arithmetic_c<Out> || factor_view_source_c<Out>) &&
     core::ufunc_assignable_c<core::output_view_t<Out>, Calc> &&
     !core::is_always_different_extents<
         typename core::output_view_t<Out>::extents_type, Shape>());

template <typename D, typename A, typename Out>
concept square_call_c =
    core::ufunc_dtype_c<D> && square_matrix_c<A> &&
    factor_output_c<Out, factorization_type_t<D, A>,
                    typename std::remove_cvref_t<A>::extents_type> &&
    (core::nullopt_t_c<Out> ||
     square_matrix_c<core::output_view_t<Out>, trailing_axis_t<A, 2>,
                     trailing_axis_t<A, 1>>);

// A and B contribute independent batch axes. Only the trailing vector
// or matrix of B determines the shape of each solution.
template <typename D, typename A, typename B, typename Out>
[[nodiscard]] consteval bool solve_output_matches() {
    using AE = typename std::remove_cvref_t<A>::extents_type;
    using BE = typename std::remove_cvref_t<B>::extents_type;
    constexpr auto rhs = rhs_rank_v<B>;
    using left = core::slice_extents_from_left_t<AE::rank() - 2, AE>;
    using right = core::slice_extents_from_left_t<BE::rank() - rhs, BE>;
    if constexpr (core::always_cannot_broadcast_extents<left, right>()) {
        return false;
    } else if constexpr (core::nullopt_t_c<Out>) {
        return true;
    } else {
        using block = core::slice_extents_from_right_t<rhs, BE>;
        using shape = decltype(core::compose_extents(
            core::broadcast_extents(left{}, right{}), block{}));
        if constexpr (!factor_output_c<Out, factorization_type_t<D, A, B>,
                                       shape>) {
            return false;
        } else {
            // B can have a dynamic row count even when A fixes the order.
            using X = core::output_view_t<Out>;
            return square_matrix_c<A, trailing_axis_t<B, rhs>,
                                   trailing_axis_t<X, rhs>>;
        }
    }
}

template <typename D, typename A, typename B, typename Out>
concept solve_call_c = core::ufunc_dtype_c<D> && solve_inputs_c<A, B> &&
                       solve_output_matches<D, A, B, Out>();

template <core::floating_c T> [[nodiscard]] constexpr T magnitude(T value) {
    return value < 0 ? -value : value;
}

// A shared reciprocal can change the multiplier under fast-math.
template <core::floating_c T> constexpr T lu_ratio(T entry, T pivot) {
#if defined(__clang__) && __clang_major__ >= 12
    // Keep this local to division: applying precise to a whole
    // factorization can re-enable contraction with -ffp-contract=off.
#pragma float_control(precise, on)
#endif
    return entry / pivot;
}

// Partial pivoting guarantees |entry| <= |pivot|. Use the same quotient
// residual as divide() at the half-unit boundary. Rounding a scaled
// quotient and then scaling back can round a subnormal twice.
template <core::detail::binary_float T>
inline T lu_multiplier(T entry, T pivot) {
    using core::detail::scale_up_64;
    if (core::detail::tiny_ratio_possible(entry, pivot))
        return core::detail::tiny_ratio(entry, pivot);
    if (core::detail::subnormal(pivot) || core::detail::subnormal(entry))
        return lu_ratio(scale_up_64(entry), scale_up_64(pivot));
    // A shared reciprocal of a large pivot could itself flush to zero.
    if (std::abs(pivot) >= T{1} / std::numeric_limits<T>::min()) {
        entry = std::copysign(entry * T{0.125}, entry);
        pivot *= T{0.125};
    }
    return lu_ratio(entry, pivot);
}

// Near cancellation a fused update can expose the low half of the
// product. Shift both terms together so that even this difference remains
// normal. Keep separate rounding for an already subnormal product.
template <core::detail::binary_float T>
inline T lu_update(T value, T q, T row) {
    using core::detail::fp_magnitude;
    using core::detail::scale_up_64;
    using limits = std::numeric_limits<T>;
    // A large pivot or an unrelated tiny column can select protection
    // for the whole matrix. Preserve the ordinary contraction policy
    // when even cancellation by two significands cannot underflow.
    constexpr int shift = limits::digits - 1;
    constexpr int bias = limits::max_exponent - 1;
    constexpr auto upper = core::detail::fp_uint<T>{2 * limits::digits + 2}
                           << shift;
    const auto eq = fp_magnitude(q) >> shift;
    const auto er = fp_magnitude(row) >> shift;
    const auto ordinary = [value](T left, T right) {
        // At these exponents min() is smaller than the last bit of the
        // exact product. A subnormal addend can only break a halfway tie
        // in a fused update. Give DAZ a normal addend of the same sign.
        const T a = core::detail::subnormal(value)
                        ? std::copysign(limits::min(), value)
                        : value;
        return a - left * right;
    };
    if (eq && er &&
        (eq + er > bias + 2 * limits::digits || fp_magnitude(value) >= upper))
        return ordinary(q, row);

    const T term = core::detail::fp_product(q, row);
    if (fp_magnitude(term) < fp_magnitude(limits::min()))
        return core::detail::fp_sum(value, -term);
    if (fp_magnitude(term) < upper && fp_magnitude(value) < upper) {
        const T a = scale_up_64(value);
        // Select the scaled operands before the multiply. Selecting
        // between two products can prevent contraction with the subtraction.
        const bool lift_row = core::detail::subnormal(row);
        const T left = lift_row ? q : scale_up_64(q);
        const T right = lift_row ? scale_up_64(row) : row;
        return core::detail::scale_down_64(a - left * right);
    }
    // A normal product can matter even when only the addend exceeds
    // the scaling threshold. Compensate a subnormal multiplier's shift
    // in the large factor and keep a single update in either case.
    if (core::detail::subnormal(q))
        return ordinary(scale_up_64(q), row * T{0x1p-64});
    return ordinary(q, row);
}

// Partial pivoting with L below the diagonal and U on and above it.
// Public LU uses unscaled rows. Solvers equilibrate their private copy
// first and move the row scales with the permutation.
// An optional column permutation enables complete pivoting on retry.
// Solvers can request a range check for the products used in elimination.
// Public LU only needs the factors in the requested storage type.
template <bool CheckRange = false, bool Screen = false, typename Score,
          typename Columns = std::nullptr_t>
constexpr bool factor_lu(auto &lu, auto &rows, const Score &score,
                         Columns *columns = nullptr, bool protect = false) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    using value_t = typename std::remove_cvref_t<decltype(lu)>::value_type;
    const index_t m = lu.extent(0), n = lu.extent(1);
    bool tiny = false;
    for (index_t i = 0; i < std::min(m, n); ++i) {
        index_t pivot = i;
        auto best = score(i, i);
        [[maybe_unused]] auto column_min = best;
        for (index_t j = i + 1; j < m; ++j) {
            const auto candidate = score(j, i);
            if constexpr (Screen) {
                if (candidate && (!column_min || candidate < column_min))
                    column_min = candidate;
            }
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
        if constexpr (Screen) {
            if (!best)
                continue;
            // Schur updates can introduce scales absent from the input.
            // Bound all multipliers and products by the least nonzero
            // column and row entries. Keep two significands of headroom
            // for cancellation in a fused update. Once tiny entries can
            // exist, even a zero update must preserve them.
            if (!protect) {
                using limits = std::numeric_limits<value_t>;
                auto row = core::detail::fp_magnitude(value_t{1});
                for (index_t k = i + 1; k < n; ++k) {
                    const auto bits = score(i, k);
                    if (bits && bits < row)
                        row = bits;
                }
                const auto exponent = [](auto bits) {
                    return static_cast<int>(bits >> (limits::digits - 1));
                };
                // floor(log2(entry/pivot)) >= e(entry) - e(pivot) - 1.
                // The column and pivot biases cancel. A biased exponent
                // of one is the smallest normal exponent.
                const auto low = exponent(column_min) - exponent(best) - 1;
                protect = low + exponent(row) <= 2 * limits::digits ||
                          best >= core::detail::fp_magnitude(value_t{1} /
                                                             limits::min());
            }
            if (protect) {
                for (index_t j = i + 1; j < m; ++j) {
                    const auto q = lu_multiplier(lu(j, i), lu(i, i));
                    lu(j, i) = q;
                    for (index_t k = i + 1; k < n; ++k) {
                        lu(j, k) = lu_update(lu(j, k), q, lu(i, k));
                    }
                }
                continue;
            }
        } else if (lu(i, i) == 0) {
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
            const auto multiplier = lu_ratio(entry, lu(i, i));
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
    using Matrix = std::remove_cvref_t<decltype(lu)>;
    using T = typename Matrix::value_type;
    using I = typename Matrix::index_type;
    if constexpr (!CheckRange && core::detail::binary_float<T>) {
        // Public LU only. Solvers have their own rank and range checks.
        // Keep the ordinary elimination loop vectorizable.
        if (core::detail::protect_subnormals()) {
            using limits = std::numeric_limits<T>;
            const auto score = [&](auto i, auto j) {
                return core::detail::fp_magnitude(lu(i, j));
            };
            bool risk = false, finite = true;
            for (I i = 0; i < lu.extent(0); ++i) {
                for (I j = 0; j < lu.extent(1); ++j) {
                    const auto bits = score(i, j);
                    risk |= bits != 0 &&
                            bits < core::detail::fp_magnitude(limits::min());
                    finite &= bits <= core::detail::fp_magnitude(limits::max());
                }
            }
            if (finite) {
                std::nullptr_t *columns = nullptr;
                return factor_lu<false, true>(lu, rows, score, columns, risk);
            }
        }
    }
    return factor_lu<CheckRange>(
        lu, rows, [&](auto i, auto j) { return magnitude(lu(i, j)); });
}

} // namespace mdtensor::linalg::detail
