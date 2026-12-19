/**
 * @file
 * @brief Shared square-system solver for solve and inv.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

#include "../../core/base/checked_cast.hpp"
#include "factorization.hpp"

namespace mdtensor::linalg::detail {

// The column starts in pivot order. All intermediate values stay in work
// precision until the complete column has passed the range checks.
// Keep triangular updates in the same rounding order as constant evaluation.
#if defined(REAL_GCC)
__attribute__((optimize("fp-contract=off")))
#endif
constexpr void substitute(const auto &lu, auto &rows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    for (index_t i = 0; i < n; ++i) {
        for (index_t j = 0; j < i; ++j) {
            rows(i).value -= lu(i, j) * rows(j).value;
        }
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        for (index_t j = k; j < n; ++j) {
            rows(i).value -= lu(i, j) * rows(j).value;
        }
        rows(i).value /= lu(i, i);
    }
}

// A binary row scale does not introduce a separate rounding error in
// each coefficient. Both float and double systems use a double workspace.
template <core::floating_c T>
[[nodiscard]] constexpr T row_scale(T peak) {
    if constexpr (std::same_as<T, double> && std::numeric_limits<T>::is_iec559 &&
                  sizeof(T) == sizeof(std::uint64_t)) {
        if (peak >= std::numeric_limits<T>::min()) {
            constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
            return std::bit_cast<T>(std::bit_cast<std::uint64_t>(peak) & exponent);
        }
    }
    return peak;
}

// Scale the whole column before dividing a large entry by a small row
// scale. Do the division first for small entries to preserve tiny ratios.
template <core::floating_c T>
[[nodiscard]] constexpr T scaled_rhs(T b, T scale, T down) {
    if (down == 1) {
        return b / scale;
    }
    if (scale >= 1 || magnitude(b) <= std::numeric_limits<T>::max() * scale) {
        return (b / scale) * down;
    }
    // With reassociation, b * down / scale may still overflow at b / scale.
    if (!std::is_constant_evaluated()) {
        const volatile T scaled = b * down;
        return scaled / scale;
    }
    return (b * down) / scale;
}

// The inverse-norm probe cannot detect element growth during elimination.
// Work in the same units as the pivot search. Retry once growth could
// consume half the available precision (without squaring a large value).
constexpr bool excessive_growth(const auto &lu, const auto &rows, auto peak,
                                auto threshold) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const auto n = lu.extent(0);
    for (index_t i = 0; i < n; ++i) {
        auto largest = magnitude(lu(i, i));
        for (index_t j = i + 1; j < n; ++j) {
            largest = std::max(largest, magnitude(lu(i, j)));
        }
        const auto growth = (largest / rows(i).weight) / peak;
        if (!core::is_finite_value(growth) ||
            (growth > 1 && threshold * growth >= 1 / growth)) {
            return true;
        }
    }
    return false;
}

// Probe the inverse of the equilibrated system without forming it. Solve
// U^T z = s, L^T y = z, choosing each sign of s to reinforce the partial
// sum. A chain of moderate pivots can amplify errors even if no individual
// pivot is small. The probe only requests verification, never rejects A.
constexpr bool needs_rank_check(const auto &lu, auto &rows, auto threshold) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    for (index_t i = 0; i < n; ++i) {
        auto &v = rows(i).value;
        v = 0;
        for (index_t j = 0; j < i; ++j) {
            v -= lu(j, i) * rows(j).value;
        }
        v = (v + (v < 0 ? -1 : 1)) / lu(i, i);
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        auto &v = rows(i).value;
        for (index_t j = k; j < n; ++j) {
            v -= lu(j, i) * rows(j).value;
        }
        const auto growth = magnitude(v) * rows(i).weight;
        if (!core::is_finite_value(growth) ||
            (growth > 1 && threshold * growth >= 1 / growth)) {
            return true;
        }
    }
    return false;
}

// Stream the columns in pivot order. No inverse or extra scratch matrix is
// needed. One column alone cannot rule out a singular block elsewhere.
constexpr bool resolved_rank(const auto &lu, auto &rows, auto threshold) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    for (index_t col = 0; col < n; ++col) {
        for (index_t i = 0; i < n; ++i) {
            rows(i).value = i == col ? rows(i).weight : 0;
        }
        substitute(lu, rows);
        for (index_t i = 0; i < n; ++i) {
            const auto v = rows(i).value;
            if (!core::is_finite_value(v) || threshold * magnitude(v) >= 1) {
                return false;
            }
        }
    }
    return true;
}

template <typename Calc>
inline constexpr bool wider_solve_v =
    std::same_as<Calc, double> &&
    std::numeric_limits<long double>::max_exponent >
        2 * std::numeric_limits<double>::max_exponent;

// nullopt asks the caller to retry with a wider exponent range after
// releasing the first workspace. Numerical failure is always false.
template <core::floating_c Calc, core::floating_c work_t,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr std::optional<bool>
try_solve_columns(const A &a, const X &x, const auto &rhs) {
    constexpr bool can_widen = wider_solve_v<Calc> && std::same_as<Calc, work_t>;
    using index_t = typename A::index_type;
    using col_t = typename X::index_type;
    const index_t n = a.extent(0);
    if (n == 0) {
        return true;
    }

    struct row {
        index_t source;
        work_t scale;
        work_t weight;
        work_t value;
    };
    const auto axis = core::slice_extents_from_left<1>(a.extents());
    auto rows = core::make_tensor<row>(axis);
    auto lu = core::make_tensor<work_t>(a.extents());

    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    using limits = std::numeric_limits<work_t>;
    work_t norm{}, max_entry{};
    bool weighted = false;
    bool diagonal = true;
    for (index_t i = 0; i < n; ++i) {
        work_t peak{}, smallest = limits::max();
        for (index_t j = 0; j < n; ++j) {
            const work_t v = static_cast<Calc>(a(i, j));
            if (!core::is_finite_value(v)) {
                return false;
            }
            lu(i, j) = v;
            peak = std::max(peak, magnitude(v));
            if (v != 0) {
                diagonal = diagonal && i == j;
                if constexpr (std::same_as<work_t, Calc>) {
                    smallest = std::min(smallest, magnitude(v));
                }
            }
        }
        if (peak == 0) {
            return false;
        }
        // Retain binary scales when retrying double inputs in long double.
        using scale_t = std::conditional_t<std::same_as<Calc, double>,
                                           double, work_t>;
        const work_t scale = row_scale(static_cast<scale_t>(peak));
        // Fast-math may turn repeated divisions into multiplication by
        // a reciprocal. Keep that reciprocal normal even near max().
        work_t divisor = std::min(scale, work_t{1} / limits::min());
        if (divisor > 1 && smallest < limits::min() * divisor) {
            // Use as much of the binary scale as possible while keeping
            // the smallest normal coefficient normal. Leaving the whole
            // row unscaled can overflow even a well-conditioned LU update.
            divisor = smallest < limits::min()
                          ? 1
                          : row_scale(smallest) / limits::min();
            if constexpr (can_widen) {
                if (scale / divisor > 2) {
                    return std::nullopt;
                }
            }
        }
        max_entry = std::max(max_entry, peak / scale);
        weighted |= divisor != scale;
        const auto weight = divisor == scale ? work_t{1} : scale / divisor;
        rows(i) = {i, divisor, weight, 0};
        work_t sum{};
        for (index_t j = 0; j < n; ++j) {
            lu(i, j) /= divisor;
            const auto v = magnitude(lu(i, j));
            sum += weight == 1 ? v : v / weight;
        }
        norm = std::max(norm, sum);
    }
    // Compare candidates in equilibrated units even when one row
    // needs a smaller divisor.
    const auto score = [&](index_t i, index_t j) {
        return magnitude(lu(i, j)) / rows(i).weight;
    };
    if (weighted) {
        factor_lu(lu, rows, score);
    } else {
        factor_lu(lu, rows);
    }

    // Extra exponent range must not relax the original rank policy.
    using rank_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const work_t eps = n * std::numeric_limits<rank_t>::epsilon();
    std::optional<decltype(core::make_tensor<index_t>(axis))> columns;
    if (!diagonal && excessive_growth(lu, rows, max_entry, eps * norm)) {
        // Reuse the LU buffer and the current row permutation. Only this
        // path needs a column permutation. Public lu() stays row-pivoted.
        columns.emplace(axis);
        for (index_t i = 0; i < n; ++i) {
            (*columns)(i) = i;
            for (index_t j = 0; j < n; ++j) {
                lu(i, j) = static_cast<Calc>(a(rows(i).source, j)) / rows(i).scale;
            }
        }
        factor_lu(lu, rows, score, &*columns);
    }
    const auto variable = [&](index_t j) { return columns ? (*columns)(j) : j; };
    bool borderline = false;
    for (index_t i = 0; i < n; ++i) {
        const auto d = magnitude(lu(i, i)) / rows(i).weight;
        if (!core::is_finite_value(d) || d <= eps) {
            return false;
        }
        borderline |= d < 1 && d * d <= eps * norm;
    }
    borderline = borderline ||
                 (!diagonal && needs_rank_check(lu, rows, eps * norm));
    if (borderline && !resolved_rank(lu, rows, eps * norm)) {
        return false;
    }

    // A diagonal solve has no intermediate sums. Avoid shrinking a
    // representable subnormal just because another component is large.
    const work_t room = diagonal ? 1 : 8 * row_scale(work_t(n));
    const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
    struct wide_entry {
        long double value;
    };
    std::optional<decltype(core::make_tensor<wide_entry>(axis))> wide;
    for (col_t col = 0; col < count; ++col) {
        // A normalized RHS can exceed max() even when every component of
        // the solution fits. Leave room for sums of n normalized terms.
        work_t down = 1;
        for (index_t i = 0; i < n; ++i) {
            const work_t b = static_cast<Calc>(rhs(rows(i).source, col));
            if (!core::is_finite_value(b)) {
                return false;
            }
            rows(i).value = b;
            if constexpr (std::same_as<work_t, Calc>) {
                const auto scale = rows(i).scale;
                if (scale < room &&
                    magnitude(b) > (limits::max() / room) * scale) {
                    // A diagonal entry can still be up to twice its scale.
                    down = diagonal ? work_t{0.5} : 1 / room;
                }
            }
        }
        const auto solve_one = [&]<typename T>(auto &values, T shrink) {
            for (index_t i = 0; i < n; ++i) {
                const T b = rows(i).value, scale = rows(i).scale;
                if (scale < 1 &&
                    magnitude(b) * shrink > std::numeric_limits<T>::max() * scale) {
                    return false;
                }
                values(i).value = scaled_rhs(b, scale, shrink);
            }
            substitute(lu, values);
            for (index_t i = 0; i < n; ++i) {
                const auto v = values(i).value;
                if (!core::is_finite_value(v) ||
                    magnitude(v) > std::numeric_limits<Calc>::max() * shrink) {
                    return false;
                }
                rows(i).value = static_cast<Calc>(v / shrink);
            }
            if (!borderline && !columns) {
                return true;
            }

            // Verify the rounded solution against the original equations.
            // Restore variable order after any column pivoting.
            const T tol = (2 * T(n) + 1) * std::numeric_limits<Calc>::epsilon();
            for (index_t i = 0; i < n; ++i) {
                const auto r = rows(i).source;
                const T scale = rows(i).scale;
                const T b = static_cast<Calc>(rhs(r, col));
                T residual = scaled_rhs(b, scale, shrink);
                T bound = magnitude(residual);
                for (index_t j = 0; j < n; ++j) {
                    const T coeff = static_cast<Calc>(a(r, variable(j))) / scale;
                    const T term = coeff * (rows(j).value * shrink);
                    residual -= term;
                    bound += magnitude(term);
                }
                if (!core::is_finite_value(residual) ||
                    magnitude(residual) > tol * bound) {
                    return false;
                }
            }
            return true;
        };
        // An extreme RHS must not change the arithmetic of other columns.
        // Reuse both the LU and a lazily allocated wide column.
        if (can_widen && down != 1) {
            if (!wide) {
                wide.emplace(axis);
            }
            if (!solve_one(*wide, 1.L)) {
                return false;
            }
        } else if (!solve_one(rows, down)) {
            return false;
        }
        for (index_t i = 0; i < n; ++i) {
            if constexpr (X::rank() == 1) {
                x(variable(i)) = rows(i).value;
            } else {
                x(variable(i), col) = rows(i).value;
            }
        }
    }
    return true;
}

template <core::floating_c Calc, core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr bool solve_columns(const A &a, const X &x,
                                            const auto &rhs) {
    using work_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const auto result = try_solve_columns<Calc, work_t>(a, x, rhs);
    if constexpr (wider_solve_v<Calc>) {
        if (!result.has_value()) {
            return *try_solve_columns<Calc, long double>(a, x, rhs);
        }
    }
    return *result;
}

} // namespace mdtensor::linalg::detail
