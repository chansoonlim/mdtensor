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
#include <type_traits>

#include "../../core/base/checked_cast.hpp"
#include "factorization.hpp"

namespace mdtensor::linalg::detail {

// The column starts in pivot order. All intermediate values stay in work
// precision until the complete column has passed the range checks.
constexpr void substitute(const auto &lu, auto &rows) {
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
    if (magnitude(b) <= scale) {
        return (b / scale) * down;
    }
    // With reassociation, b * down / scale may still overflow at b / scale.
    if (!std::is_constant_evaluated()) {
        const volatile T scaled = b * down;
        return scaled / scale;
    }
    return (b * down) / scale;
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

template <core::floating_c Calc, core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr bool solve_columns(const A &a, const X &x,
                                            const auto &rhs) {
    using work_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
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
    auto rows =
        core::make_tensor<row>(core::slice_extents_from_left<1>(a.extents()));
    auto lu = core::make_tensor<work_t>(a.extents());

    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    using limits = std::numeric_limits<work_t>;
    work_t norm{};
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
            if constexpr (std::same_as<work_t, Calc>) {
                if (v != 0) {
                    diagonal = diagonal && i == j;
                    smallest = std::min(smallest, magnitude(v));
                }
            }
        }
        if (peak == 0) {
            return false;
        }
        const work_t scale = row_scale(peak);
        // Preserve a coefficient that would become subnormal or vanish
        // during equilibration. Keep that row in original units and account
        // for its weight in the rank test, independently of the RHS.
        const bool keep = scale > 1 && smallest < limits::min() * scale;
        weighted |= keep;
        rows(i) = {i, keep ? 1 : scale, keep ? scale : 1, 0};
        work_t sum{};
        for (index_t j = 0; j < n; ++j) {
            const work_t normalized = lu(i, j) / scale;
            if (!keep) {
                lu(i, j) = normalized;
            }
            sum += magnitude(normalized);
        }
        norm = std::max(norm, sum);
    }
    if (weighted) {
        // Compare pivot candidates in equilibrated units even when one
        // row has to retain its original coefficients.
        factor_lu(lu, rows, [&](auto i, auto j) {
            return magnitude(lu(i, j)) / rows(i).weight;
        });
    } else {
        factor_lu(lu, rows);
    }

    const work_t eps = n * limits::epsilon();
    bool borderline = false;
    for (index_t i = 0; i < n; ++i) {
        const auto d = magnitude(lu(i, i)) / rows(i).weight;
        if (!core::is_finite_value(d) || d <= eps) {
            return false;
        }
        borderline |= d < 1 && d * d <= eps * norm;
    }
    if (borderline && !resolved_rank(lu, rows, eps * norm)) {
        return false;
    }

    // A diagonal solve has no intermediate sums. Avoid shrinking a
    // representable subnormal just because another component is large.
    const work_t room = diagonal ? 1 : 8 * row_scale(work_t(n));
    const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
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
        for (index_t i = 0; i < n; ++i) {
            auto &r = rows(i);
            if (r.scale < 1 &&
                magnitude(r.value) * down > limits::max() * r.scale) {
                return false;
            }
            r.value = scaled_rhs(r.value, r.scale, down);
        }
        substitute(lu, rows);
        for (index_t i = 0; i < n; ++i) {
            auto &v = rows(i).value;
            if (!core::is_finite_value(v) ||
                magnitude(v) > std::numeric_limits<Calc>::max() * down) {
                return false;
            }
            v = static_cast<Calc>(v / down);
        }

        // Check the rounded solution against the original equations for
        // borderline systems. Bound roundoff relative to |b| + |A| |x|.
        if (borderline) {
            const work_t tol = (2 * work_t(n) + 1) *
                               std::numeric_limits<Calc>::epsilon();
            for (index_t i = 0; i < n; ++i) {
                const auto r = rows(i).source;
                const auto scale = rows(i).scale;
                const work_t b = static_cast<Calc>(rhs(r, col));
                work_t residual = scaled_rhs(b, scale, down);
                work_t bound = magnitude(residual);
                for (index_t j = 0; j < n; ++j) {
                    const auto coeff = static_cast<Calc>(a(r, j)) / scale;
                    const auto term = coeff * (rows(j).value * down);
                    residual -= term;
                    bound += magnitude(term);
                }
                if (!core::is_finite_value(residual) ||
                    magnitude(residual) > tol * bound) {
                    return false;
                }
            }
        }
        for (index_t i = 0; i < n; ++i) {
            if constexpr (X::rank() == 1) {
                x(i) = rows(i).value;
            } else {
                x(i, col) = rows(i).value;
            }
        }
    }
    return true;
}

} // namespace mdtensor::linalg::detail
