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
        work_t value;
    };
    auto rows =
        core::make_tensor<row>(core::slice_extents_from_left<1>(a.extents()));
    auto lu = core::make_tensor<work_t>(a.extents());

    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    work_t norm{};
    for (index_t i = 0; i < n; ++i) {
        work_t scale{};
        for (index_t j = 0; j < n; ++j) {
            const work_t v = static_cast<Calc>(a(i, j));
            if (!core::is_finite_value(v)) {
                return false;
            }
            lu(i, j) = v;
            scale = std::max(scale, magnitude(v));
        }
        if (scale == 0) {
            return false;
        }
        rows(i) = {i, scale, 0};
        work_t sum{};
        for (index_t j = 0; j < n; ++j) {
            lu(i, j) /= scale;
            sum += magnitude(lu(i, j));
        }
        norm = std::max(norm, sum);
    }
    factor_lu(lu, rows);

    // Test rank independently of the RHS, including b == 0. For a small
    // pivot, probe the corresponding column of the equilibrated inverse.
    // Its maximum magnitude bounds the inverse infinity norm from below.
    const work_t eps = n * std::numeric_limits<work_t>::epsilon();
    index_t weakest = 0;
    for (index_t i = 0; i < n; ++i) {
        const auto d = magnitude(lu(i, i));
        if (!core::is_finite_value(d) || d <= eps) {
            return false;
        }
        if (d < magnitude(lu(weakest, weakest))) {
            weakest = i;
        }
    }
    const work_t pivot = lu(weakest, weakest);
    const bool borderline = pivot * pivot <= eps * norm;
    if (borderline) {
        for (index_t i = 0; i < n; ++i) {
            rows(i).value = i == weakest ? 1 : 0;
        }
        substitute(lu, rows);
        for (index_t i = 0; i < n; ++i) {
            const auto v = rows(i).value;
            if (!core::is_finite_value(v) || eps * norm * magnitude(v) >= 1) {
                return false;
            }
        }
    }

    const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
    for (col_t col = 0; col < count; ++col) {
        for (index_t i = 0; i < n; ++i) {
            const work_t b = static_cast<Calc>(rhs(rows(i).source, col));
            if (!core::is_finite_value(b)) {
                return false;
            }
            rows(i).value = b / rows(i).scale;
        }
        substitute(lu, rows);
        for (index_t i = 0; i < n; ++i) {
            auto &v = rows(i).value;
            if (!core::is_finite_value(v) ||
                magnitude(v) > std::numeric_limits<Calc>::max()) {
                return false;
            }
            v = static_cast<Calc>(v);
        }

        // Check the rounded solution against the original equations for
        // borderline systems. Bound roundoff relative to |b| + |A| |x|.
        if (borderline) {
            const work_t tol = (2 * work_t(n) + 1) *
                               std::numeric_limits<Calc>::epsilon();
            for (index_t i = 0; i < n; ++i) {
                const auto r = rows(i).source;
                const auto scale = rows(i).scale;
                work_t residual = static_cast<Calc>(rhs(r, col)) / scale;
                work_t bound = magnitude(residual);
                for (index_t j = 0; j < n; ++j) {
                    const auto term =
                        (static_cast<Calc>(a(r, j)) / scale) * rows(j).value;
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
