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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>

#include "../../core/base/checked_cast.hpp"
#include "contract.hpp"
#include "factorization.hpp"

namespace mdtensor::linalg::detail {

// A wide RHS needs exponent range, but its LU coefficients were rounded
// to double. Keep ordinary entries at that precision during substitution.
// Rank probes and residual corrections retain their full work precision.
template <bool WideRhs, typename T>
[[nodiscard]] constexpr T rhs_precision(T value) {
    if constexpr (WideRhs) {
        using limits = std::numeric_limits<double>;
        if (magnitude(value) >= limits::min() &&
            magnitude(value) <= limits::max()) {
            if (!std::is_constant_evaluated()) {
                // Fast-math can elide a round trip through double.
                const volatile double rounded = static_cast<double>(value);
                return rounded;
            }
            return static_cast<double>(value);
        }
    }
    return value;
}

// Clang's -ffp-contract=fast can override a lexical contract(off).
// Round the product of an already rounded LU multiplier before subtracting.
template <typename T>
[[nodiscard]] constexpr T substitution_product(T product) {
#if defined(__clang__) &&                                                      \
    (defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__FAST_MATH__))
    if (!std::is_constant_evaluated()) {
        const volatile T rounded = product;
        return rounded;
    }
#endif
    return product;
}

// The column starts in pivot order. All intermediate values stay in work
// precision until the complete column has passed the range checks.
// Keep triangular updates in the same rounding order as constant evaluation.
template <bool WideRhs = false, bool Check = false>
#if defined(REAL_GCC)
__attribute__((optimize("fp-contract=off")))
#endif
constexpr bool
substitute(const auto &lu, auto &rows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    // Only actual RHS solves request a cancellation check. Rank probes
    // and subsequent corrections do not recursively request refinement.
    bool lost = false;
    const auto update = [&](index_t i, index_t first, index_t last) {
        auto value = rows(i).value;
        auto peak = magnitude(value);
        for (index_t j = first; j < last; ++j) {
            const auto product = substitution_product(lu(i, j) * rows(j).value);
            const auto term = rhs_precision<WideRhs>(product);
            value = rhs_precision<WideRhs>(value - term);
            if constexpr (Check) {
                // A later term can hide complete cancellation of a rounded
                // product against the partial sum.
                lost |= value == 0 && term != 0;
                peak = std::max(peak, magnitude(value));
            }
        }
        if constexpr (Check) {
            using limits = std::numeric_limits<double>;
            if (peak == 0) {
                // A structural zero needs no refinement. Nonzero factors
                // whose products all vanished may still add to a subnormal.
                for (index_t j = first; j < last && !lost; ++j) {
                    lost = lu(i, j) != 0 && rows(j).value != 0;
                }
            } else {
                // A small nonzero tail can hide the rounding error of an
                // earlier product. Trigger at half the significand as well
                // as at the forward error bound for very long rows.
                const auto cutoff =
                    std::max(0x1p-26, 2 * limits::epsilon() * n);
                lost |= magnitude(value) <= cutoff * peak ||
                        magnitude(value) < limits::min();
            }
        }
        rows(i).value = value;
    };
    for (index_t i = 0; i < n; ++i) {
        update(i, 0, i);
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        update(i, k, n);
        rows(i).value = rhs_precision<WideRhs>(rows(i).value / lu(i, i));
    }
    return lost;
}

// A binary row scale does not introduce a separate rounding error in
// each coefficient. Both float and double systems use a double workspace.
template <core::floating_c T> [[nodiscard]] constexpr T row_scale(T peak) {
    if constexpr (std::same_as<T, double> &&
                  std::numeric_limits<T>::is_iec559 &&
                  sizeof(T) == sizeof(std::uint64_t)) {
        if (peak >= std::numeric_limits<T>::min()) {
            constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
            return std::bit_cast<T>(std::bit_cast<std::uint64_t>(peak) &
                                    exponent);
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
// consume a third of the available precision. Compare threshold*g^3
// against one using reciprocals, since g itself may be near max().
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
            (growth > 1 && threshold * growth >= (1 / growth) / growth)) {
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
constexpr bool resolved_rank(const auto &lu, auto &rows, auto threshold,
                             const auto &coefficient) {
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

        // A consistent RHS (especially zero) cannot certify full rank.
        // Check ||I - A X||_1 < 1 on the original equilibrated system,
        // one inverse column at a time, independently of the LU updates.
        long double error{};
        for (index_t i = 0; i < n; ++i) {
            long double r = i == col ? 1 : 0;
            for (index_t j = 0; j < n; ++j) {
                r -= (coefficient(i, j) / rows(i).weight) * rows(j).value;
            }
            error += magnitude(r);
        }
        if (!(error < 1)) {
            return false;
        }
    }
    return true;
}

template <typename Calc>
inline constexpr bool wider_solve_v =
    std::same_as<Calc, double> &&
    std::numeric_limits<long double>::max_exponent >
        2 * std::numeric_limits<double>::max_exponent;

// For a suspect small float solve, Cramer's rule recovers each component
// independently. Pairs of binary32 factors fit exactly in binary64, so
// retry_product can sum the determinant terms with a single rounding.
struct small_float_system {
    static constexpr int capacity = 4;
    double a[capacity][capacity + 1]{};

    // Expand along column j. Use b for a numerator or b - limit*A[:,j]
    // for a range or midpoint comparison. In order four, the comparison
    // needs five factors. Split a 48-bit pair into two 24-bit parts before
    // multiplying by the (at most 25-bit) limit. Even the smallest nonzero
    // difference, a multiple of 2^-746, is normal in double.
    constexpr double determinant4(int j, int column, double limit) const {
        // Cyclically place row i and column j first. Permute the remaining
        // columns in alternating even/odd order for the six minor terms.
        constexpr int p[6][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1},
                                 {2, 1, 3}, {3, 1, 2}, {3, 2, 1}};
        return retry_product<double>(
            limit == 0 ? 24 : 72,
            [&](int t) {
                const int i = t % 4, k = (t / 4) % 6;
                const double x = a[i][t < 24 ? column : j] *
                                 a[(i + 1) % 4][(j + p[k][0]) % 4];
                return (i + j + k) % 2 ? -x : x;
            },
            [&](int t) {
                const int i = t % 4, k = (t / 4) % 6;
                const double x = a[(i + 2) % 4][(j + p[k][1]) % 4] *
                                 a[(i + 3) % 4][(j + p[k][2]) % 4];
                if (t < 24)
                    return x;
                constexpr auto mask = ~((std::uint64_t{1} << 29) - 1);
                const double hi = std::bit_cast<double>(
                    std::bit_cast<std::uint64_t>(x) & mask);
                return -limit * (t < 48 ? hi : x - hi);
            },
            0.);
    }

    // Pad smaller systems to order three with independent unit equations.
    constexpr double determinant(int n, int j, int column,
                                 double limit = 0) const {
        if (n == 4)
            return determinant4(j, column, limit);
        const int u = (j + 1) % 3, v = (j + 2) % 3;
        return retry_product<double>(
            limit == 0 ? 6 : 12,
            [&](int t) {
                const int i = t % 3;
                return t < 6 ? a[i][column] : -limit * a[i][j];
            },
            [&](int t) {
                const int r = (t + 1) % 3, s = (t + 2) % 3;
                return t % 6 < 3 ? a[r][u] * a[s][v] : -a[s][u] * a[r][v];
            },
            0.);
    }

    static constexpr bool round_ratio(double num, double d, double &value,
                                      const auto &difference) {
        constexpr double top = std::numeric_limits<float>::max();
        // An order-four ratio can exceed even the binary64 range.
        if (magnitude(num) > 0x1p128 * magnitude(d))
            return false;
        const auto q = num / d;
        // Comparing the rounded quotient alone misses a true excess
        // smaller than a binary64 ulp. Test the signed difference.
        const auto mag = magnitude(q);
        if (mag >= top * (1 - 0x1p-50)) {
            const auto diff = difference(q < 0 ? -top : top);
            if (diff != 0 && (diff < 0) == (num < 0))
                return false;
            value = q < 0 ? -top : top;
            return true;
        }
        // Two rounded determinants and the division can obscure a
        // binary32 midpoint as well. At most 25 significant bits
        // are needed for a midpoint, so the same comparison works.
        float rounded = static_cast<float>(mag);
        if (mag != rounded && !same_float_rounding(mag, mag * 0x1p-50)) {
            const auto bits = std::bit_cast<std::uint32_t>(rounded);
            const bool up = mag > rounded;
            const auto next = std::bit_cast<float>(up ? bits + 1 : bits - 1);
            const double mid = (double(rounded) + next) / 2;
            const auto diff = difference(q < 0 ? -mid : mid);
            const bool above = (diff < 0) == (num < 0);
            if (diff == 0 ? (bits & 1) != 0 : above == up)
                rounded = next;
        }
        value = q < 0 ? -rounded : rounded;
        return true;
    }

    constexpr bool solve(int n, double (&x)[capacity]) const {
        const auto d = determinant(n, 0, 0);
        if (d == 0)
            return false;
        for (int j = 0; j < n; ++j) {
            const auto diff = [&](double limit) {
                return determinant(n, j, capacity, limit);
            };
            if (!round_ratio(determinant(n, j, capacity), d, x[j], diff))
                return false;
        }
        return true;
    }
};

// Fast-math can elide round trips through float into wider scratch slots.
// Both certificate weights and refinement must use the rounded value.
constexpr float rounded_float(float value) {
    if (std::is_constant_evaluated())
        return value;
    const volatile float rounded = value;
    return rounded;
}

// A power-of-two equilibrated binary32 entry is still an integer times
// this unit, even if the entry itself is outside the binary32 range.
constexpr double float_row_unit(double x) {
    return row_scale(magnitude(x)) * 0x1p-23;
}

constexpr std::int32_t odd_significand(double x) {
    if (x == 0)
        return 0;
    const auto m = static_cast<std::uint32_t>(magnitude(x) / float_row_unit(x));
    return static_cast<std::int32_t>(m >> std::countr_zero(m));
}

// Divide only by an exact factor of this significand. Integer division
// keeps reciprocal multiplication under fast-math from changing a row.
constexpr double primitive_entry(double x, std::int32_t divisor) {
    if (divisor <= 1 || x == 0)
        return x;
    const double unit = float_row_unit(x);
    const auto m = static_cast<std::int32_t>(x / unit);
    return (m / divisor) * unit;
}

// For a coupled endpoint k, seek a linear combination of the equations
// that eliminates every variable except k. Solve U^T y = Ukk e_k and
// L^T w = y in the existing workspace. The scale is immaterial.
// Only the original equations, never a rounded LU factor, can certify
// that the resulting combination really isolates the component.
// Return nullopt if the proposed weights fail the check.
template <typename Index>
constexpr std::optional<bool>
coupled_float_endpoint(const auto &lu, auto &tmp, Index k,
                       const auto &coefficient, const auto &rhs) {
    const Index n = lu.extent(0);
    for (Index i = 0; i < n; ++i) {
        auto &v = tmp(i).value;
        v = i == k ? 1 : 0;
        if (i <= k)
            continue;
        for (Index j = k; j < i; ++j)
            v -= lu(j, i) * tmp(j).value;
        v /= lu(i, i);
    }
    long double peak{};
    for (Index r = n; r > 0; --r) {
        const Index i = r - 1;
        auto &v = tmp(i).value;
        for (Index j = r; j < n; ++j)
            v -= lu(j, i) * tmp(j).value;
        if (!core::is_finite_value(v))
            return std::nullopt;
        peak = std::max(peak, magnitude(v));
    }
    if (peak == 0 || peak > std::numeric_limits<double>::max())
        return std::nullopt;
    // A coefficient row may have a factor g that does not divide b.
    // Clear the remaining denominators b/g only for participating rows.
    // Unrelated blocks must not consume the two-chunk precision budget.
    constexpr std::uint64_t base = std::uint64_t{1} << 27;
    const auto factor = [&](Index i) {
        return static_cast<std::int32_t>(magnitude(tmp(i).bound));
    };
    std::uint64_t common = 1;
    bool shared_only = false;
    for (Index i = 0; i < n; ++i) {
        const auto g = factor(i);
        if (g <= 1 || tmp(i).value == 0)
            continue;
        const auto q = g / std::gcd(g, odd_significand(rhs(i)));
        const auto extra = q / std::gcd(common, q);
        if (extra > (base * base - 1) / common) {
            // Retain only factors shared by the entire augmented row.
            shared_only = true;
            common = 1;
            break;
        }
        common *= extra;
    }
    const auto divisor = [&](Index i) -> std::int32_t {
        const auto g = factor(i);
        if (g <= 1 || tmp(i).value == 0)
            return 1;
        return shared_only ? std::gcd(g, odd_significand(rhs(i))) : g;
    };

    // Approximate the corresponding adjugate row. Cancel the common
    // denominator with the other active pivots, ignoring powers of two
    // and disconnected blocks. A rounded proposal only counts if the
    // exact column checks below succeed. With binary32 weights and
    // binary row scales even the lowest product bit is normal in double.
    long double scale = 1;
    for (Index i = 0; i < n; ++i) {
        if (tmp(i).value == 0)
            continue;
        if (i != k) {
            const double p = magnitude(lu(i, i));
            scale *= p / row_scale(p);
            if (scale >= 2)
                scale *= .5;
        }
        // For A' = D^-1 A the adjugate row is proportional to w D.
        // Remove the common product of row factors before narrowing.
        const double g = divisor(i);
        if (g > 1) {
            scale /= g / row_scale(g);
            if (scale < 1)
                scale *= 2;
        }
    }
    scale /= row_scale(static_cast<double>(peak));
    for (Index i = 0; i < n; ++i) {
        const auto w = (tmp(i).value * scale) * divisor(i);
        tmp(i).value = rounded_float(static_cast<float>(w));
    }
    const auto weight = [&](Index i) {
        return static_cast<double>(tmp(i).value);
    };
    double d{};
    for (Index j = 0; j < n; ++j) {
        const double dot = retry_product<double>(
            n, weight,
            [&](Index i) {
                return primitive_entry(coefficient(i, j), divisor(i));
            },
            0.);
        if (j == k)
            d = dot;
        else if (dot != 0)
            return std::nullopt;
    }
    if (d == 0)
        return std::nullopt;
    // Clear the RHS denominators in the comparison, never in the input.
    // Multiply a binary32 weight by at most 27 integer bits at a time.
    // Both operands of each exact product then fit in binary64.
    const auto exceeds = [&](double limit) {
        const auto length = 2 * static_cast<std::size_t>(n);
        const double diff = retry_product<double>(
            common < base ? length : 2 * length,
            [&](auto p) {
                const Index i = (p % length) / 2;
                auto m = common;
                if (common != 1 && p % 2 == 0) {
                    const auto g = divisor(i);
                    if (g > 1)
                        m /= g / std::gcd(g, odd_significand(rhs(i)));
                }
                return weight(i) * (p < length ? m % base : m - m % base);
            },
            [&](auto p) -> double {
                const Index i = (p % length) / 2;
                const auto g = divisor(i);
                if (p % 2)
                    return -limit * primitive_entry(coefficient(i, k), g);
                const double b = rhs(i);
                return g == 1 ? b
                              : primitive_entry(
                                    b, std::gcd(g, odd_significand(b)));
            },
            0.);
        // diff / d is the signed distance from the chosen endpoint.
        return diff != 0 && ((diff < 0) != (d < 0)) == (limit < 0);
    };
    constexpr double top = std::numeric_limits<float>::max();
    return !exceeds(top) && !exceeds(-top);
}

// nullopt asks the caller to retry with a wider exponent range after
// releasing the first workspace. Numerical failure is always false.
template <core::floating_c Calc, core::floating_c work_t, std::size_t RhsRows,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr std::optional<bool>
try_solve_columns(const A &a, const X &x, const auto &rhs) {
    constexpr bool can_widen =
        wider_solve_v<Calc> && std::same_as<Calc, work_t>;
    using index_t = typename A::index_type;
    using col_t = typename X::index_type;
    const auto shape = solve_workspace_extents<work_t, RhsRows>(a, x);
    const index_t n = shape.extent(0);
    if (n == 0) {
        return true;
    }

    struct row {
        index_t source;
        work_t scale;
        work_t weight;
        work_t value;
    };
    const auto axis = core::slice_extents_from_left<1>(shape);
    auto rows = core::make_tensor<row>(axis);
    auto lu = core::make_tensor<work_t>(shape);

    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    using limits = std::numeric_limits<work_t>;
    work_t norm{}, max_entry{};
    bool diagonal = true;
    // A spread of one float significand leaves little margin for
    // cancellation even with the extra precision of a double solve.
    constexpr double float_roundoff = std::numeric_limits<float>::epsilon() / 2;
    bool mixed_coefficients = false;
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
                if constexpr (std::same_as<work_t, Calc> ||
                              std::same_as<Calc, float>) {
                    smallest = std::min(smallest, magnitude(v));
                }
            }
        }
        if (peak == 0) {
            return false;
        }
        if constexpr (std::same_as<Calc, float>) {
            mixed_coefficients |= smallest <= float_roundoff * peak;
        }
        // Retain binary scales when retrying double inputs in long double.
        using scale_t =
            std::conditional_t<std::same_as<Calc, double>, double, work_t>;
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
    const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
    const auto store = [&](index_t i, col_t col, work_t v) {
        if constexpr (X::rank() == 1) {
            x(i) = static_cast<Calc>(v);
        } else {
            x(i, col) = static_cast<Calc>(v);
        }
    };
    if (diagonal) {
        // Independent equations need no shared scaling or refinement.
        // Divide once in the original units, even when a different row
        // has a very large right-hand side or the quotient is subnormal.
        for (col_t col = 0; col < count; ++col) {
            for (index_t i = 0; i < n; ++i) {
                const work_t b = static_cast<Calc>(rhs(i, col));
                const work_t d = static_cast<Calc>(a(i, i));
                constexpr auto top = std::numeric_limits<Calc>::max();
                if (!core::is_finite_value(b) ||
                    (magnitude(d) < 1 && magnitude(b) > top * magnitude(d))) {
                    return false;
                }
                rows(i).value = b / d;
            }
            for (index_t i = 0; i < n; ++i)
                store(i, col, rows(i).value);
        }
        return true;
    }
    // Compare candidates in equilibrated units even when one row
    // needs a smaller divisor.
    const auto score = [&](index_t i, index_t j) {
        const auto v = magnitude(lu(i, j));
        return rows(i).weight == 1 ? v : v / rows(i).weight;
    };
    using rank_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const work_t eps = n * std::numeric_limits<rank_t>::epsilon();
    const auto safe_pivot = [&](work_t s) {
        return s >= 1 || s * s > eps * norm;
    };
    std::optional<decltype(core::make_tensor<index_t>(axis))> columns;
    const auto column_order = [&]() -> auto & {
        if (!columns) {
            columns.emplace(axis);
            for (index_t j = 0; j < n; ++j)
                (*columns)(j) = j;
        }
        return *columns;
    };
    // Pivot singleton columns first. Their equations are solved last,
    // so their RHS cannot contaminate independent subsystems. Removing
    // a pivot row can expose another singleton. Track column counts in
    // the spare row workspace to keep the search quadratic on sparse
    // matrices. Dense columns need only a search for two nonzeros.
    index_t singletons = 0;
    for (index_t j = 0; j < n;) {
        if (singletons && rows(j).source != 1) {
            ++j;
            continue;
        }
        index_t i = 0;
        while (i < n && (lu(i, j) == 0 || rows(i).value != 0))
            ++i;
        if (i == n)
            return false;
        if (!singletons) {
            index_t k = i + 1;
            while (k < n && lu(k, j) == 0)
                ++k;
            if (k < n) {
                ++j;
                continue;
            }
        }
        if (!safe_pivot(score(i, j))) {
            ++j;
            continue;
        }
        if (!singletons) {
            // No row has moved yet. Borrow source for the number of
            // active rows per column, and value for the removed-row flag.
            for (index_t k = 0; k < n; ++k)
                rows(k).source = 0;
            for (index_t r = 0; r < n; ++r) {
                for (index_t k = 0; k < n; ++k)
                    rows(k).source += lu(r, k) != 0;
            }
        }
        rows(i).value = 1;
        for (index_t k = singletons; k < n; ++k)
            rows(k).source -= lu(i, k) != 0;
        if (singletons != j) {
            auto &order = column_order();
            for (index_t r = 0; r < n; ++r) {
                std::swap(lu(r, singletons), lu(r, j));
            }
            std::swap(order(singletons), order(j));
            std::swap(rows(singletons).source, rows(j).source);
        }
        j = ++singletons;
    }
    if (singletons) {
        for (index_t j = 0; j < n; ++j)
            rows(j).source = j;
    }
    // An isolated row introduces no fill and preserves a small RHS
    // beside a much larger one, even after eliminating a larger entry.
    const auto partial_score = [&](index_t i, index_t j) {
        const auto s = score(i, j);
        if (safe_pivot(s)) {
            for (index_t k = j + 1; k < n; ++k) {
                if (lu(i, k) != 0)
                    return s;
            }
            return limits::max();
        }
        return s;
    };
    // A tiny LU update can reappear as a normal solution component
    // after substitution. Recompute before any column has been written.
    constexpr bool check_range =
        std::same_as<work_t, double> && std::same_as<Calc, double>;
    bool tiny = factor_lu<check_range>(lu, rows, partial_score);
    if constexpr (can_widen) {
        if (tiny)
            return std::nullopt;
    }

    // Extra exponent range must not relax the original rank policy.
    const auto suspect_rank = [&] {
        for (index_t i = 0; i < n; ++i) {
            const auto d = score(i, i);
            if (!core::is_finite_value(d) || (d < 1 && d * d <= eps * norm)) {
                return true;
            }
        }
        return needs_rank_check(lu, rows, eps * norm);
    };
    const auto variable = [&](index_t j) {
        return columns ? (*columns)(j) : j;
    };
    const auto coefficient = [&](index_t i, index_t j) -> long double {
        const long double v = static_cast<Calc>(a(rows(i).source, variable(j)));
        return v / rows(i).scale;
    };
    const auto certify = [&] {
        for (index_t i = 0; i < n; ++i) {
            const auto d = score(i, i);
            if (!core::is_finite_value(d) || d <= eps) {
                return false;
            }
        }
        return resolved_rank(lu, rows, eps * norm, coefficient);
    };

    // Complete pivoting can destroy an exact cancellation. Keep the
    // partial factors if their inverse passes the independent check
    // against A. Excessive growth always warrants refactorization.
    const bool growth = excessive_growth(lu, rows, max_entry, eps * norm);
    const bool sensitive = !growth && suspect_rank();
    if (growth || (sensitive && !certify())) {
        // Preserve structural pivots even if another block grew during
        // elimination. Each has a single nonzero and no growth of its own.
        auto &order = column_order();
        for (index_t i = 0; i < n; ++i) {
            const auto r = rows(i).source;
            for (index_t j = 0; j < n; ++j) {
                lu(i, j) = static_cast<Calc>(a(r, order(j))) / rows(i).scale;
            }
        }
        const auto complete_score = [&](index_t i, index_t j) {
            if (j < singletons && lu(i, j) != 0)
                return limits::max();
            return score(i, j);
        };
        tiny = factor_lu<check_range>(lu, rows, complete_score, &order);
        if constexpr (can_widen) {
            if (tiny)
                return std::nullopt;
        }
        if (suspect_rank() && !certify()) {
            return false;
        }
    }
    // U can grow much faster than the dimension of the system.
    // Use its largest pivot as additional binary headroom.
    work_t peak = 1;
    for (index_t i = 0; i < n; ++i) {
        peak = std::max(peak, score(i, i));
    }
    const work_t room = 8 * row_scale(work_t(n)) * row_scale(peak);
    struct correction {
        long double value;
        long double bound;
    };
    // Only extreme right-hand sides and refinement need scratch.
    std::optional<decltype(core::make_tensor<correction>(axis))> scratch;
    const auto workspace = [&]() -> auto & {
        if (!scratch) {
            scratch.emplace(axis);
        }
        return *scratch;
    };
    // A signed basis vector can be certified in linear time: its
    // corresponding signed matrix column must equal the original RHS.
    // This avoids refining an entire column for exact cancellations.
    const auto exact_basis_solution = [&](col_t col) {
        index_t k = 0;
        while (k < n && rows(k).value == 0)
            ++k;
        if (k == n || magnitude(rows(k).value) != 1)
            return false;
        for (index_t j = k + 1; j < n; ++j) {
            if (rows(j).value != 0)
                return false;
        }
        const auto src = variable(k);
        for (index_t i = 0; i < n; ++i) {
            if (static_cast<Calc>(rhs(i, col)) !=
                static_cast<Calc>(a(i, src)) * rows(k).value)
                return false;
        }
        return true;
    };
    // In binary32, certify any multiple of a column by comparing exact
    // cross products. Rounding the quotient before this check can spread
    // the irreducible error of its only nonzero component into exact zeros.
    const auto proportional_rhs = [&](col_t col) {
        index_t k = 0;
        for (index_t j = 1; j < n; ++j) {
            if (magnitude(rows(j).value) > magnitude(rows(k).value))
                k = j;
        }
        const auto src = variable(k);
        index_t r = 0;
        while (r < n && static_cast<Calc>(a(r, src)) == 0)
            ++r;
        if (r == n)
            return false;
        const double p = static_cast<Calc>(rhs(r, col));
        const double q = static_cast<Calc>(a(r, src));
        if (p == 0 ||
            magnitude(p) > std::numeric_limits<float>::max() * magnitude(q))
            return false;
        for (index_t i = 0; i < n; ++i) {
            if (p * static_cast<Calc>(a(i, src)) !=
                q * static_cast<Calc>(rhs(i, col)))
                return false;
        }
        for (index_t j = 0; j < n; ++j)
            rows(j).value = 0;
        rows(k).value = p / q;
        return true;
    };
    // LU pivot order pairs each row with a variable in its own independent
    // block. Once factorization is complete, borrow the sign of the positive
    // equilibration weight to mark solved blocks for this RHS. Their residual
    // can include unavoidable rounding and must not drive further corrections.
    const auto certified = [&](index_t i) {
        if constexpr (std::same_as<Calc, float>)
            return rows(i).weight < 0;
        return false;
    };
    // A small coupled core can feed arbitrarily many singleton equations.
    // Carry all values over the same denominator, rather than feeding a
    // rounded quotient back into the next equation. The two numerator parts
    // reuse the correction buffer. Accept this representation only if every
    // original row holds exactly, including the core equations.
    // The maximum double is outside the admissible numerator range. It
    // marks rows outside this component without a separate membership array.
    constexpr double inactive = std::numeric_limits<double>::max();
    const auto scaled_chain = [&](col_t col,
                                  auto &trial) -> std::optional<bool> {
        constexpr int cap = small_float_system::capacity;
        index_t ids[cap]{};
        int size = 0;
        double scale = 1;
        for (index_t i = 0; i < n; ++i) {
            if (trial(i).value == inactive)
                continue;
            if (i >= singletons) {
                if (size == cap)
                    return std::nullopt;
                ids[size++] = i;
            } else {
                // Include non-binary pivot factors in the common denominator.
                // A power-of-two rescaling keeps this multiplier in [1, 2).
                const double v = magnitude(
                    static_cast<Calc>(a(rows(i).source, variable(i))));
                if (v == 0)
                    return std::nullopt;
                scale *= v / row_scale(v);
                if (scale >= 2)
                    scale *= .5;
            }
        }
        small_float_system core_block{};
        core_block.a[1][1] = core_block.a[2][2] = 1;
        for (int i = 0; i < size; ++i) {
            const auto src = rows(ids[i]).source;
            core_block.a[i][cap] = static_cast<Calc>(rhs(src, col));
            for (int j = 0; j < size; ++j) {
                core_block.a[i][j] =
                    static_cast<Calc>(a(src, variable(ids[j])));
            }
        }
        const double d =
            size ? scale * core_block.determinant(size, 0, 0) : scale;
        if (d == 0)
            return std::nullopt;
        for (int j = 0; j < size; ++j) {
            trial(ids[j]) = {scale * core_block.determinant(size, j, cap), 0};
        }
        // These bounds keep products with any float and their least
        // significant bits normal in double, even after cancellation.
        const auto safe = [](double v) {
            return v == 0 ||
                   (magnitude(v) >= 0x1p-800 && magnitude(v) <= 0x1p660);
        };
        for (index_t k = n; k > 0; --k) {
            const index_t i = k - 1, first = std::min(i, singletons);
            if (trial(i).value == inactive)
                continue;
            const auto src = rows(i).source;
            for (index_t j = 0; j < first; ++j) {
                if (coefficient(i, j) != 0)
                    return std::nullopt;
            }
            const auto count = 2 * static_cast<std::size_t>(n - first);
            const auto residual = [&] {
                return retry_product<double>(
                    count + 1,
                    [&](auto j) {
                        return j == count ? static_cast<Calc>(rhs(src, col))
                                          : -static_cast<Calc>(a(
                                                src, variable(first + j / 2)));
                    },
                    [&](auto j) {
                        if (j == count)
                            return d;
                        const auto &x = trial(first + j / 2);
                        if (x.value == inactive)
                            return 0.;
                        return static_cast<double>(j % 2 ? x.bound : x.value);
                    },
                    std::numeric_limits<double>::quiet_NaN());
            };
            if (i < singletons) {
                const double pivot = static_cast<Calc>(a(src, variable(i)));
                if (pivot == 0)
                    return std::nullopt;
                auto &v = trial(i);
                v = {};
                const double hi = residual() / pivot;
                if (!safe(hi))
                    return std::nullopt;
                v.value = hi;
                const double r = residual();
                if (r == 0)
                    continue;
                v.bound = r / pivot;
                if (!safe(v.bound))
                    return std::nullopt;
                if (residual() == 0)
                    continue;
                // The true numerator may require a third part. The
                // endpoint times d needs only two. Since all earlier
                // dependencies are exact, test the range directly there.
                constexpr double top = std::numeric_limits<float>::max();
                const double limit = (hi < 0) != (d < 0) ? -top : top;
                const double head = d * limit;
                const auto tail = retry_product<double>(
                    2, [&](int j) { return j ? -head : d; },
                    [&](int j) { return j ? 1. : limit; }, 0.);
                v = {head, tail};
                const double e = residual();
                if (e != 0 && ((e < 0) != (pivot < 0)) == (hi < 0))
                    return false;
                return std::nullopt;
            }
            if (residual() != 0)
                return std::nullopt;
        }
        for (index_t i = 0; i < n; ++i) {
            if (trial(i).value == inactive)
                continue;
            const double hi = trial(i).value, lo = trial(i).bound;
            const auto diff = [&](double limit) {
                return retry_product<double>(
                    3,
                    [&](int j) { return j == 0   ? hi
                                        : j == 1 ? lo
                                                 : -limit; },
                    [&](int j) { return j == 2 ? d : 1.; }, 0.);
            };
            double value{};
            if (!small_float_system::round_ratio(hi + lo, d, value, diff))
                return false;
            rows(i).value = value;
        }
        return true;
    };
    const auto small_blocks = [&](col_t col) -> std::optional<bool> {
        constexpr int cap = small_float_system::capacity;
        const auto block = [&](int size, const index_t *ids,
                               bool has_tail = false) {
            small_float_system system{};
            system.a[1][1] = system.a[2][2] = 1;
            for (int i = 0; i < size; ++i) {
                const auto r = rows(ids[i]).source;
                system.a[i][cap] = static_cast<Calc>(rhs(r, col));
                for (int j = 0; j < size; ++j) {
                    system.a[i][j] = static_cast<Calc>(a(r, variable(ids[j])));
                }
            }
            double values[cap]{};
            if (!system.solve(size, values))
                return false;
            // Always check the range, even if an outgoing value needs
            // rounding. In that case leave the dependent equations to
            // refinement until a larger closed subsystem covers them.
            if (has_tail) {
                for (int k = 0; k < size; ++k) {
                    for (index_t t = 0; t < n; ++t) {
                        if (coefficient(t, ids[k]) == 0 ||
                            std::find(ids, ids + size, t) != ids + size)
                            continue;
                        if (system.determinant(size, k, cap, values[k]) != 0) {
                            return true;
                        }
                        break;
                    }
                }
            }
            for (int k = 0; k < size; ++k) {
                auto &r = rows(ids[k]);
                r.value = values[k];
                if (n > cap)
                    r.weight = -magnitude(r.weight);
            }
            return true;
        };
        if (n <= cap) {
            const index_t ids[cap]{0, 1, 2, 3};
            return block(static_cast<int>(n), ids);
        }
        auto &trial = workspace();
        bool complete = true;
        // 0 unseen, 1 pending, 2 visited. Visit every block even if an
        // earlier one is too large: a small block can still prove overflow.
        for (index_t i = 0; i < n; ++i)
            trial(i) = {inactive, 0};
        for (index_t i = 0; i < n; ++i) {
            if (trial(i).bound != 0)
                continue;
            index_t ids[cap]{};
            int size = 0;
            trial(i).bound = 1;
            for (;;) {
                index_t u = 0;
                while (u < n && trial(u).bound != 1)
                    ++u;
                if (u == n)
                    break;
                trial(u) = {0, 2};
                if (size < cap)
                    ids[size++] = u;
                else
                    size = cap + 1;
                for (index_t j = 0; j < n; ++j) {
                    if (trial(j).bound == 0 &&
                        (coefficient(u, j) != 0 || coefficient(j, u) != 0)) {
                        trial(j).bound = 1;
                    }
                }
            }
            if (size <= cap) {
                if (!block(size, ids))
                    return false;
                for (int j = 0; j < size; ++j)
                    trial(ids[j]).value = inactive;
                continue;
            }
            const auto ok = scaled_chain(col, trial);
            if (ok && !*ok)
                return false;
            if (!ok)
                complete = false;
            for (index_t j = 0; j < n; ++j) {
                if (trial(j).value == inactive)
                    continue;
                if (ok)
                    rows(j).weight = -magnitude(rows(j).weight);
                trial(j) = {inactive, 2};
            }
        }
        if (complete)
            return true;

        // A large connected block can contain small closed subsystems.
        // Follow each pivot row's dependencies rather than every edge in
        // both directions. The paired rows/variables form a square system,
        // uniquely determined since the full matrix has passed rank checks.
        // Stop at the first excess variable, keeping the search quadratic.
        for (index_t i = 0; i < n; ++i) {
            if (certified(i))
                continue;
            index_t ids[cap]{i};
            int size = 1;
            for (int k = 0; k < size && size <= cap; ++k) {
                for (index_t j = 0; j < n; ++j) {
                    if (coefficient(ids[k], j) == 0 ||
                        std::find(ids, ids + size, j) != ids + size)
                        continue;
                    if (size == cap) {
                        ++size;
                        break;
                    }
                    ids[size++] = j;
                }
            }
            if (size <= cap && !block(size, ids, true))
                return false;
        }
        for (index_t i = 0; i < n; ++i) {
            if (!certified(i))
                return std::nullopt;
        }
        return true;
    };
    const auto exact_residual = [&](index_t i, col_t col, const auto &value) {
        const auto src = rows(i).source;
        const auto length = static_cast<std::size_t>(n);
        return retry_product<double>(
            length + 1,
            [&](auto j) {
                return j == length ? static_cast<Calc>(rhs(src, col))
                                   : -static_cast<Calc>(a(src, variable(j)));
            },
            [&](auto j) {
                return j == length ? 1. : static_cast<double>(value(j));
            },
            std::numeric_limits<double>::quiet_NaN());
    };
    // Even inside a larger block a triangular tail may determine an
    // endpoint exactly. When every other term is certified, the sign of
    // the exact residual divided by the diagonal decides which side of
    // the endpoint the true component lies on.
    const auto check_endpoints = [&](col_t col) -> std::optional<bool> {
        auto &marks = workspace();
        for (index_t j = 0; j < n; ++j)
            marks(j).bound = certified(j);
        for (index_t k = n; k > 0; --k) {
            const index_t i = k - 1;
            if (certified(i))
                continue;
            const auto d = coefficient(i, i);
            if (d == 0)
                continue;
            index_t j = 0;
            while (j < n &&
                   (j == i || marks(j).bound != 0 || coefficient(i, j) == 0))
                ++j;
            if (j != n)
                continue;
            const auto r = exact_residual(
                i, col, [&](index_t p) { return rows(p).value; });
            if (r == 0) {
                marks(i).bound = 1;
            } else if (magnitude(rows(i).value) ==
                           std::numeric_limits<float>::max() &&
                       ((r < 0) != (d < 0)) == (rows(i).value < 0)) {
                return false;
            }
        }
        const auto b = [&](index_t i) {
            return static_cast<Calc>(rhs(rows(i).source, col)) / rows(i).scale;
        };
        const auto check = [&]() -> std::optional<bool> {
            bool complete = true;
            for (index_t k = 0; k < n; ++k) {
                constexpr double top = std::numeric_limits<float>::max();
                if (marks(k).bound > 0 || magnitude(rows(k).value) != top)
                    continue;
                const auto ok =
                    coupled_float_endpoint(lu, marks, k, coefficient, b);
                if (!ok)
                    complete = false;
                else if (!*ok)
                    return false;
                else if (marks(k).bound == 0)
                    marks(k).bound = 1;
            }
            if (!complete)
                return std::nullopt;
            return true;
        };
        if (const auto ok = check())
            return ok;

        // Repeated row factors can push the adjugate past 24 bits even
        // when a much smaller exact certificate exists. Only on failure,
        // divide each row by its common odd factor. Keep the resolved
        // flag in the sign of the divisor in the existing scratch space.
        bool changed = false;
        for (index_t i = 0; i < n; ++i) {
            std::int32_t g = 0;
            for (index_t j = 0; j < n && g != 1; ++j) {
                g = std::gcd(g, odd_significand(coefficient(i, j)));
            }
            changed |= g > 1;
            marks(i).bound = marks(i).bound > 0 ? g : -g;
        }
        return changed ? check() : std::nullopt;
    };
    // Follow dependencies of a tentative float endpoint in pivot order.
    // The selected equations use only the selected variables, with one row
    // per variable. Since A has full rank, this square subsystem determines
    // those components uniquely. Other equations may still need rounding.
    const auto exact_endpoint_block = [&](col_t col) {
        const auto value = [&](index_t j) { return rows(j).value; };
        auto &marks = workspace();
        for (index_t j = 0; j < n; ++j) {
            marks(j).value =
                !certified(j) &&
                magnitude(value(j)) == std::numeric_limits<Calc>::max();
        }
        // Reuse the correction buffer: 0 unseen, 1 pending, 2 verified.
        for (;;) {
            index_t i = 0;
            while (i < n && marks(i).value != 1)
                ++i;
            if (i == n)
                return true;
            if (exact_residual(i, col, value) != 0)
                return false;
            marks(i).value = 2;
            for (index_t j = 0; j < n; ++j) {
                if (marks(j).value == 0 && !certified(j) &&
                    coefficient(i, j) != 0) {
                    marks(j).value = 1;
                }
            }
        }
    };
    const auto tol = (2.L * n + 1) * std::numeric_limits<Calc>::epsilon();
    // A rank certificate alone does not select the most accurate solution.
    // On sensitive systems form b - A*x with one final rounding, including
    // the RHS in the same exact dot product. Keep the best iterate even
    // when rounding temporarily increases the residual. Reuse the correction
    // buffer for the trial solution and its update, one column at a time.
    const auto refine_sensitive = [&](col_t col, bool endpoint = false) {
        constexpr int max_corrections = 16;
        auto &trial = workspace();
        // The bound field holds the candidate until verify() needs it.
        for (index_t j = 0; j < n; ++j) {
            trial(j).bound = rows(j).value;
        }
        long double best = std::numeric_limits<long double>::infinity();
        long double best_change = 1;
        index_t best_nonzero = n;
        for (int step = 0; step <= max_corrections; ++step) {
            long double error{};
            index_t nonzero{};
            for (index_t i = 0; i < n; ++i) {
                if (certified(i)) {
                    trial(i).value = 0;
                    continue;
                }
                const auto r = exact_residual(
                    i, col, [&](index_t j) { return trial(j).bound; });
                if (!core::is_finite_value(r))
                    return;
                nonzero += r != 0;
                trial(i).value = static_cast<long double>(r) / rows(i).scale;
                if (r != 0) {
                    // Compare row-wise backward errors. A large equation
                    // can have an irreducible residual exceeding the entire
                    // RHS of a different equation. Use the same headroom
                    // as substitution on binary64-only platforms.
                    const long double scale = rows(i).scale * rows(i).weight;
                    const long double down =
                        wider_solve_v<Calc> ? 1.L : 1.L / room;
                    const auto src = rows(i).source;
                    long double bound = magnitude(
                        scaled_rhs(static_cast<long double>(
                                       static_cast<Calc>(rhs(src, col))),
                                   scale, down));
                    for (index_t j = 0; j < n; ++j) {
                        bound += magnitude(coefficient(i, j) / rows(i).weight) *
                                 (magnitude(trial(j).bound) * down);
                    }
                    const auto residual = magnitude(
                        scaled_rhs(static_cast<long double>(r), scale, down));
                    error =
                        std::max(error, bound == 0 ? 1.L : residual / bound);
                }
            }
            // A large component can have an irreducible rounding error.
            // Among candidates with acceptable row errors, prefer the
            // smallest relative correction. Enforcing an extra exact row
            // may otherwise change the sign of a much smaller component.
            long double change = 0;
            if (error != 0) {
                substitute(lu, trial);
                if constexpr (std::same_as<Calc, double>) {
                    // A homogeneous equation can retain relative error 1
                    // while its components converge rapidly to zero. Try
                    // removing just those cancelled by their correction,
                    // and accept only if *all* original equations agree.
                    if (step != 0 && error > tol && !tiny) {
                        const auto candidate = [&](index_t j) {
                            const auto &t = trial(j);
                            return magnitude(t.bound + t.value) <=
                                           0x1p-26 * magnitude(t.bound)
                                       ? 0.L
                                       : t.bound;
                        };
                        index_t i = 0;
                        while (i < n && exact_residual(i, col, candidate) == 0)
                            ++i;
                        if (i == n) {
                            for (index_t j = 0; j < n; ++j) {
                                rows(j).value = candidate(j);
                            }
                            return;
                        }
                    }
                }
                if (error <= tol) {
                    for (index_t j = 0; j < n; ++j) {
                        const auto d = magnitude(trial(j).value);
                        if (d == 0)
                            continue;
                        // A component converging to zero may be entirely
                        // cancellation noise. Near an endpoint the first
                        // iterate can be orders of magnitude too large.
                        // Using it to scale later corrections makes a
                        // still inaccurate trial look fully converged.
                        auto base = magnitude(trial(j).bound);
                        if (!endpoint) {
                            base = std::max<long double>(
                                base, magnitude(rows(j).value));
                        }
                        if (d > 0x1p-26 * base) {
                            long double local{};
                            for (index_t k = j + 1; k < n; ++k) {
                                const auto v = lu(j, k) * trial(k).value;
                                local = std::max(local, magnitude(v));
                            }
                            const auto floor =
                                local * 0x1p-26 / magnitude(lu(j, j));
                            base = std::max(base, floor);
                        }
                        change = std::max(change, d >= base ? 1.L : d / base);
                    }
                } else {
                    change = 1;
                }
            }
            if (change < best_change ||
                (change == best_change &&
                 (error < best || (error == best && nonzero < best_nonzero)))) {
                if (step != 0) {
                    for (index_t j = 0; j < n; ++j) {
                        rows(j).value = trial(j).bound;
                    }
                }
                best = error;
                best_change = change;
                best_nonzero = nonzero;
            }
            if (best == 0 || step == max_corrections)
                return;
            bool changed = false;
            for (index_t j = 0; j < n; ++j) {
                auto &t = trial(j);
                const auto v = t.bound + t.value;
                if (!core::is_finite_value(v) ||
                    magnitude(v) > std::numeric_limits<Calc>::max())
                    return;
                auto next = static_cast<Calc>(rhs_precision<true>(v));
                if constexpr (std::same_as<Calc, float>) {
                    next = rounded_float(next);
                }
                changed |= next != t.bound;
                t.bound = next;
            }
            if (!changed) {
                // An unrelated rounding floor can favor an earlier iterate
                // with a spurious small component. At the float boundary
                // prefer the fixed point if it satisfies every row.
                if (endpoint && error <= tol) {
                    for (index_t j = 0; j < n; ++j) {
                        rows(j).value = trial(j).bound;
                    }
                }
                return;
            }
        }
    };
    const auto verify = [&](col_t col, long double shrink) {
        const auto residual = [&](index_t i) {
            if (certified(i))
                return correction{};
            const long double b = static_cast<Calc>(rhs(rows(i).source, col));
            const long double scale = rows(i).scale;
            if constexpr (std::same_as<Calc, float>) {
                // Binary32 products fit exactly in double. Accumulate
                // before scaling, without one division per coefficient.
                double r = b, bound = magnitude(b);
                for (index_t j = 0; j < n; ++j) {
                    const auto aij =
                        static_cast<Calc>(a(rows(i).source, variable(j)));
                    const double term = aij * rows(j).value;
                    r -= term;
                    bound += magnitude(term);
                }
                return correction{r / scale, bound / scale};
            }
            auto r = scaled_rhs(b, scale, shrink);
            auto bound = magnitude(r);
            for (index_t j = 0; j < n; ++j) {
                const auto term = coefficient(i, j) * (rows(j).value * shrink);
                r -= term;
                bound += magnitude(term);
            }
            if constexpr (!wider_solve_v<Calc> && std::same_as<Calc, double> &&
                          binary64_product<Calc>) {
                // With no extra exponent range the verification itself
                // can lose several products below the subnormal floor.
                // Preserve their combined contribution before correcting x.
                if (bound < std::numeric_limits<Calc>::min() /
                                std::numeric_limits<Calc>::epsilon()) {
                    const auto exact = exact_residual(
                        i, col, [&](index_t j) { return rows(j).value; });
                    // An unscaled residual may underflow even when the
                    // equilibrated residual is normal. Preserve the latter.
                    constexpr auto normal = std::numeric_limits<Calc>::min();
                    if (core::is_finite_value(exact) &&
                        (scale >= 1 || magnitude(exact) >= normal)) {
                        r = scaled_rhs(static_cast<long double>(exact), scale,
                                       shrink);
                    }
                }
            }
            return correction{r, bound};
        };
        const auto acceptable = [&](index_t i, const correction &r) {
            const auto relative = tol * r.bound;
            if (magnitude(r.value) <= relative)
                return true;
            // Rounding a solution component below the normal range can
            // cost half a subnormal unit. Apply that allowance only to
            // equations containing the component, in residual units.
            using result_limits = std::numeric_limits<Calc>;
            long double weight{};
            for (index_t j = 0; j < n; ++j) {
                if (magnitude(rows(j).value) < result_limits::min()) {
                    weight += magnitude(coefficient(i, j));
                }
            }
            const auto rounding =
                weight * shrink * result_limits::denorm_min() / 2;
            return magnitude(r.value) <= relative + rounding;
        };
        for (index_t i = 0; i < n; ++i) {
            const auto r = residual(i);
            if (!core::is_finite_value(r.value)) {
                return false;
            }
            if (acceptable(i, r)) {
                continue;
            }
            // A correction can move an error to a formerly exact row.
            // Recompute every denominator at the current solution. Only
            // correct unresolved rows, so an unavoidable rounding error
            // in a large equation cannot swamp a smaller equation.
            auto &delta = workspace();
            // A well-conditioned block can start with an error as large
            // as the largest RHS even when its own RHS is nearly zero.
            // Budget half a working significand of progress per step
            // across the result type's full exponent range. Stop as soon
            // as the correction no longer changes the rounded result.
            using result_limits = std::numeric_limits<Calc>;
            constexpr int span = result_limits::max_exponent -
                                 result_limits::min_exponent +
                                 result_limits::digits;
            constexpr int max_corrections =
                std::max(24, 2 + span / (limits::digits / 2));
            for (int step = 0; step <= max_corrections; ++step) {
                bool converged = true;
                for (index_t j = 0; j < n; ++j) {
                    auto &d = delta(j);
                    d = residual(j);
                    if (!core::is_finite_value(d.value))
                        return false;
                    if (acceptable(j, d))
                        d.value = 0;
                    else
                        converged = false;
                }
                if (converged)
                    return true;
                if (step == max_corrections)
                    break;

                // Refinement can shrink a homogeneous subsystem towards
                // zero forever without decreasing its relative residual.
                // Try zeroing just the variables in failing homogeneous
                // rows. Keep this candidate only if every equation passes.
                if (step == 1) {
                    for (index_t j = 0; j < n; ++j) {
                        delta(j).bound = rows(j).value;
                    }
                    // Clearing a variable can expose a dependency in a
                    // previously satisfied homogeneous equation. Each
                    // additional pass clears at least one more variable.
                    for (index_t pass = 0;; ++pass) {
                        bool changed = false, valid = true;
                        for (index_t j = 0; j < n; ++j) {
                            if (pass == 0) {
                                if (delta(j).value == 0)
                                    continue;
                            } else {
                                const auto test = residual(j);
                                if (core::is_finite_value(test.value) &&
                                    acceptable(j, test))
                                    continue;
                            }
                            valid = false;
                            if (pass == n || static_cast<Calc>(rhs(
                                                 rows(j).source, col)) != 0) {
                                continue;
                            }
                            for (index_t k = 0; k < n; ++k) {
                                if (!certified(k) && coefficient(j, k) != 0) {
                                    rows(k).value = 0;
                                    changed = true;
                                }
                            }
                        }
                        if (valid)
                            return true;
                        if (!changed)
                            break;
                    }
                    for (index_t j = 0; j < n; ++j) {
                        rows(j).value = delta(j).bound;
                    }
                }
                substitute(lu, delta);
                bool changed = false;
                for (index_t j = 0; j < n; ++j) {
                    const auto v = rows(j).value + delta(j).value / shrink;
                    if (!core::is_finite_value(v) ||
                        magnitude(v) > std::numeric_limits<Calc>::max()) {
                        return false;
                    }
                    const auto next = static_cast<Calc>(v);
                    changed |= next != rows(j).value;
                    rows(j).value = next;
                }
                if (!changed && step != 0)
                    return false;
            }
            return false;
        }
        return true;
    };
    for (col_t col = 0; col < count; ++col) {
        // A normalized RHS can exceed max() even when every component of
        // the solution fits. Leave room for sums of n normalized terms.
        work_t down = 1;
        bool small_rhs = false;
        const auto needs_scale = [&](index_t i) {
            const auto scale = rows(i).scale;
            return scale < room &&
                   magnitude(rows(i).value) > (limits::max() / room) * scale;
        };
        for (index_t i = 0; i < n; ++i) {
            const work_t b = static_cast<Calc>(rhs(rows(i).source, col));
            if (!core::is_finite_value(b)) {
                return false;
            }
            rows(i).value = b;
            if constexpr (std::same_as<work_t, Calc>) {
                if (needs_scale(i)) {
                    down = 1 / room;
                }
            }
            if constexpr (std::same_as<work_t, Calc> &&
                          std::same_as<Calc, double>) {
                const auto scale = rows(i).scale;
                small_rhs |=
                    b != 0 && scale > 1 && magnitude(b) < limits::min() * scale;
            }
        }
        // Without a wider exponent format, scale only connected LU
        // blocks. Reuse the correction workspace as a three-state mark
        // (independent, pending, scaled) until substitution is complete.
        constexpr bool local = !can_widen && std::same_as<work_t, Calc>;
        if constexpr (local) {
            if (down != 1) {
                auto &marks = workspace();
                for (index_t i = 0; i < n; ++i) {
                    marks(i).bound = needs_scale(i) ? -1 : 1;
                }
                for (;;) {
                    index_t i = 0;
                    while (i < n && marks(i).bound >= 0) {
                        ++i;
                    }
                    if (i == n) {
                        break;
                    }
                    marks(i).bound = down;
                    for (index_t j = 0; j < n; ++j) {
                        if (marks(j).bound == 1 &&
                            (lu(i, j) != 0 || lu(j, i) != 0)) {
                            marks(j).bound = -1;
                        }
                    }
                }
            }
        }
        // With no wider exponent range, a tiny column can lose every
        // bit before substitution. Lift it by an exact power of two if
        // both the raw and equilibrated entries are bounded by one.
        work_t restore = 1;
        if constexpr (local && std::same_as<Calc, double>) {
            if (small_rhs && down == 1) {
                bool bounded = true;
                for (index_t i = 0; i < n; ++i) {
                    bounded &= magnitude(rows(i).value) <=
                               std::min(work_t{1}, rows(i).scale);
                }
                if (bounded) {
                    for (index_t i = 0; i < n; ++i)
                        rows(i).value *= 0x1p64;
                    restore = 0x1p-64;
                }
            }
        }
        const auto solve_one = [&]<typename T>(auto &values, T factor) {
            constexpr bool wide_rhs = !std::same_as<T, work_t>;
            const auto factor_for = [&](index_t i) -> T {
                if constexpr (local) {
                    if (factor != 1) {
                        return static_cast<T>(workspace()(i).bound);
                    }
                }
                return factor;
            };
            T smallest = std::numeric_limits<T>::max(), largest{};
            for (index_t i = 0; i < n; ++i) {
                const T b = rows(i).value, scale = rows(i).scale;
                const T shrink = factor_for(i);
                if (scale < 1 && magnitude(b) * shrink >
                                     std::numeric_limits<T>::max() * scale) {
                    return false;
                }
                values(i).value =
                    rhs_precision<wide_rhs>(scaled_rhs(b, scale, shrink));
                if constexpr (std::same_as<Calc, float>) {
                    const T mag = magnitude(values(i).value);
                    if (mag != 0)
                        smallest = std::min(smallest, mag);
                    largest = std::max(largest, mag);
                }
            }
            // Float systems use a double LU, whose substitutions can
            // still lose every bit of a smaller, independent equation.
            // Recheck suspect columns after rounding to the result type.
            constexpr bool check =
                binary64_product<double> &&
                (std::same_as<Calc, double> || std::same_as<Calc, float>);
            constexpr bool watch = check && std::same_as<Calc, double>;
            bool lost = substitute<wide_rhs, watch>(lu, values);
            const bool mixed =
                mixed_coefficients || smallest <= float_roundoff * largest;
            smallest = std::numeric_limits<T>::max();
            largest = 0;
            bool boundary = false;
            for (index_t i = 0; i < n; ++i) {
                const auto v = values(i).value * restore;
                const T shrink = factor_for(i);
                if (!core::is_finite_value(v))
                    return false;
                constexpr auto top = std::numeric_limits<Calc>::max();
                const T limit = top * shrink;
                if (magnitude(v) > limit) {
                    // A wider LU can overshoot an exact endpoint by a few
                    // work units. Consider it only within half a result
                    // ulp and certify it against the original equations.
                    if constexpr (check && !std::same_as<T, Calc>) {
                        if (magnitude(v) - limit >
                            limit *
                                (std::numeric_limits<Calc>::epsilon() / 4)) {
                            return false;
                        }
                        rows(i).value = v < 0 ? -top : top;
                        boundary = true;
                    } else {
                        return false;
                    }
                } else {
                    rows(i).value = static_cast<Calc>(v / shrink);
                    if constexpr (std::same_as<Calc, float>) {
                        const T mag = magnitude(rows(i).value);
                        smallest = std::min(smallest, mag);
                        largest = std::max(largest, mag);
                    }
                }
            }
            if constexpr (check) {
                if constexpr (std::same_as<Calc, float>) {
                    lost = largest != 0 && smallest <= float_roundoff * largest;
                    constexpr auto top = std::numeric_limits<Calc>::max();
                    if (lost && proportional_rhs(col))
                        return true;
                    // A uniform RHS can leave tiny noise or cancel a true
                    // component to zero. Skip the zeros only when their
                    // paired pivot rows form a closed homogeneous subsystem.
                    const auto tiny_component = [&] {
                        if (smallest != 0)
                            return true;
                        for (index_t i = 0; i < n; ++i) {
                            const auto v = magnitude(rows(i).value);
                            if (v != 0) {
                                if (v <= float_roundoff * largest)
                                    return true;
                                continue;
                            }
                            if (static_cast<Calc>(rhs(rows(i).source, col)) !=
                                0)
                                return true;
                            for (index_t j = 0; j < n; ++j) {
                                if (rows(j).value != 0 &&
                                    coefficient(i, j) != 0)
                                    return true;
                            }
                        }
                        return false;
                    };
                    if (boundary || largest == top ||
                        (lost &&
                         (mixed || largest >= top / 2 || tiny_component()))) {
                        if (const auto ok = small_blocks(col))
                            return *ok;
                        if ((boundary || largest == top) &&
                            !exact_endpoint_block(col) &&
                            !check_endpoints(col).value_or(true))
                            return false;
                    }
                    // Correct cancellation from the original A and b before
                    // a row-local update pushes a finite solution past max().
                    if (boundary || (lost && largest > top / 2)) {
                        refine_sensitive(col, true);
                        if (!verify(col, factor))
                            return false;
                        // Refinement can change which components round to
                        // an endpoint. An overshoot still needs a proof for
                        // the final candidate, not just the initial one.
                        return !boundary || exact_endpoint_block(col) ||
                               check_endpoints(col).value_or(false);
                    }
                } else if (boundary) {
                    // Every equation involving a boundary candidate must
                    // hold exactly, even when individual products overflow.
                    for (index_t i = 0; i < n; ++i) {
                        for (index_t j = 0; j < n; ++j) {
                            if (magnitude(rows(j).value) ==
                                    std::numeric_limits<Calc>::max() &&
                                coefficient(i, j) != 0) {
                                if (exact_residual(i, col, [&](index_t k) {
                                        return rows(k).value;
                                    }) != 0)
                                    return false;
                                break;
                            }
                        }
                    }
                }
                if (lost && !sensitive && !tiny && !growth) {
                    lost = !exact_basis_solution(col);
                }
                // Refine from A and b. Recombining rounded LU entries can
                // turn an exact cancellation into a spurious residual.
                // After growth, verify() already performs row-wise refinement.
                // Widened float products retain the full significand of
                // both operands. Ordinary columns need only verification,
                // unless the coefficients or scaled RHS span many orders.
                const bool refine = std::same_as<Calc, double> || mixed;
                if (sensitive || tiny || (lost && !growth && refine)) {
                    refine_sensitive(col);
                }
            }
            return !(growth || sensitive || wide_rhs || tiny || boundary ||
                     lost) ||
                   verify(col, factor);
        };
        // The inputs alone cannot predict underflow of a product in
        // substitution. Keep the LU precision but extend the exponent
        // range for the entire at-risk column when the platform allows.
        // Apply the same binary headroom in wide storage. Unscaled
        // intermediates above double::max() otherwise bypass the normal
        // rounding of LU updates and can push a finite solution out of range.
        if (!(can_widen && (down != 1 || small_rhs)
                  ? solve_one(workspace(), static_cast<long double>(down))
                  : solve_one(rows, down))) {
            return false;
        }
        for (index_t i = 0; i < n; ++i) {
            if constexpr (std::same_as<Calc, float>) {
                if (n > small_float_system::capacity && col + 1 < count) {
                    rows(i).weight = magnitude(rows(i).weight);
                }
            }
            store(variable(i), col, rows(i).value);
        }
    }
    return true;
}

template <core::floating_c Calc, std::size_t RhsRows, core::mdspan_c A,
          core::mdspan_c X>
[[nodiscard]] constexpr bool solve_columns(const A &a, const X &x,
                                           const auto &rhs) {
    using work_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const auto result = try_solve_columns<Calc, work_t, RhsRows>(a, x, rhs);
    if constexpr (wider_solve_v<Calc>) {
        if (!result.has_value()) {
            return *try_solve_columns<Calc, long double, RhsRows>(a, x, rhs);
        }
    }
    return *result;
}

} // namespace mdtensor::linalg::detail
