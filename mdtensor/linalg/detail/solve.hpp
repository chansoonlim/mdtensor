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
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../../core/base/checked_cast.hpp"
#include "../../core/base/floating.hpp"
#include "../../math/detail/scalar_sqrt.hpp"
#include "../../math/detail/tiny_ratio.hpp"
#include "contract.hpp"
#include "exact_float_block.hpp"
#include "factorization.hpp"
#include "float_result.hpp"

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
            // A flushed product can still change the low bits of a
            // nonzero normal sum. Re-evaluate just this triangular
            // update, including the original RHS, with one rounding.
            if constexpr (std::same_as<decltype(value), double>) {
                constexpr double low = limits::min() / limits::epsilon();
                if (first != last && value != 0 && magnitude(value) < low * n &&
                    core::detail::protect_subnormals()) {
                    const auto len = static_cast<std::size_t>(last - first);
                    value = retry_product<double>(
                        len + 1,
                        [&](auto j) {
                            return j == len ? rows(i).value : -lu(i, first + j);
                        },
                        [&](auto j) {
                            return j == len ? 1. : rows(first + j).value;
                        },
                        value);
                }
            }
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

// A mixed column may have no common binary lift. Accumulate the
// triangular updates in integer limbs before rounding (DAZ / FTZ may
// discard the stored operands themselves). Preserve the pivot quotient.
template <core::detail::binary_float T>
[[nodiscard]] constexpr T mixed_divide(T x, T d) {
    if (!std::is_constant_evaluated() &&
        core::detail::tiny_ratio_possible(x, d))
        return core::detail::tiny_ratio(x, d);
    return x / d;
}

constexpr bool substitute_mixed(const auto &lu, auto &rows, const auto &marks) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const auto n = lu.extent(0);
    bool lost = false;
    const auto update = [&](index_t i, index_t first, index_t last) {
        if (first == last)
            return;
        const auto len = static_cast<std::size_t>(last - first);
        // Dependencies can carry a larger lift than the current row.
        // Apply D*LU*inv(D) only on crossing edges. Shift the larger
        // factor to avoid underflow of an otherwise significant term.
        const auto operands = [&](index_t j) {
            double a = -lu(i, j), b = rows(j).value;
            if (a != 0 && marks(i).bound != marks(j).bound) {
                auto &large = magnitude(a) > magnitude(b) ? a : b;
                large *= marks(i).bound / marks(j).bound;
            }
            return std::pair{a, b};
        };
        const auto previous = rows(i).value;
        rows(i).value = retry_product<double>(
            len + 1,
            [&](auto j) {
                return j == len ? previous : operands(first + j).first;
            },
            [&](auto j) { return j == len ? 1. : operands(first + j).second; },
            std::numeric_limits<double>::quiet_NaN());
        lost |= core::detail::truth(previous) &&
                !core::detail::truth(rows(i).value);
    };
    for (index_t i = 0; i < n; ++i)
        update(i, 0, i);
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        update(i, k, n);
        rows(i).value = mixed_divide(rows(i).value, lu(i, i));
    }
    return lost;
}

// An independent subset in increasing pivot order has the same
// triangular factors as the corresponding rows and columns of LU.
template <class LU, class Index> struct component_lu {
    using index_type = Index;
    const LU &lu;
    const Index *ids;
    Index n;
    constexpr Index extent(int) const { return n; }
    constexpr auto operator()(Index i, Index j) const {
        return lu(ids[i], ids[j]);
    }
};

constexpr double float_tail_guard(std::size_t n) {
    return (static_cast<double>(n) + 2) * 0x1p-49;
}

// Certify normal binary32 tails without recomputing an entire inverse
// column in integer arithmetic. For the error e in a trial x, let i
// maximize |e_i| / w_i. If every row satisfies
//   |A_ii| w_i > |b_i - (Ax)_i| + sum_{j != i} |A_ij| w_j,
// the triangle inequality at i gives |e_j| < w_j for all j.
// In an independent block any bijection from rows to dominant
// columns is equivalent to relabelling the rows in this proof.
// Substitution only proposes x and w. Check the inequalities
// in the original units, independently of the quality of the factors.
template <bool Independent, class index_t>
constexpr bool verify_float_tail(index_t n, auto &trial, const auto &entry,
                                 const auto &right) {
    for (index_t i = 0; i < n; ++i) {
        auto &&t = trial(i);
        const double w = magnitude(static_cast<double>(t.value));
        if (!(w >= 0x1p-200 && w < 0x1p127) ||
            !same_float_rounding(static_cast<double>(t.bound), w))
            return false;
        if constexpr (Independent)
            t.value = w;
    }
    // Products of the bounded proposals and binary32 inputs are normal
    // in binary64 or zero. Allow 16 unit roundoffs per term for products,
    // residuals, both magnitude sums and the final comparison. In an
    // independent sparse block skip exact zeros, so only the evaluated
    // terms contribute roundoff. Keep the original midpoint test above.
    for (index_t i = 0; i < n; ++i) {
        double r = right(i), scale = magnitude(r), off = 0, diag = 0;
        index_t col = i, terms = n;
        for (index_t j = 0; j < n; ++j) {
            const double a = entry(i, j);
            if constexpr (Independent) {
                if (a == 0) {
                    --terms;
                    continue;
                }
            }
            const auto &t = trial(j);
            const double term = a * static_cast<double>(t.bound);
            r -= term;
            scale += magnitude(term);
            const double v = magnitude(a * static_cast<double>(t.value));
            if (Independent ? v > diag : j == i) {
                off += diag;
                diag = v;
                col = j;
            } else {
                off += v;
            }
        }
        const double guard = float_tail_guard(terms);
        if (!(diag > off + magnitude(r) + guard * (scale + off + diag)))
            return false;
        if constexpr (Independent) {
            // Mark dominant columns in place. Every column must
            // dominate a different row, irrespective of pivot order.
            if (trial(col).value < 0)
                return false;
            trial(col).value = -trial(col).value;
        }
    }
    return true;
}

template <bool Independent = false, class LU>
constexpr bool certify_float_tail(const LU &lu, const auto &rows, auto &trial,
                                  const auto &entry, const auto &right) {
    using index_t = typename LU::index_type;
    const index_t n = lu.extent(0);
    // In a homogeneous equation weights proportional to |x| cannot
    // prove the strict inequality. Use the inverse to propose them.
    bool relative = Independent;
    for (index_t i = 0; i < n; ++i) {
        const auto b = right(i);
        relative &= b != 0;
        trial(i).value = b / rows(i).scale;
    }
    substitute(lu, trial);
    const double guard = float_tail_guard(n);
    for (index_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(trial(i).value);
        if (!(magnitude(x) >= 0x1p-126 && magnitude(x) < 0x1p127))
            return false;
        trial(i).bound = x;
        // Independent dense blocks often have mixed signs. Direct
        // relative weights avoid cancellation in a second substitution.
        if (relative)
            trial(i).value = x * (16 * guard);
        else {
            // A smaller proposal fits more rounding intervals. The
            // residual check below enforces the same margin either way.
            constexpr int factor = Independent ? 4 : 16;
            trial(i).value =
                (entry(i, i) / rows(i).scale) * x * (factor * guard);
        }
    }
    // For a positive inverse this supplies slack even far from the diagonal.
    if (!relative)
        substitute(lu, trial);
    const auto verify = [&] {
        return verify_float_tail<Independent>(n, trial, entry, right);
    };
    if constexpr (Independent) {
        if (verify())
            return true;
        // Recover more slack from the rounding intervals. Use a
        // common absolute radius for diagonally dominant blocks.
        double radius = 0x1p127, fraction = 1;
        for (index_t i = 0; i < n; ++i) {
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto gap = float_midpoint_gap(x) / 4;
            radius = std::min(radius, gap);
            if (gap < fraction * x)
                fraction = gap / x;
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value = radius;
        if (verify())
            return true;
        // Scaling one variable can destroy diagonal dominance. Fit a
        // common relative radius and give homogeneous rows extra slack
        // to break equality when the off-diagonal terms share a sign.
        // Verify the same strict inequalities for the new weights.
        for (index_t i = 0; i < n; ++i) {
            const auto extra = !relative && right(i) == 0 ? 16 * guard : 0;
            trial(i).value = (fraction + extra) *
                             magnitude(static_cast<double>(trial(i).bound));
        }
        if (verify())
            return true;
        // Equal solution magnitudes can hide coordinate scaling. For
        // A = R B R, inverse square roots of |A_ii| remove |R_ii| from
        // the column weights. Fit one scale to all rounding intervals,
        // then check the same strict inequalities in the original units.
        double scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const double diag = magnitude(static_cast<double>(entry(i, i)));
            if (diag == 0) {
                scale = 0;
                break;
            }
            const double root = mdtensor::ufunc::detail::scalar_sqrt(diag);
            const double x = magnitude(static_cast<double>(trial(i).bound));
            trial(i).value = 1 / root;
            scale = std::min(scale, (float_midpoint_gap(x) / 4) * root);
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value *= scale;
        if (verify())
            return true;
        // Probe a row of the inverse via U^T, L^T. If row/column
        // signs make the inverse positive, the signs of this row
        // align the contributions in every other row too. One more
        // substitution then estimates the absolute inverse applied
        // to row-wise roundoff scales. This can certify permuted,
        // scaled tridiagonal blocks even at weak dominance.
        for (index_t i = 0; i < n; ++i) {
            double v = i == 0 ? 1 : 0;
            for (index_t j = 0; j < i; ++j)
                v -= lu(j, i) * trial(j).value;
            trial(i).value = v / lu(i, i);
        }
        for (index_t k = n; k > 0; --k) {
            auto &v = trial(k - 1).value;
            for (index_t j = k; j < n; ++j)
                v -= lu(j, k - 1) * trial(j).value;
        }
        for (index_t i = 0; i < n; ++i) {
            double mass = magnitude(right(i));
            for (index_t j = 0; j < n; ++j) {
                const double x = trial(j).bound;
                mass += magnitude(entry(i, j) * x);
            }
            auto &v = trial(i).value;
            v = (v < 0 ? -mass : mass) / rows(i).scale;
        }
        substitute(lu, trial);
        // Reserve a quarter of the admissible half-gap for rounding.
        // Only verify() can accept the candidate, regardless of signs.
        scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto w = magnitude(static_cast<double>(trial(i).value));
            if (!(w > 0x1p-200 && w < 0x1p200)) {
                scale = 0;
                break;
            }
            scale = std::min(scale, (float_midpoint_gap(x) * 0.375) / w);
        }
        if (scale > 0) {
            for (index_t i = 0; i < n; ++i)
                trial(i).value *= scale;
            if (verify())
                return true;
        }
        // Equilibrate absolute row sums. The largest share of each
        // column detects isolated scalings in dense blocks. Summing
        // the shares also accounts for multiple sparse neighbours.
        const auto shares = [&](bool peak) {
            for (index_t j = 0; j < n; ++j)
                trial(j).value = 0;
            for (index_t i = 0; i < n; ++i) {
                double mass = 0;
                for (index_t j = 0; j < n; ++j)
                    mass += magnitude(static_cast<double>(entry(i, j)));
                if (mass == 0)
                    return false;
                for (index_t j = 0; j < n; ++j) {
                    const double a = entry(i, j);
                    const auto share = magnitude(a) / mass;
                    auto &v = trial(j).value;
                    if (!peak)
                        v += share;
                    else if (share > v)
                        v = share;
                }
            }
            return true;
        };
        if (!shares(true))
            return false;
        // Several columns can require larger radii at once. First
        // move all radii together, including those below the common
        // radius. Retain one equal share per column to keep even
        // isolated equations positive. Only verify() certifies a fit.
        const double share_floor = 1. / n;
        scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const double share = static_cast<double>(trial(i).value);
            if (share == 0)
                return false;
            const double ratio = (1 - share) / share;
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto gap = float_midpoint_gap(x) / 4;
            if (gap == 0)
                return false;
            trial(i).value = ratio + share_floor;
            scale = std::min(scale, gap / (ratio + share_floor));
            if (ratio > 1)
                radius = std::min(radius, gap / ratio);
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value *= scale;
        if (verify())
            return true;
        // A sparse neighbour may still need the common radius.
        // Undo the scale and share to recover the Jacobi proposal.
        for (index_t i = 0; i < n; ++i) {
            const auto w = magnitude(static_cast<double>(trial(i).value));
            const double ratio = w / scale - share_floor;
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            trial(i).value =
                std::max(radius, ratio * (radius + 16 * guard * x));
        }
        if (verify())
            return true;
        // Inverse column sums give row-scale invariant radii.
        // A bounded number of in-place sweeps raises the largest term
        // in each weak row. This is only a proposal: require strict
        // dominance and distinct columns in the original equations.
        if (!shares(false))
            return false;
        scale = std::numeric_limits<double>::max();
        for (index_t j = 0; j < n; ++j) {
            const auto x = magnitude(static_cast<double>(trial(j).bound));
            const double share = trial(j).value;
            if (share == 0)
                return false;
            scale = std::min(scale, (float_midpoint_gap(x) / 4) * share);
        }
        if (scale == 0)
            return false;
        for (index_t j = 0; j < n; ++j)
            trial(j).value = scale / trial(j).value;
        for (int sweep = 0; sweep < 4; ++sweep) {
            bool changed = false;
            for (index_t i = 0; i < n; ++i) {
                index_t col = 0;
                double largest = 0, sum = 0;
                for (index_t j = 0; j < n; ++j) {
                    const double a = entry(i, j);
                    const double w = trial(j).value;
                    const auto v = magnitude(a * w);
                    sum += v;
                    if (v > largest) {
                        largest = v;
                        col = j;
                    }
                }
                if (2 * largest <= sum) {
                    // Aim just beyond equality to leave room for
                    // residuals. This sweep can only enlarge radii.
                    auto &t = trial(col);
                    if (largest == 0)
                        return false;
                    t.value *= (1 + 0x1p-6) * ((sum - largest) / largest);
                    if (!same_float_rounding(static_cast<double>(t.bound),
                                             static_cast<double>(t.value)))
                        return false;
                    changed = true;
                }
            }
            if (!changed)
                break;
        }
    }
    return verify();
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
template <bool Track>
constexpr bool excessive_growth(const auto &lu, const auto &rows, auto peak,
                                auto threshold, auto &growth_peak) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const auto n = lu.extent(0);
    for (index_t i = 0; i < n; ++i) {
        auto largest = magnitude(lu(i, i));
        for (index_t j = i + 1; j < n; ++j) {
            largest = std::max(largest, magnitude(lu(i, j)));
        }
        const auto growth = (largest / rows(i).weight) / peak;
        if (!core::is_finite_value(growth))
            return true;
        if constexpr (Track)
            growth_peak = std::max(growth_peak, growth);
        if (growth > 1 && threshold * growth >= (1 / growth) / growth) {
            return true;
        }
    }
    return false;
}

// Probe the inverse of the equilibrated system without forming it. Solve
// U^T z = s, L^T y = z, choosing each sign of s to reinforce the partial
// sum. A chain of moderate pivots can amplify errors even if no individual
// pivot is small. The probe only requests verification, never rejects A.
template <bool ScreenFloat>
constexpr bool needs_rank_check(const auto &lu, auto &rows, auto threshold,
                                auto growth_peak, auto &inverse_peak) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    // Both workspaces are private dense owners. Avoid repeated mapping
    // evaluation in the triangular passes, including in constant expressions.
    using matrix = std::remove_cvref_t<decltype(lu)>;
    static_assert(
        std::same_as<typename matrix::layout_type, core::stdex::layout_right>);
    const auto *factors = lu.data();
    auto *work = rows.data();
    constexpr double unit = std::numeric_limits<float>::epsilon() / 2;
    constexpr double full = unit / std::numeric_limits<double>::epsilon();
    constexpr double floor = full * unit;
    double upper = 0, lower = 0;
    for (index_t i = 0; i < n; ++i) {
        auto &v = work[i].value;
        v = 0;
        double column = 0;
        for (index_t j = 0; j < i; ++j) {
            const auto u = factors[j * n + i];
            v -= u * work[j].value;
            if constexpr (ScreenFloat)
                column += magnitude(u);
        }
        const auto pivot = factors[i * n + i];
        v = (v + (v < 0 ? -1 : 1)) / pivot;
        if constexpr (ScreenFloat) {
            // Bound every U^T substitution with |rhs| <= 1, even
            // when the first signs cancel in the pending sums.
            if (upper < floor)
                upper =
                    std::max(upper, (1 + column * upper) / magnitude(pivot));
        }
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        auto &v = work[i].value;
        const auto z = v;
        double column = 0;
        for (index_t j = k; j < n; ++j) {
            const auto l = factors[j * n + i];
            v -= l * work[j].value;
            if constexpr (ScreenFloat)
                column += magnitude(l);
        }
        if constexpr (ScreenFloat) {
            // |z_i| >= 1/|U_ii|. Bound the second probe by the triangle
            // inequality as we go. Float row scales fit in double, so
            // all weights are one. Stop growing the bound once it can
            // no longer rule out a change to the component cutoff.
            if (lower < floor)
                lower = std::max(lower, magnitude(z) + column * lower);
            // L^T can cancel a large intermediate from U^T. Keep that
            // warning for component screening only, never for rank.
            inverse_peak =
                std::max(inverse_peak, magnitude(z) * work[i].weight);
        }
        const auto growth = magnitude(v) * work[i].weight;
        inverse_peak = std::max(inverse_peak, growth);
        if (!core::is_finite_value(growth) ||
            (growth > 1 && threshold * growth >= 1 / growth)) {
            return true;
        }
    }
    if constexpr (ScreenFloat) {
        // Probe the factors independently for component accuracy only.
        // Reuse the row scratch. Allow a factor of two for rounding in
        // the bounds and stop once every component is already flagged.
        const auto probe = [&]<bool Upper>(double bound) {
            if (inverse_peak >= full || 2 * bound * growth_peak <= floor)
                return;
            for (index_t i = 0; i < n; ++i)
                work[i].value = 0;
            for (index_t k = 0; k < n; ++k) {
                const index_t i = Upper ? k : n - 1 - k;
                const index_t first = Upper ? i + 1 : 0, end = Upper ? n : i;
                auto &v = work[i].value;
                if constexpr (Upper)
                    v /= factors[i * n + i];
                // Choose the sign that maximizes the squared norm of
                // this value and the remaining sums after the update.
                double norm = 1, dot = 0;
                for (index_t j = first; j < end; ++j) {
                    const auto a = factors[i * n + j];
                    norm += a * a;
                    dot += a * work[j].value;
                }
                // Vary the magnitudes too. A shared column can favor
                // the same sign for otherwise opposing rows.
                const double taper = 1 + static_cast<double>(i) / n;
                v += (norm * v < dot ? -1 : 1) /
                     (taper * magnitude(factors[i * n + i]));
                inverse_peak = std::max(inverse_peak, magnitude(v));
                if (inverse_peak >= full)
                    return;
                for (index_t j = first; j < end; ++j)
                    work[j].value -= factors[i * n + j] * v;
            }
        };
        probe.template operator()<true>(upper);
        probe.template operator()<false>(lower);
        // A long triangular chain can hide even a large component when
        // several rows cancel together in U^T. Probe U in the direction
        // of the actual back substitution as well. Only a component
        // warning can change here, never the rank decision above.
        if (inverse_peak < full && 2 * upper * growth_peak > floor) {
            for (index_t k = n; k > 0; --k) {
                const index_t i = k - 1;
                auto &v = work[i].value;
                v = 0;
                for (index_t j = k; j < n; ++j)
                    v -= factors[i * n + j] * work[j].value;
                const double taper = 1 + static_cast<double>(i) / n;
                v = (v + (v < 0 ? -1 : 1) / taper) / factors[i * n + i];
                inverse_peak = std::max(inverse_peak, magnitude(v));
                if (inverse_peak >= full)
                    break;
            }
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
        // Well below the first binary32 midpoint, even num/d can
        // underflow in double. Keep the sign from the determinants.
        if (num != 0 && magnitude(num) <= 0x1p-151 * magnitude(d)) {
            const bool negative = (num < 0) != (d < 0);
            value = std::bit_cast<double>(std::uint64_t{negative} << 63);
            return true;
        }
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
        const float rounded = store_float_result(mag);
        double w = widen_float_result(rounded);
        if (mag != w && !same_float_rounding(mag, mag * 0x1p-50)) {
            const auto bits = std::bit_cast<std::uint32_t>(rounded);
            const bool up = mag > w;
            const auto next = std::bit_cast<float>(up ? bits + 1 : bits - 1);
            const double mid = (w + widen_float_result(next)) / 2;
            const auto diff = difference(q < 0 ? -mid : mid);
            const bool above = (diff < 0) == (num < 0);
            if (diff == 0 ? (bits & 1) != 0 : above == up)
                w = widen_float_result(next);
        }
        value = q < 0 ? -w : w;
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
// Use the rounded value when refining a binary32 result.
constexpr float rounded_float(float value) {
    if (std::is_constant_evaluated())
        return value;
    const volatile float rounded = value;
    return rounded;
}

// Batch only columns that need a retry. A fixed tile bounds the extra
// storage independently of the number of right-hand sides.
template <std::size_t RhsRows, core::mdspan_c A, core::mdspan_c X>
struct float_solve_retry {
    using exact = exact_float_block;
    static constexpr std::size_t tile = 8;
    // The partition needs two indices per row. Small systems bypass it
    // and large ones always use the vector, so keep a minimal array there.
    static constexpr auto partition_slots = [] {
        constexpr std::size_t limit = 128;
        constexpr auto n = solve_order_v<RhsRows, A, X>;
        if constexpr (n == core::dyn)
            return limit;
        else if constexpr (n <= small_float_system::capacity || n > limit / 2)
            return std::size_t{1};
        else
            return 2 * n;
    }();

    typename X::index_type columns[tile]{};
    exact::buffer<128> values;
    exact::buffer<240> matrix;
    exact::workspace scratch;
    // Pivot indices and block lengths, shared by all RHS tiles.
    exact::buffer<partition_slots, typename A::index_type> partition;
    bool partitioned{};
};

// Both factors must already be rounded to binary32. Their product is
// exact in binary64. Account for lost terms only while their sum is
// exact too. Opposite tails can cancel even in a nonzero residual.
template <class Index>
constexpr std::optional<double> float_residual_if_exact(Index n, double rhs,
                                                        const auto &term) {
    double lost = 0;
    for (Index j = 0; j < n; ++j) {
        const double tail = add_float_product(rhs, -term(j));
        if (tail != 0 && add_float_product(lost, tail) != 0)
            return std::nullopt;
    }
    if (lost != 0)
        return std::nullopt;
    return rhs;
}

// Count homogeneous equations supported entirely on the zero components.
// With full rank these rows are independent. Only a square subsystem
// proves that every proposed zero is structural.
constexpr bool structural_zeros(auto n, auto zeros, const auto &value,
                                const auto &rhs, const auto &coefficient) {
    using I = decltype(n);
    I isolated = 0;
    for (I i = 0; i < n; ++i) {
        if (rhs(i) != 0)
            continue;
        I j = 0;
        while (j < n && (value(j) == 0 || coefficient(i, j) == 0))
            ++j;
        isolated += j == n;
    }
    return isolated == zeros;
}

// Exact residuals are rounded separately before substitution. Even on a
// well-conditioned system two rows can round to the same correction when
// their difference determines a much smaller component. Check only columns
// already flagged by LU or refinement. An outlying component has to occur
// in an active equation to warrant a further solve.
template <class Index>
constexpr bool resolve_double_tails(Index n, const auto &entry,
                                    const auto &rhs, const auto &value,
                                    const auto &residual, const auto &store) {
    using limits = std::numeric_limits<double>;
    using core::detail::fp_magnitude;
    using exact = exact_float_block;
    using bits = std::uint64_t;

    // Work on stored exponents so neither rounding nor DAZ can erase
    // a small product. A zero is below every product of finite nonzeros.
    using format = exact::format<bits>;
    constexpr int unit = limits::min_exponent - limits::digits;
    const auto exponent = [](bits m) {
        if (!m)
            return 4 * unit;
        return int(format::exponent(m)) + unit - 1 +
               int(std::bit_width(format::significand(m)));
    };
    // If a product extends below the least subnormal, even a correctly
    // rounded zero residual cannot prove that the equation holds.
    const auto last_bit = [](bits m) {
        return int(format::exponent(m)) + unit +
               std::countr_zero(format::significand(m));
    };
    struct warning {
        bool endpoint{}, underflow{}, gap{}, weak_pivot{};
        constexpr bool retry() const {
            return endpoint || ((underflow || gap) && weak_pivot);
        }
    };
    const auto inspect = [&](Index i, warning &w) {
        // Products with large exponent separation may differ by more
        // than a significand. A tiny structural block with its own scale
        // is harmless, as is a column consisting of exact zeros only.
        int lo = 2 * limits::max_exponent;
        int hi = exponent(fp_magnitude(rhs(i))), pivot = 4 * unit;
        for (Index j = 0; j < n; ++j) {
            const bits a = fp_magnitude(entry(i, j));
            if (!a)
                continue;
            const bits v = fp_magnitude(value(j));
            const int e = exponent(a) + exponent(v);
            if (v && e < unit + 2 * format::fraction &&
                last_bit(a) + last_bit(v) < unit)
                w.underflow = true;
            if (j == i)
                pivot = e;
            lo = std::min(lo, e);
            hi = std::max(hi, e);
        }
        // Substitution may round an endpoint inward as well as out.
        w.endpoint |= fp_magnitude(value(i)) >= fp_magnitude(limits::max() / 2);
        if (hi >= 2 * unit) {
            // A tiny off-diagonal alone does not imply cancellation.
            // Look for a pivot contribution obscured by larger terms
            // in its row. Each product estimate can miss a carry bit.
            w.gap |= hi - lo >= limits::digits - 2;
            w.weak_pivot |= hi - pivot > 2;
        }
    };
    warning column;
    for (Index i = 0; i < n && !column.retry(); ++i)
        inspect(i, column);
    if (!column.retry())
        return true;

    // Partition by the original nonzero pattern in pivot order. An
    // endpoint in a small block must not drag unrelated blocks through
    // exact elimination. Reuse storage across disconnected retries.
    exact::buffer<64, Index> order;
    exact::buffer<72, bits> input;
    exact::workspace scratch;
    auto *ids = order.get(n);
    for (Index i = 0; i < n; ++i)
        ids[i] = i;
    for (Index start = 0; start < n;) {
        Index end = start + 1;
        warning block;
        for (Index next = start; next < end; ++next) {
            const Index i = ids[next];
            if (!block.underflow || !block.retry())
                inspect(i, block);
            for (Index k = end; k < n; ++k) {
                const Index j = ids[k];
                if (fp_magnitude(entry(i, j)) || fp_magnitude(entry(j, i)))
                    std::swap(ids[end++], ids[k]);
            }
        }
        if (block.retry()) {
            Index k = start;
            while (!block.underflow && k < end &&
                   !fp_magnitude(residual(ids[k])))
                ++k;
            if (k < end) {
                const std::size_t m = end - start;
                if (m >= std::numeric_limits<std::size_t>::max() / m)
                    return false;
                auto *data = input.get(m * (m + 1));
                auto *out = data;
                for (Index i = start; i < end; ++i) {
                    for (Index j = start; j < end; ++j)
                        *out++ = std::bit_cast<bits>(entry(ids[i], ids[j]));
                    *out++ = std::bit_cast<bits>(rhs(ids[i]));
                }
                if (!exact::solve(data, m, 1, scratch))
                    return false;
                for (Index i = start; i < end; ++i)
                    store(ids[i], std::bit_cast<double>(data[i - start]));
            }
        }
        start = end;
    }
    return true;
}

// nullopt asks the caller to retry with extra exponent headroom after
// releasing the first workspace. Numerical failure is always false.
template <core::floating_c Calc, core::floating_c work_t, std::size_t RhsRows,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr std::optional<bool>
try_solve_columns(const A &matrix, const X &x, const auto &right,
                  const std::uint8_t *lift = nullptr) {
    constexpr bool can_widen =
        wider_solve_v<Calc> && std::same_as<Calc, work_t>;
    using index_t = typename A::index_type;
    using col_t = typename X::index_type;
    using exact = exact_float_block;
    using retry_data = float_solve_retry<RhsRows, A, X>;
    constexpr auto tile = retry_data::tile;
    constexpr auto reserved =
        std::same_as<Calc, float> ? sizeof(std::optional<retry_data>) : 0;
    const auto shape =
        solve_workspace_extents<work_t, RhsRows, reserved>(matrix, x);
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

    // Keep float results in double scratch without flushing subnormals
    // during either conversion. Preserve the requested calculation dtype.
    const auto to_float = [](auto value) {
        if constexpr (std::same_as<decltype(value), double>)
            return store_float_result(value);
        else
            return static_cast<float>(value);
    };
    // DAZ can turn a nonzero off-diagonal into a structural zero, or
    // erase an RHS before equilibration. Retry from the original bits
    // before either decision. A wider workspace represents every binary64
    // input normally. With binary64-only arithmetic shift affected
    // equations and RHS by the same factor, rejecting an overflowing lift.
    constexpr bool binary64 =
        std::same_as<Calc, double> && core::detail::binary_float<Calc>;
    const auto read = [&](const auto &source) -> decltype(auto) {
        if constexpr (binary64 && !wider_solve_v<Calc>) {
            return [&](auto i, auto j) {
                const auto v = core::detail::fp_cast<double>(source(i, j));
                return lift && lift[i] ? core::detail::scale_up_64(v) : v;
            };
        } else {
            return (source);
        }
    };
    const auto &a = read(matrix);
    const auto &rhs = read(right);
    const auto retry_input = [](work_t v) {
        if constexpr (binary64 && std::same_as<Calc, work_t>)
            return !std::is_constant_evaluated() &&
                   core::detail::subnormal(v) &&
                   core::detail::protect_subnormals();
        return false;
    };
    const auto input = [&](auto value) {
        if constexpr (std::same_as<Calc, float>)
            return widen_float_result(to_float(value));
        else
            return core::detail::fp_cast<work_t>(
                core::detail::fp_cast<Calc>(value));
    };
    const auto rounded_value = [](auto value) {
        if constexpr (std::same_as<Calc, float>)
            return widen_float_result(store_float_result(value));
        else
            return core::detail::fp_cast<work_t>(
                core::detail::fp_cast<Calc>(value));
    };
    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    using limits = std::numeric_limits<work_t>;
    work_t norm{}, max_entry{};
    bool diagonal = true;
    // A spread of one float significand leaves little margin for
    // cancellation even with the extra precision of a double solve.
    constexpr double float_roundoff = std::numeric_limits<float>::epsilon() / 2;
    index_t mixed_rows{};
    for (index_t i = 0; i < n; ++i) {
        work_t peak{}, smallest = limits::max();
        for (index_t j = 0; j < n; ++j) {
            const work_t v = input(a(i, j));
            if (retry_input(v))
                return std::nullopt;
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
        // Even with gradual underflow, vectorizing a whole row can
        // replace v / peak by v * (1 / peak). A subnormal row scale
        // may have an infinite reciprocal. Lift the equation before
        // equilibration, using the same retry as for flushing inputs.
        if constexpr (binary64 && std::same_as<work_t, Calc>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(peak))
                return std::nullopt;
        }
        if constexpr (std::same_as<Calc, float>) {
            mixed_rows += smallest <= float_roundoff * peak;
        }
        // Retain binary scales when retrying double inputs in long double.
        using scale_t =
            std::conditional_t<std::same_as<Calc, double>, double, work_t>;
        const work_t scale = peak < std::numeric_limits<scale_t>::min()
                                 ? peak
                                 : row_scale(static_cast<scale_t>(peak));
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
        const auto narrow = [&] {
            if constexpr (!std::same_as<Calc, float>)
                return core::detail::fp_cast<Calc>(v);
            else if constexpr (std::same_as<typename X::value_type, float>)
                return store_float_result(v);
            else
                return widen_float_result(store_float_result(v));
        };
        const auto result =
            core::detail::fp_cast<typename X::value_type>(narrow());
        if constexpr (X::rank() == 1) {
            x(i) = result;
        } else {
            x(i, col) = result;
        }
    };
    if (diagonal) {
        // Independent equations need no shared scaling or refinement.
        // Divide once in the original units, even when a different row
        // has a very large right-hand side or the quotient is subnormal.
        for (col_t col = 0; col < count; ++col) {
            for (index_t i = 0; i < n; ++i) {
                const work_t b = input(rhs(i, col));
                if (retry_input(b))
                    return std::nullopt;
                const work_t d = input(a(i, i));
                constexpr auto top = std::numeric_limits<Calc>::max();
                if (!core::is_finite_value(b) ||
                    (magnitude(d) < 1 && magnitude(b) > top * magnitude(d))) {
                    return false;
                }
                if constexpr (binary64 && std::same_as<Calc, work_t>) {
                    if (!std::is_constant_evaluated() &&
                        core::detail::tiny_ratio_possible(b, d)) {
                        rows(i).value = core::detail::tiny_ratio(b, d);
                        continue;
                    }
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
    work_t inverse_peak{}, growth_peak = 1;
    const auto suspect_rank = [&] {
        inverse_peak = 0;
        for (index_t i = 0; i < n; ++i) {
            const auto d = score(i, i);
            if (!core::is_finite_value(d) || (d < 1 && d * d <= eps * norm)) {
                return true;
            }
        }
        return needs_rank_check<std::same_as<Calc, float>>(
            lu, rows, eps * norm, growth_peak, inverse_peak);
    };
    const auto variable = [&](index_t j) {
        return columns ? (*columns)(j) : j;
    };
    const auto coefficient = [&](index_t i, index_t j) -> long double {
        const long double v = input(a(rows(i).source, variable(j)));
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
    const bool growth = excessive_growth<std::same_as<Calc, float>>(
        lu, rows, max_entry, eps * norm, growth_peak);
    bool sensitive = !growth && suspect_rank();
    if (growth || (sensitive && !certify())) {
        // Preserve structural pivots even if another block grew during
        // elimination. Each has a single nonzero and no growth of its own.
        auto &order = column_order();
        for (index_t i = 0; i < n; ++i) {
            const auto r = rows(i).source;
            for (index_t j = 0; j < n; ++j) {
                lu(i, j) = input(a(r, order(j))) / rows(i).scale;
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
        const bool suspect = suspect_rank();
        if constexpr (std::same_as<Calc, float>)
            sensitive |= suspect;
        if (suspect && !certify()) {
            return false;
        }
    }
    // Even a full-rank solve can lose a component larger than half a
    // float ulp of the peak. Reuse the inverse probe to screen for
    // amplified LU roundoff. This is a retry hint, never a rank test.
    const auto cutoff_for = [&](work_t growth_hint) {
        if constexpr (std::same_as<Calc, float>) {
            // Growth in U increases the error that the inverse then
            // amplifies. Both estimates use equilibrated units. After
            // refactorization the old growth is only a separate warning:
            // the inverse estimate now belongs to different factors.
            if (!sensitive) {
                constexpr auto ratio = limits::epsilon() / float_roundoff;
                const auto risk = growth ? std::max(inverse_peak, growth_hint)
                                         : inverse_peak * growth_hint;
                return std::max(float_roundoff, ratio * risk);
            }
        }
        return float_roundoff;
    };
    const auto component_cutoff = cutoff_for(growth_peak);
    // Bound both transposed substitutions for any RHS with |s_i| <= 1.
    // Keep the individual bounds from U for the L pass. A scalar maximum
    // propagated at every step would couple independent columns.
    const auto absolute_peak = [&](index_t size, double limit, const auto &id,
                                   const auto &slot) {
        std::remove_cvref_t<decltype(slot(0))> peak = 0;
        for (index_t i = 0; i < size; ++i) {
            auto &v = slot(i);
            v = 1;
            for (index_t j = 0; j < i; ++j)
                v += magnitude(lu(id(j), id(i))) * slot(j);
            v /= magnitude(lu(id(i), id(i)));
            peak = std::max(peak, v);
            if (peak > limit)
                return peak;
        }
        for (index_t k = size; k > 0; --k) {
            auto &v = slot(k - 1);
            for (index_t j = k; j < size; ++j)
                v += magnitude(lu(id(j), id(k - 1))) * slot(j);
            peak = std::max(peak, v);
            if (peak > limit)
                break;
        }
        return peak;
    };
    // Both signed probes can cancel in the same group of rows. Absolute
    // bounds avoid that cancellation, but can grow rapidly on ordinary
    // dense matrices. Only reconsider components at least half a float
    // significand below the peak, and only for a substantial discrepancy.
    work_t extra_cutoff = 0;
    const auto tail_cutoff = [&](work_t small, work_t large) {
        constexpr double tail = 0x1p-12; // sqrt(float_roundoff)
        const auto cutoff = component_cutoff * large;
        if (n <= small_float_system::capacity || sensitive || tiny ||
            large == 0 || component_cutoff >= tail || small > tail * large)
            return cutoff;
        if (small == 0) {
            // A homogeneous zero can accompany a vulnerable nonzero tail.
            small = large;
            for (index_t i = 0; i < n; ++i) {
                const auto v = magnitude(rows(i).value);
                if (v != 0)
                    small = std::min(small, v);
            }
        }
        if (small <= cutoff || small > tail * large)
            return cutoff;
        if (extra_cutoff == 0) {
            constexpr double ratio =
                std::numeric_limits<double>::epsilon() / float_roundoff;
            const double factor = growth ? 1 : double(growth_peak);
            // Float inputs always have unit row weights. Borrow and
            // restore them once per LU without allocating RHS scratch.
            const double bound = absolute_peak(
                n, tail / (ratio * factor), [](index_t i) { return i; },
                [&](index_t i) -> auto & { return rows(i).weight; });
            for (index_t i = 0; i < n; ++i)
                rows(i).weight = 1;
            const auto hint = bound * ratio * factor;
            extra_cutoff = hint > 2 * component_cutoff ? std::min(tail, hint)
                                                       : component_cutoff;
        }
        return extra_cutoff * large;
    };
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
    // A tiny coefficient can produce a normal tail even in a well
    // conditioned system. Before rounding, test the existing substitution
    // directly against the original equations. Keep the ordinary column
    // path and every unresolved retry independent of this proposal.
    const auto certify_mixed = [&](col_t col) {
        auto *data = rows.data();
        double lo = std::numeric_limits<double>::max(), hi = 0;
        for (index_t i = 0; i < n; ++i) {
            const auto mag = magnitude(static_cast<double>(data[i].value));
            lo = std::min(lo, mag);
            hi = std::max(hi, mag);
        }
        const double cutoff = float_roundoff * hi;
        if (!(lo > 0x1p-126 && hi < 0x1p126 && lo <= cutoff))
            return false;
        // Give smaller components extra relative slack. In a homogeneous
        // row equal relative weights cannot prove strict dominance.
        // A second tier of tails (e.g. d^2 in a star inverse) needs
        // slack relative to the first tier too. Increase it with the
        // exponent drop past the screening cutoff. Check every row
        // against the original RHS, even if its scaled entries are mixed.
        const double guard = float_tail_guard(n);
        // Compute each radius once. Borrow the unit row weights as in
        // tail_cutoff(), retaining the unrounded solution in place.
        for (index_t j = 0; j < n; ++j) {
            const auto mag = magnitude(data[j].value);
            // A narrow interval may not fit a large common margin.
            // Keep headroom for the peak and its effect on each tail.
            double units = mag < hi ? 12 : 4;
            if (mag < cutoff) {
                const auto exponent = [](double v) {
                    return std::bit_cast<std::uint64_t>(v) >> 52;
                };
                units += 2 * (exponent(cutoff) - exponent(mag));
            }
            data[j].weight = mag * (units * guard);
        }
        const auto trial = [&](index_t j) {
            return correction{data[j].weight, data[j].value};
        };
        const bool certified = verify_float_tail<false>(
            n, trial,
            [&](index_t i, index_t j) {
                return input(a(data[i].source, variable(j)));
            },
            [&](index_t i) { return input(rhs(data[i].source, col)); });
        for (index_t j = 0; j < n; ++j)
            data[j].weight = 1;
        return certified;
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
            if (input(rhs(i, col)) != input(a(i, src)) * rows(k).value)
                return false;
        }
        return true;
    };
    // Test a multiple of one column or a signed pair. The approximate
    // support only proposes a solution. Exact cross products against
    // every original row certify the ratio and all proposed zeros.
    const auto proportional_rhs = [&](col_t col) {
        index_t k = 0, other = n;
        for (index_t j = 1; j < n; ++j) {
            if (magnitude(rows(j).value) > magnitude(rows(k).value))
                k = j;
        }
        const auto peak = magnitude(rows(k).value);
        for (index_t j = 0; j < n; ++j) {
            if (j == k || magnitude(rows(j).value) <= float_roundoff * peak)
                continue;
            if (other != n || magnitude(rows(j).value) != peak)
                return false;
            other = j;
        }
        const auto src = variable(k);
        const bool minus =
            other != n && (rows(k).value < 0) != (rows(other).value < 0);
        double p = 0, q = 0;
        for (index_t i = 0; i < n; ++i) {
            double v = input(a(i, src));
            if (other != n) {
                const double w = input(a(i, variable(other)));
                // Align at most 28 places so the sum is exact in double.
                // Limit its significand to 24 bits before multiplication.
                if (v != 0 && w != 0 &&
                    (magnitude(v) < magnitude(w) * 0x1p-28 ||
                     magnitude(w) < magnitude(v) * 0x1p-28))
                    return false;
                v += minus ? -w : w;
                if (std::bit_cast<std::uint64_t>(v) & ((1u << 29) - 1))
                    return false;
            }
            const double b = input(rhs(i, col));
            if (q == 0) {
                if (v == 0 && b == 0)
                    continue;
                constexpr auto top = std::numeric_limits<float>::max();
                if (b == 0 || magnitude(b) > top * magnitude(v))
                    return false;
                p = b;
                q = v;
            } else if (p * v != q * b) {
                return false;
            }
        }
        if (q == 0)
            return false;
        for (index_t j = 0; j < n; ++j)
            rows(j).value = 0;
        rows(k).value = p / q;
        if (other != n)
            rows(other).value = minus ? -rows(k).value : rows(k).value;
        return true;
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
                const double v =
                    magnitude(input(a(rows(i).source, variable(i))));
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
            core_block.a[i][cap] = input(rhs(src, col));
            for (int j = 0; j < size; ++j) {
                core_block.a[i][j] = input(a(src, variable(ids[j])));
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
                        return j == count
                                   ? input(rhs(src, col))
                                   : -input(a(src, variable(first + j / 2)));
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
                const double pivot = input(a(src, variable(i)));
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
    const auto exact_residual = [&](index_t i, col_t col, const auto &value) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(residuals);
#endif
        const auto src = rows(i).source;
        const auto length = static_cast<std::size_t>(n);
        return retry_product<double>(
            length + 1,
            [&](auto j) {
                return j == length ? input(rhs(src, col))
                                   : -input(a(src, variable(j)));
            },
            [&](auto j) {
                return j == length ? 1. : static_cast<double>(value(j));
            },
            std::numeric_limits<double>::quiet_NaN());
    };
    // Only rounded float columns can use this check. Keep full integer
    // accumulation for all other exact_residual callers.
    const auto rounded_residual = [&](index_t i, col_t col) {
        const auto src = rows(i).source;
        const auto term = [&](index_t j) {
            return input(a(src, variable(j))) * rows(j).value;
        };
        const auto r = float_residual_if_exact(n, input(rhs(src, col)), term);
        if (r)
            return *r;
        return exact_residual(i, col, [&](index_t j) { return rows(j).value; });
    };
    // Start from the first nonzero residual. Earlier rows do not
    // require a second scan of the original equations.
    const auto small_correction = [&](col_t col, bool require_exact,
                                      index_t first, double residual) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(corrections);
#endif
        auto &delta = workspace();
        const auto value = [&](index_t j) { return rows(j).value; };
        for (index_t i = 0; i < first; ++i)
            delta(i).value = 0;
        delta(first).value = residual / rows(first).scale;
        for (index_t i = first + 1; i < n; ++i)
            delta(i).value = rounded_residual(i, col) / rows(i).scale;
        substitute(lu, delta);
        if (!require_exact) {
            index_t i = 0;
            while (i < n && magnitude(delta(i).value) <=
                                float_roundoff * magnitude(value(i)))
                ++i;
            if (i == n)
                return true;
        }
        // A large update can recover a representable solution. Commit
        // it only when all original equations hold exactly. Otherwise
        // leave the rounded column intact for the usual fallback.
        for (index_t i = 0; i < n; ++i) {
            const auto next = value(i) + delta(i).value;
            // Preserve a structural zero, including its sign. Every
            // original row must still pass the exact residual check.
            if (next == 0 && value(i) == 0) {
                delta(i).bound = value(i);
                continue;
            }
            if (!(magnitude(next) >= 0x1p-126 &&
                  magnitude(next) <= std::numeric_limits<float>::max()))
                return false;
            delta(i).bound = rounded_value(static_cast<double>(next));
        }
        const auto trial = [&](index_t i) { return delta(i).bound; };
        for (index_t i = 0; i < n; ++i)
            if (exact_residual(i, col, trial) != 0)
                return false;
        for (index_t i = 0; i < n; ++i)
            rows(i).value = trial(i);
        return true;
    };
    // LU growth can flag an exact column. Prove each equation before
    // allocating scratch for a correction.
    const auto correct_if_needed = [&](col_t col, bool require_exact) {
        for (index_t i = 0; i < n; ++i) {
            const auto r = rounded_residual(i, col);
            if (r != 0)
                return small_correction(col, require_exact, i, r);
        }
        return true;
    };
    constexpr int cap = small_float_system::capacity;
    const auto small_block = [&](col_t col, int size, const index_t *ids) {
        small_float_system system{};
        system.a[1][1] = system.a[2][2] = 1;
        for (int i = 0; i < size; ++i) {
            const auto r = rows(ids[i]).source;
            system.a[i][cap] = input(rhs(r, col));
            for (int j = 0; j < size; ++j) {
                system.a[i][j] = input(a(r, variable(ids[j])));
            }
        }
        double values[cap]{};
        if (!system.solve(size, values))
            return false;
        for (int k = 0; k < size; ++k)
            rows(ids[k]).value = values[k];
        return true;
    };
    std::optional<retry_data> retry;
    std::size_t pending = 0;
    // A tile can contain both full retries and columns where only a
    // disconnected block with mixed coefficients needs another solve.
    unsigned mixed_only = 0;
    static_assert(tile <= std::numeric_limits<unsigned>::digits);
    const auto order = static_cast<std::size_t>(n);
    const auto solve_blocks = [&](col_t col) {
        if (n <= cap) {
            const index_t ids[cap]{0, 1, 2, 3};
            return small_block(col, static_cast<int>(n), ids);
        }
        if (!retry)
            retry.emplace();
        // Allocate for the tile before recording any columns. A growing
        // buffer must not invalidate an earlier column in this tile.
        auto *v = retry->values.get(order * std::min<std::size_t>(count, tile));
        for (index_t i = 0; i < n; ++i)
            v[pending * order + i] =
                std::bit_cast<std::uint32_t>(store_float_result(rows(i).value));
        retry->columns[pending++] = col;
        return true;
    };
    const auto partition = [&] {
        if (!retry)
            retry.emplace();
        auto &batch = *retry;
        // Discover independent pivot pairs once, only on a retry. A
        // sorted list lets each block use the original triangular factors
        // without copying them or assuming contiguous input rows.
        auto *members = batch.partition.get(2 * order);
        auto *lengths = members + order;
        if (!batch.partitioned) {
            auto &trial = workspace();
            for (index_t i = 0; i < n; ++i)
                trial(i).bound = 0;
            index_t end = 0;
            for (index_t i = 0; i < n; ++i) {
                if (trial(i).bound != 0)
                    continue;
                const index_t start = end;
                members[end++] = i;
                trial(i).bound = 1;
                for (index_t k = start; k < end; ++k) {
                    const index_t u = members[k];
                    for (index_t j = 0; j < n; ++j) {
                        if (trial(j).bound == 0 && (coefficient(u, j) != 0 ||
                                                    coefficient(j, u) != 0)) {
                            members[end++] = j;
                            trial(j).bound = 1;
                        }
                    }
                }
                lengths[start] = end - start;
                if (end - start > 1)
                    lengths[start + 1] = 0;
                if (end == n && start == 0) {
                    for (index_t j = 0; j < n; ++j)
                        members[j] = j;
                } else {
                    std::sort(members + start, members + end);
                }
            }
            batch.partitioned = true;
        }
        return members;
    };
    // Check the bound locally to exclude amplification in a different
    // block. Allow twofold headroom as in the signed probe screening.
    const auto amplified = [&](const index_t *ids, index_t size) {
        auto &trial = workspace();
        constexpr auto floor =
            float_roundoff * float_roundoff / limits::epsilon();
        const auto limit = floor / (2 * growth_peak);
        return absolute_peak(
                   size, limit, [&](index_t i) { return ids[i]; },
                   [&](index_t i) -> auto & { return trial(i).value; }) > limit;
    };
    // Use the second length slot in non-singleton blocks for flags
    // shared by all columns and tiles. Mixing depends on A alone.
    // Checking it during a flush must not touch the active trial rows.
    enum : index_t { uniform = 1, spread = 2, bounded = 4, high = 8 };
    const auto block_mixed = [&](index_t &flags, const index_t *ids,
                                 index_t size) {
        if (flags & (uniform | spread))
            return bool(flags & spread);
        for (index_t i = 0; i < size; ++i) {
            work_t lo = limits::max(), hi = 0;
            for (index_t j = 0; j < size; ++j) {
                const work_t mag =
                    magnitude(input(a(rows(ids[i]).source, variable(ids[j]))));
                if (mag == 0)
                    continue;
                lo = std::min(lo, mag);
                hi = std::max(hi, mag);
            }
            if (lo <= float_roundoff * hi) {
                flags |= spread;
                return true;
            }
        }
        flags |= uniform;
        return false;
    };
    // Once the zero rows are proven closed, localize the remaining
    // warnings. Do not let a disconnected homogeneous block force a
    // correction of the other components.
    const auto active_components = [&](col_t col, bool mixed, bool warned,
                                       work_t cutoff) {
        if (n <= cap || growth)
            return false;
        auto *members = partition();
        auto *lengths = members + order;
        if (lengths[0] == n)
            return false;
        bool correct_uniform = false;
        for (index_t start = 0; start < n; start += lengths[start]) {
            const index_t size = lengths[start];
            if (size == 1)
                continue;
            const auto *ids = members + start;
            bool active = false, risk = false;
            for (index_t k = 0; k < size; ++k) {
                const auto mag = magnitude(rows(ids[k]).value);
                active |= mag != 0;
                risk |= mag != 0 && mag <= cutoff;
            }
            if (!active)
                continue;
            auto &flags = lengths[start + 1];
            if (warned && risk && !(flags & (bounded | high)))
                flags |= amplified(ids, size) ? high : bounded;
            const bool spread_here = mixed && block_mixed(flags, ids, size);
            if (spread_here || (warned && risk && (flags & high))) {
                for (index_t k = 0; k < size; ++k) {
                    if (rounded_residual(ids[k], col) == 0)
                        continue;
                    if (!mixed || spread_here)
                        return false;
                    correct_uniform = true;
                    break;
                }
            }
        }
        // Every active mixed equation holds exactly. A warning in a
        // disjoint uniform block still needs its usual correction, but
        // does not require eliminating all blocks together.
        return !correct_uniform || correct_if_needed(col, false);
    };
    const auto flush = [&]() {
        auto &batch = *retry;
        auto *v = batch.values.get(order * std::min<std::size_t>(count, tile));
        const auto value = [&](std::size_t c, index_t i) {
            return widen_float_result(std::bit_cast<float>(v[c * order + i]));
        };
        auto &trial = workspace();
        auto *members = partition();
        auto *lengths = members + order;
        for (index_t i = 0; i < n; ++i)
            trial(i) = {inactive, 0};
        // Original binary32 coefficients in pivot order. The right-hand
        // sides may have different exponents and need not be adjacent.
        const auto exact_block = [&](const index_t *ids, std::size_t size,
                                     const auto &cols, std::size_t width) {
            if (size > std::numeric_limits<std::size_t>::max() / (size + width))
                return false;
            auto *data = batch.matrix.get(size * (size + width));
            std::size_t k = 0;
            for (std::size_t i = 0; i < size; ++i) {
                const auto r = rows(ids[i]).source;
                for (std::size_t j = 0; j < size; ++j)
                    data[k++] = std::bit_cast<std::uint32_t>(
                        to_float(a(r, variable(ids[j]))));
                for (std::size_t h = 0; h < width; ++h) {
                    const auto col = batch.columns[cols[h]];
                    data[k++] =
                        std::bit_cast<std::uint32_t>(to_float(rhs(r, col)));
                }
            }
            if (!exact::solve(data, size, width, batch.scratch))
                return false;
            k = 0;
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t h = 0; h < width; ++h)
                    v[cols[h] * order + ids[i]] = data[k++];
            return true;
        };
        for (index_t start = 0; start < n; start += lengths[start]) {
            const index_t size = lengths[start];
            const auto *ids = members + start;
            for (index_t j = 0; j < size; ++j)
                trial(ids[j]) = {};
            const bool independent =
                mixed_only && size > 1 &&
                !block_mixed(lengths[start + 1], ids, size);
            std::size_t cols[tile]{}, width = 0;
            for (std::size_t c = 0; c < pending; ++c) {
                if (independent && (mixed_only & (1u << c)))
                    continue;
                const auto col = batch.columns[c];
                if (size <= cap) {
                    if (!small_block(col, static_cast<int>(size), ids))
                        return false;
                } else {
                    const auto candidate = [&](index_t j) {
                        return value(c, j);
                    };
                    index_t j = 0;
                    while (j < size &&
                           exact_residual(ids[j], col, candidate) == 0)
                        ++j;
                    if (j == size)
                        continue;
                    // A sensitive neighbour does not imply this block
                    // needs exact elimination. Check its own rounding
                    // intervals against the original equations first.
                    if (size < n) {
                        const auto local = [&](index_t k) -> auto & {
                            return rows(ids[k]);
                        };
                        auto work = [&](index_t k) -> auto & {
                            return trial(ids[k]);
                        };
                        if (certify_float_tail<true>(
                                component_lu{lu, ids, size}, local, work,
                                [&](index_t r, index_t k) {
                                    return input(
                                        a(local(r).source, variable(ids[k])));
                                },
                                [&](index_t r) {
                                    return input(rhs(local(r).source, col));
                                })) {
                            for (index_t k = 0; k < size; ++k)
                                v[c * order + ids[k]] =
                                    std::bit_cast<std::uint32_t>(
                                        store_float_result(work(k).bound));
                            continue;
                        }
                    }
                    // Keep the linear-storage shortcut for singleton chains.
                    if (singletons != 0 || size < n)
                        for (index_t k = 0; k < size; ++k)
                            trial(ids[k]) = {};
                    const auto ok = scaled_chain(col, trial);
                    if (!ok) {
                        cols[width++] = c;
                        continue;
                    }
                    if (!*ok)
                        return false;
                }
                for (index_t j = 0; j < size; ++j)
                    v[c * order + ids[j]] = std::bit_cast<std::uint32_t>(
                        store_float_result(rows(ids[j]).value));
            }
            if (width && !exact_block(ids, size, cols, width))
                return false;
            for (index_t j = 0; j < size; ++j)
                trial(ids[j]).value = inactive;
        }
        for (std::size_t c = 0; c < pending; ++c)
            for (index_t i = 0; i < n; ++i)
                store(variable(i), batch.columns[c], value(c, i));
        pending = 0;
        mixed_only = 0;
        return true;
    };
    const auto tol = (2.L * n + 1) * std::numeric_limits<Calc>::epsilon();
    // A rank certificate alone does not select the most accurate solution.
    // On sensitive systems form b - A*x with one final rounding, including
    // the RHS in the same exact dot product. Keep the best iterate even
    // when rounding temporarily increases the residual. Reuse the correction
    // buffer for the trial solution and its update, one column at a time.
    const auto refine_sensitive = [&](col_t col) {
        // A cancelled component can be hundreds of exponents smaller
        // than its first estimate. Allow enough steps to recover two
        // binary64 exponent ranges at nearly a significand per step.
        // Exact or unchanged iterates still terminate immediately.
        constexpr int max_corrections = std::same_as<Calc, double> ? 48 : 16;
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
                    long double bound = magnitude(scaled_rhs(
                        static_cast<long double>(input(rhs(src, col))), scale,
                        down));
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
                        // cancellation noise.
                        // Measure a binary64 correction in the current
                        // units. An obsolete, much larger estimate can
                        // make a still-incorrect sign look converged.
                        auto base = magnitude(trial(j).bound);
                        if constexpr (std::same_as<Calc, float>)
                            base = std::max<long double>(
                                base, magnitude(rows(j).value));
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
                // Refinement can add zero to a subnormal trial on
                // platforms with binary64 long double.
                const auto v = core::detail::fp_sum(t.bound, t.value);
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
            if (!changed)
                return;
        }
    };
    const auto verify = [&](col_t col, long double shrink,
                            bool allow_correction = true) {
        const auto residual = [&](index_t i) {
            const long double b = input(rhs(rows(i).source, col));
            const long double scale = rows(i).scale;
            if constexpr (std::same_as<Calc, float>) {
                // Binary32 products fit exactly in double. Accumulate
                // before scaling, without one division per coefficient.
                double r = b, bound = magnitude(b);
                for (index_t j = 0; j < n; ++j) {
                    const auto aij = input(a(rows(i).source, variable(j)));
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
            if (!allow_correction)
                return false;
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
                            if (pass == n ||
                                input(rhs(rows(j).source, col)) != 0) {
                                continue;
                            }
                            for (index_t k = 0; k < n; ++k) {
                                if (coefficient(j, k) != 0) {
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
                    const auto next = rounded_value(v);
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
        bool small_rhs = lift != nullptr;
        const auto needs_scale = [&](index_t i) {
            const auto scale = rows(i).scale;
            return scale < room &&
                   magnitude(rows(i).value) > (limits::max() / room) * scale;
        };
        for (index_t i = 0; i < n; ++i) {
            const work_t b = input(rhs(rows(i).source, col));
            if (retry_input(b))
                return std::nullopt;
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
                if (!small_rhs && b != 0) {
                    // A normal equilibrated RHS can still lose a product,
                    // difference or quotient in substitution. Detect this
                    // before choosing between widening and a binary lift.
                    const auto scale = rows(i).scale;
                    constexpr auto low = limits::min() * 0x1p64;
                    small_rhs =
                        (scale > 1 && magnitude(b) < limits::min() * scale) ||
                        (magnitude(b) <= low * std::max(1., scale) &&
                         (!can_widen || core::detail::protect_subnormals()));
                }
            }
        }
        // Without a wider exponent range, one RHS can require both a
        // downward shift and a lift in disconnected LU blocks. Propagate
        // each constraint through the block before changing any values.
        constexpr bool local = !can_widen && std::same_as<work_t, Calc>;
        bool lift_all = false, lift_blocks = false;
        if constexpr (local) {
            // A negative mark is pending. Reuse correction storage until
            // substitution has restored the original units.
            const auto spread = [&](work_t from, work_t to, bool directed) {
                auto &marks = workspace();
                for (;;) {
                    index_t i = 0;
                    while (i < n && marks(i).bound >= 0)
                        ++i;
                    if (i == n)
                        break;
                    marks(i).bound = to;
                    for (index_t j = 0; j < n; ++j) {
                        if (marks(j).bound == from &&
                            (lu(j, i) != 0 || (!directed && lu(i, j) != 0)))
                            marks(j).bound = -1;
                    }
                }
            };
            if (down != 1) {
                auto &marks = workspace();
                for (index_t i = 0; i < n; ++i)
                    marks(i).bound = needs_scale(i) ? -1 : 1;
                // In mixed columns a large dependent must not shrink
                // the tiny inputs it consumes. Scale downstream only.
                spread(1, down, small_rhs);
                if constexpr (binary64) {
                    if (small_rhs) {
                        // A connected block with both extreme scales cannot
                        // use a common downshift. Try its original units.
                        for (index_t i = 0; i < n; ++i) {
                            const auto v = magnitude(rows(i).value);
                            if (marks(i).bound == down && v != 0 &&
                                v < (limits::min() / down) * rows(i).scale)
                                marks(i).bound = -1;
                        }
                        spread(down, 1, false);
                    }
                }
            }
            if constexpr (binary64) {
                if (small_rhs) {
                    // Keep the equilibrated entries bounded by one.
                    // Raw entries above one can still be lifted safely
                    // when the row divisor is large enough.
                    const auto bounded = [&](index_t i) {
                        return magnitude(rows(i).value) <=
                               std::min(limits::max() * 0x1p-64, rows(i).scale);
                    };
                    lift_all = down == 1;
                    for (index_t i = 0; i < n && lift_all; ++i)
                        lift_all = bounded(i);
                    if (!lift_all) {
                        auto &marks = workspace();
                        for (index_t i = 0; i < n; ++i) {
                            if (down == 1 || marks(i).bound == 1)
                                marks(i).bound = bounded(i) ? 0x1p64 : -1;
                        }
                        spread(0x1p64, 1, true);
                        lift_blocks = true;
                    }
                    for (index_t i = 0; i < n; ++i) {
                        if (lift_all || workspace()(i).bound > 1)
                            rows(i).value *= 0x1p64;
                    }
                }
            }
        }
        const auto solve_one = [&]<typename T>(auto &values, T factor) {
            constexpr bool wide_rhs = !std::same_as<T, work_t>;
            const auto factor_for = [&](index_t i) -> T {
                if constexpr (local) {
                    if (factor != 1) {
                        const auto shift = static_cast<T>(workspace()(i).bound);
                        return std::min(T{1}, shift);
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
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_blocks && shrink == 1) {
                        values(i).value = mixed_divide(b, scale);
                        continue;
                    }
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
            bool lost = [&] {
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_blocks) {
                        return substitute_mixed(lu, values, workspace());
                    }
                }
                return substitute<wide_rhs, watch>(lu, values);
            }();
            const bool mixed_rhs = smallest <= float_roundoff * largest;
            bool mixed = mixed_rows != 0 || mixed_rhs;
            if constexpr (check && std::same_as<Calc, float> && !wide_rhs) {
                // A mixed RHS alone can leave a normal tail. Certify
                // against the original equations before rounding it.
                if (mixed && !growth && !sensitive && !tiny && n > cap &&
                    certify_mixed(col))
                    return true;
            }
            smallest = std::numeric_limits<T>::max();
            largest = 0;
            index_t zeros = 0;
            bool boundary = false;
            for (index_t i = 0; i < n; ++i) {
                auto v = values(i).value;
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_all || (lift_blocks && workspace()(i).bound > 1))
                        v = core::detail::scale_down_64(v);
                }
                const T shrink = factor_for(i);
                constexpr auto top = std::numeric_limits<Calc>::max();
                if (!core::is_finite_value(v)) {
                    // A finite input can overflow in substitution even
                    // when the exact solution fits. Use a finite sentinel
                    // and check the original block before accepting it.
                    if constexpr (check && binary64) {
                        rows(i).value = top;
                        boundary = true;
                        continue;
                    }
                    return false;
                }
                const T limit = top * shrink;
                if (magnitude(v) > limit) {
                    // LU can overshoot the true endpoint. Clamp only
                    // the trial and decide from the original equations.
                    if constexpr (check && (binary64 || !std::same_as<T, Calc>)) {
                        rows(i).value = v < 0 ? -top : top;
                        boundary = true;
                    } else {
                        return false;
                    }
                } else {
                    // Even division by one can flush a restored result.
                    const auto estimate = shrink == 1 ? v : v / shrink;
                    rows(i).value = rounded_value(estimate);
                    if constexpr (std::same_as<Calc, double>) {
                        const T mag = magnitude(rows(i).value);
                        zeros += mag == 0;
                        if (mag != 0)
                            smallest = std::min(smallest, mag);
                        largest = std::max(largest, mag);
                    }
                    if constexpr (std::same_as<Calc, float>) {
                        // Every component can round to zero at once. Such
                        // a column has no nonzero peak to trigger lost.
                        boundary |=
                            estimate != 0 && magnitude(estimate) <= 0x1p-126;
                        const T mag = magnitude(rows(i).value);
                        smallest = std::min(smallest, mag);
                        largest = std::max(largest, mag);
                    }
                }
            }
            if constexpr (check) {
                if constexpr (std::same_as<Calc, float>) {
                    const T cutoff = tail_cutoff(smallest, largest);
                    lost = largest != 0 && smallest <= cutoff;
                    constexpr auto top = std::numeric_limits<Calc>::max();
                    if (lost && proportional_rhs(col))
                        return true;
                    const bool normal = lost && n > cap && !sensitive &&
                                        !tiny && !boundary && smallest > 0 &&
                                        largest < top / 2;
                    if (normal && smallest > float_roundoff * largest) {
                        // A warning from discarded factors must not force
                        // exact elimination of an unrelated normal block.
                        // Keep the original complete-pivot checks when the
                        // inverse alone signals risk, and verify every row.
                        const bool require_exact =
                            growth && smallest <= cutoff_for(1) * largest;
                        if (correct_if_needed(col, require_exact))
                            return !growth || verify(col, factor);
                    }
                    if (normal && !growth) {
                        auto &trial = workspace();
                        if (certify_float_tail(
                                lu, rows, trial,
                                [&](index_t i, index_t j) {
                                    return input(
                                        a(rows(i).source, variable(j)));
                                },
                                [&](index_t i) {
                                    return input(rhs(rows(i).source, col));
                                })) {
                            for (index_t i = 0; i < n; ++i)
                                rows(i).value =
                                    static_cast<double>(trial(i).bound);
                            return true;
                        }
                    }
                    // A uniform RHS can leave tiny noise or cancel a true
                    // component to zero. Skip the zeros only when their
                    // paired pivot rows form a closed homogeneous subsystem.
                    const auto needs_blocks = [&] {
                        if (smallest != 0 || mixed_rhs)
                            return true;
                        // Match the normal-column test above. After complete
                        // pivoting keep the independent inverse warning.
                        const T floor =
                            (growth ? cutoff_for(1) : float_roundoff) * largest;
                        bool needs_correction = false;
                        index_t mixed_zeros{};
                        for (index_t i = 0; i < n; ++i) {
                            const auto v = magnitude(rows(i).value);
                            if (v != 0) {
                                if (v <= floor)
                                    return true;
                                needs_correction |= v <= cutoff;
                                continue;
                            }
                            const auto src = rows(i).source;
                            if (input(rhs(src, col)) != 0)
                                return true;
                            // Recount mixed rows while proving closure. A
                            // spread confined to this homogeneous subsystem
                            // cannot affect the nonzero solution.
                            double lo = limits::max(), hi = 0;
                            for (index_t j = 0; j < n; ++j) {
                                const bool active = rows(j).value != 0;
                                if (!active && mixed_zeros == mixed_rows)
                                    continue;
                                const auto mag =
                                    magnitude(input(a(src, variable(j))));
                                if (mag == 0)
                                    continue;
                                if (active)
                                    return true;
                                lo = std::min(lo, mag);
                                hi = std::max(hi, mag);
                            }
                            mixed_zeros += lo <= float_roundoff * hi;
                        }
                        const bool active_mixed = mixed_zeros != mixed_rows;
                        if ((active_mixed || needs_correction) &&
                            active_components(col, active_mixed,
                                              needs_correction, cutoff))
                            needs_correction = false;
                        else if (active_mixed) {
                            // A mixed block may have a non-representable
                            // solution. Preserve its full retry. Resolve
                            // warnings in independent uniform blocks just
                            // as for a normal column, then verify every
                            // equation without further refinement.
                            if (!growth && n > cap &&
                                (!needs_correction ||
                                 correct_if_needed(col, false)) &&
                                verify(col, factor, false))
                                mixed_only |= 1u << pending;
                            return true;
                        }
                        mixed = false;
                        // Every zero is structural. As for a normal
                        // column, retain verify() after complete pivoting.
                        if (needs_correction) {
                            if (n <= cap || !correct_if_needed(col, false))
                                return true;
                            lost = false;
                        }
                        return false;
                    };
                    // A small row residual need not bound a component
                    // hidden by cancellation, even after refinement. A
                    // sensitive column can also err inwards at max().
                    if (sensitive || tiny || boundary || largest == top ||
                        (largest >= top / 2 && (growth || lost)) ||
                        (lost && needs_blocks())) {
                        return solve_blocks(col);
                    }
                }
                if constexpr (std::same_as<Calc, double>) {
                    // Cancellation in factorization precedes both
                    // substitutions and can therefore evade their tests.
                    lost |= largest != 0 && smallest <= largest * 0x1p-20;
                    if (!lost && zeros && largest != 0)
                        lost = !structural_zeros(
                            n, zeros, [&](auto j) { return rows(j).value; },
                            [&](auto i) { return input(rhs(i, col)); },
                            [&](auto i, auto j) {
                                return input(a(i, variable(j)));
                            });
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
                if (!boundary &&
                    (sensitive || tiny || (lost && !growth && refine)))
                    refine_sensitive(col);
                if constexpr (binary64) {
                    constexpr auto high = std::numeric_limits<Calc>::max() / 2;
                    if (boundary || largest >= high ||
                        sensitive || tiny || growth || lost) {
                        // Use original unlifted bits and pivot coordinates.
                        const auto value = [&](index_t j) {
                            return core::detail::fp_cast<double>(rows(j).value);
                        };
                        const bool ok = resolve_double_tails(
                            n,
                            [&](index_t i, index_t j) {
                                return core::detail::fp_cast<double>(
                                    matrix(rows(i).source, variable(j)));
                            },
                            [&](index_t i) {
                                return core::detail::fp_cast<double>(
                                    right(rows(i).source, col));
                            },
                            value,
                            [&](index_t i) {
                                return exact_residual(i, col, value);
                            },
                            [&](index_t j, double v) {
                                rows(j).value = core::detail::fp_cast<work_t>(v);
                            });
                        if (!ok)
                            return false;
                    }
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
        const auto before = pending;
        if (!(can_widen && (down != 1 || small_rhs)
                  ? solve_one(workspace(), static_cast<long double>(down))
                  : solve_one(rows, down))) {
            return false;
        }
        if constexpr (std::same_as<Calc, float>) {
            if (before != pending) {
                if (pending == tile && !flush())
                    return false;
                continue;
            }
        }
        for (index_t i = 0; i < n; ++i)
            store(variable(i), col, rows(i).value);
    }
    if constexpr (std::same_as<Calc, float>)
        return !pending || flush();
    return true;
}

template <core::floating_c Calc, std::size_t RhsRows, core::mdspan_c A,
          core::mdspan_c X>
[[nodiscard]] constexpr bool accurate_solve_columns(const A &a, const X &x,
                                                    const auto &rhs) {
    using work_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const auto result = try_solve_columns<Calc, work_t, RhsRows>(a, x, rhs);
    if (!result.has_value()) {
        if constexpr (wider_solve_v<Calc>)
            return *try_solve_columns<Calc, long double, RhsRows>(a, x, rhs);
        else if constexpr (std::same_as<Calc, double>) {
            // Do not lift unrelated rows: their normal entries could
            // already be close to max(). This mask exists only on retry.
            using index_t = typename A::index_type;
            using col_t = typename X::index_type;
            const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
            auto lift = core::make_tensor<std::uint8_t>(
                core::extents<index_t, core::dyn>{a.extent(0)});
            const auto tiny = [](auto v) {
                return core::detail::subnormal(core::detail::fp_cast<Calc>(v));
            };
            for (index_t i = 0; i < a.extent(0); ++i) {
                bool shift = false;
                for (index_t j = 0; j < a.extent(0) && !shift; ++j)
                    shift = tiny(a(i, j));
                for (col_t j = 0; j < count && !shift; ++j)
                    shift = tiny(rhs(i, j));
                lift(i) = shift;
            }
            return try_solve_columns<Calc, work_t, RhsRows>(a, x, rhs,
                                                            lift.data())
                .value_or(false);
        }
    }
    return *result;
}

// Recognize independent equations before factoring or allocating scratch.
// Test stored bits so DAZ never hides an off-diagonal. A nonzero input
// that rounds to zero in the calculation dtype can take the general path.
constexpr bool diagonal_matrix(const auto &a) {
    using I = typename std::remove_cvref_t<decltype(a)>::index_type;
    for (I i = 0; i < a.extent(0); ++i)
        for (I j = 0; j < a.extent(1); ++j)
            if (i != j && core::detail::truth(a(i, j)))
                return false;
    return true;
}

// Solve adjacent right-hand sides together in a small fixed working
// set. The inner dimension can be vectorized independently of pivots.
// A conservative screen may decline a panel. The ordinary column pass
// then reuses the same LU and provides structural-zero and retry checks.
template <class Calc, std::size_t N, std::size_t K>
bool solve_panel(const auto &lu, const auto &rows, const auto &rhs,
                 const auto &input, const auto &a, const auto &x,
                 double cutoff) {
    constexpr double limit = 0x1p256;
    constexpr double epsilon = std::numeric_limits<Calc>::epsilon();
    using lane = std::array<double, K>;
    std::array<lane, N> values{};
    lane biggest{}, smallest{};
    smallest.fill(std::numeric_limits<double>::max());
    bool risk = false;
    for (std::size_t i = 0; i < N; ++i) {
        const auto &r = rows(i);
        for (std::size_t k = 0; k < K; ++k) {
            const double b = input(rhs(r.source, k));
            if (!core::is_finite_value(b) || core::detail::subnormal(b) ||
                (r.scale > 1 && std::abs(b) > limit / r.scale))
                return false;
            const double v = b * r.scale;
            values[i][k] = v;
            if (b != 0) {
                biggest[k] = std::max(biggest[k], std::abs(v));
                smallest[k] = std::min(smallest[k], std::abs(v));
            }
        }
    }
    for (std::size_t k = 0; k < K; ++k)
        if (biggest[k] > limit || smallest[k] < 1 / limit ||
            smallest[k] <= epsilon / 2 * biggest[k])
            return false;
    const auto update = [&](std::size_t i, std::size_t first, std::size_t end) {
        auto &v = values[i];
        lane peak{};
        for (std::size_t k = 0; k < K; ++k)
            peak[k] = std::abs(v[k]);
        for (std::size_t j = first; j < end; ++j) {
            const double factor = lu(i, j);
            for (std::size_t k = 0; k < K; ++k) {
                v[k] -= factor * values[j][k];
                risk |= v[k] == 0 && factor != 0 && values[j][k] != 0;
                peak[k] = std::max(peak[k], std::abs(v[k]));
            }
        }
        for (std::size_t k = 0; k < K; ++k)
            risk |= std::abs(v[k]) <= 0x1p-26 * peak[k] && peak[k] != 0;
    };
    for (std::size_t i = 0; i < N; ++i)
        update(i, 0, i);
    biggest.fill(0);
    smallest.fill(std::numeric_limits<double>::max());
    for (std::size_t i = N; i-- > 0;) {
        update(i, i + 1, N);
        for (std::size_t k = 0; k < K; ++k) {
            const double v = values[i][k] / lu(i, i);
            risk |= !core::is_finite_value(v);
            biggest[k] = std::max(biggest[k], std::abs(v));
            smallest[k] = std::min(smallest[k], std::abs(v));
            values[i][k] = v;
        }
    }
    using Limits = std::numeric_limits<Calc>;
    for (std::size_t k = 0; k < K; ++k)
        if (risk || biggest[k] >= Limits::max() || biggest[k] > limit * limit ||
            smallest[k] <
                std::max<double>(Limits::min(), 1 / (limit * limit)) ||
            smallest[k] <= cutoff * biggest[k])
            return false;
    // Leave ample margin for both accumulation error and narrowing
    // a normal result to float at the destination.
    for (std::size_t i = 0; i < N; ++i) {
        const auto &r = rows(i);
        lane error{}, scale{};
        for (std::size_t k = 0; k < K; ++k) {
            error[k] = input(rhs(r.source, k)) * r.scale;
            scale[k] = std::abs(error[k]);
        }
        for (std::size_t j = 0; j < N; ++j) {
            const double factor = input(a(r.source, j)) * r.scale;
            for (std::size_t k = 0; k < K; ++k) {
                const double term = factor * values[j][k];
                error[k] -= term;
                scale[k] += std::abs(term);
            }
        }
        for (std::size_t k = 0; k < K; ++k)
            risk |= std::abs(error[k]) > 2 * N * epsilon * scale[k];
    }
    if (risk)
        return false;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t k = 0; k < K; ++k)
            x(i, k) = static_cast<Calc>(values[i][k]);
    return true;
}

// FAST and the common BALANCED path share a pivoted LU and substitution.
// The working range keeps residual products normal even under FTZ. A failed
// screen is final for FAST. BALANCED retries with the adaptive solver.
template <core::floating_c Calc, std::size_t RhsRows, bool Balanced,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr bool bounded_solve_columns(const A &a, const X &x,
                                                   const auto &rhs) {
    using Work =
        std::conditional_t<Balanced && std::same_as<Calc, float>, double, Calc>;
    using Check = std::conditional_t<Balanced && std::same_as<Calc, double>,
                                     long double, Work>;
    using I = typename A::index_type;
    using J = typename X::index_type;
    struct Row {
        I source;
        Work scale, weight, value, estimate;
    };
    const auto shape = solve_workspace_extents<Work, RhsRows>(a, x);
    const I n = shape.extent(0);
    if (!n)
        return true;
    const J count = X::rank() == 1 ? J{1} : x.extent(1);
    const auto store = [&](I i, J col, Work v) {
        const auto result = core::detail::fp_cast<typename X::value_type>(v);
        if constexpr (X::rank() == 1)
            x(i) = result;
        else
            x(i, col) = result;
    };

    // Reserve at most a quarter of the exponent range for each coefficient
    // and RHS, and half for a solution. A residual term times epsilon stays
    // normal. Work in row units to allow large common equation scales.
    constexpr Work limit = std::same_as<Work, float> ? 0x1p32 : 0x1p256;
    const auto input = [](auto value) {
        if constexpr (std::same_as<Calc, float> && Balanced &&
                      std::same_as<decltype(value), double>)
            return widen_float_result(rounded_float(store_float_result(value)));
        else
            return core::detail::fp_cast<Work>(
                core::detail::fp_cast<Calc>(value));
    };
    using Limits = std::numeric_limits<Work>;
    if constexpr (Balanced) {
        if (diagonal_matrix(a)) {
            // The only arithmetic is one division, so each operand can
            // span nearly half the exponent range. Leave binary64
            // subnormal rounding to the adaptive diagonal kernel.
            constexpr Work edge = 0x1p480;
            for (I i = 0; i < n; ++i) {
                const Work d = input(a(i, i));
                if (!core::is_finite_value(d) || magnitude(d) < 1 / edge ||
                    magnitude(d) > edge)
                    return false;
                for (J col = 0; col < count; ++col) {
                    const Work b = input(rhs(i, col));
                    if (!core::is_finite_value(b) || magnitude(b) > edge ||
                        (core::detail::truth(b) && magnitude(b) < 1 / edge))
                        return false;
                    const Work v = b / d;
                    if constexpr (std::same_as<Calc, float>) {
                        if (magnitude(v) >= std::numeric_limits<Calc>::max())
                            return false;
                    }
                    store(i, col, input(v));
                }
            }
            return true;
        }
    }
    auto lu = core::make_tensor<Work>(shape);
    auto rows = core::make_tensor<Row>(core::slice_extents_from_left<1>(shape));
    Work norm{};
    [[maybe_unused]] bool mixed_scales = false;
    [[maybe_unused]] bool dense = true;
    for (I i = 0; i < n; ++i) {
        Work peak{}, least = Limits::max();
        for (I j = 0; j < n; ++j) {
            const Work v = input(a(i, j));
            if (!core::is_finite_value(v) || core::detail::subnormal(v))
                return false;
            lu(i, j) = v;
            peak = std::max(peak, magnitude(v));
            dense &= v != 0;
            if (v != 0)
                least = std::min(least, magnitude(v));
        }
        if (peak < Limits::min())
            return false;
        // Use an exact binary scale where available. Clamp at the top
        // binade to keep its reciprocal normal even with FTZ enabled.
        using Scale =
            std::conditional_t<std::same_as<Work, float>, double, Work>;
        const Work divisor = static_cast<Work>(row_scale(Scale(peak)));
        const Work scale = 1 / std::min(divisor, Work{1} / Limits::min());
        if (least * scale < 1 / limit)
            return false;
        if constexpr (Balanced) {
            // Retain the original equations for highly disparate coefficients.
            if (least <= peak * (std::numeric_limits<Calc>::epsilon() / 2))
                return false;
        } else if constexpr (std::same_as<Calc, double>) {
            // Two small factors can create an entire component below
            // roundoff in an otherwise ordinary equation.
            mixed_scales |= least <= peak * 0x1p-20;
        }
        rows(i) = {i, scale, 1, 0, 0};
        Work sum{};
        for (I j = 0; j < n; ++j) {
            lu(i, j) *= scale;
            sum += magnitude(lu(i, j));
        }
        norm = std::max(norm, sum);
    }
    const auto score = [&](I i, I j) { return magnitude(lu(i, j)); };
    factor_lu(lu, rows, score);
    // Screen in work precision. A zero RHS does not establish full rank.
    const Work threshold = n * std::numeric_limits<Work>::epsilon() * norm;
    for (I i = 0; i < n; ++i) {
        const auto d = score(i, i);
        if (!core::is_finite_value(d) || (d < 1 && d * d <= threshold))
            return false;
    }
    // A small residual can hide large component error. Track growth and
    // both triangular amplification estimates before narrowing to float.
    constexpr bool narrow = Balanced && std::same_as<Calc, float>;
    Work growth = 1, inverse{};
    if (excessive_growth<Balanced>(lu, rows, Work{4}, threshold, growth) ||
        needs_rank_check<narrow>(lu, rows, threshold, growth, inverse))
        return false;

    constexpr Work roundoff = std::numeric_limits<Calc>::epsilon() / 2;
    const Check tolerance = (Balanced ? 8 : 32) * Check(n) * roundoff;
    // U may already contain a rounded cancellation before either
    // substitution. In double, guard against losing more than 20
    // significand bits in a component, allowing for amplification.
    const Work cutoff = narrow
                            ? std::max(roundoff, Limits::epsilon() / roundoff *
                                                     inverse * growth)
                            : 0x1p-20 * std::max(Work{1}, inverse * growth);
#if !defined(__OPTIMIZE_SIZE__)
    if constexpr (Balanced && X::rank() == 2 && std::same_as<Work, double> &&
                  std::same_as<typename X::value_type, Calc>) {
        constexpr auto N = solve_order_v<RhsRows, A, X>;
        constexpr auto K = X::static_extent(1);
        // Bound scratch including temporary lanes. Sparse systems
        // often need the column pass to certify structural zeros.
        if constexpr (N >= 2 && N <= 16 && K >= 2 && K <= 16 &&
                      (N + 4) * K <= 2048 / sizeof(Work)) {
            if (dense &&
                solve_panel<Calc, N, K>(lu, rows, rhs, input, a, x, cutoff))
                return true;
        }
    }
#endif
    for (J col = 0; col < count; ++col) {
        Work biggest{}, smallest = Limits::max();
        for (I i = 0; i < n; ++i) {
            auto &r = rows(i);
            const Work b = input(rhs(r.source, col));
            if (!core::is_finite_value(b) || core::detail::subnormal(b) ||
                (r.scale > 1 && magnitude(b) > limit / r.scale))
                return false;
            r.value = b * r.scale;
            if (magnitude(r.value) > limit ||
                (b != 0 && magnitude(r.value) < 1 / limit))
                return false;
            if constexpr (Balanced) {
                if (b != 0) {
                    smallest = std::min(smallest, magnitude(r.value));
                    biggest = std::max(biggest, magnitude(r.value));
                }
            }
        }
        // An RHS term smaller than roundoff in a neighbouring equation
        // can be the entire solution after elimination. Keep these columns
        // and cancellations in either triangular solve on the adaptive path.
        if (Balanced && smallest <= roundoff * biggest)
            return false;
        if (substitute<false, Balanced>(lu, rows)) {
            // A column of A as RHS has an exact basis solution. Verify
            // every equation before dropping elimination noise.
            I k = 0;
            for (I i = 1; i < n; ++i)
                if (magnitude(rows(i).value) > magnitude(rows(k).value))
                    k = i;
            const Work sign = rows(k).value < 0 ? -1 : 1;
            for (I i = 0; i < n; ++i)
                if (input(rhs(i, col)) != sign * input(a(i, k)))
                    return false;
            for (I i = 0; i < n; ++i)
                store(i, col, i == k ? sign : Work{0});
            continue;
        }
        // Check the rounded result in the original equations. Reuse the RHS
        // workspace for at most one correction, still in pivot order.
        for (int pass = 0;; ++pass) {
            Work low = Limits::max(), high{};
            I zeros = 0;
            for (I i = 0; i < n; ++i) {
                auto &r = rows(i);
                const Work v = pass ? r.estimate + r.value : r.value;
                // An apparent endpoint may mask an out-of-range solution.
                // A disappearing component can be hidden in a row residual.
                // Leave subnormal rounding to the adaptive path.
                constexpr Work bound = limit * limit;
                if (!core::is_finite_value(v) ||
                    magnitude(v) >= std::numeric_limits<Calc>::max() ||
                    magnitude(v) > bound ||
                    (core::detail::truth(v) && magnitude(v) < 1 / bound))
                    return false;
                if constexpr (Balanced || std::same_as<Calc, double>) {
                    zeros += v == 0;
                    if (v != 0)
                        low = std::min(low, magnitude(v));
                    high = std::max(high, magnitude(v));
                }
                r.estimate = input(v);
            }
            if constexpr (Balanced) {
                if ((high == 0 && biggest != 0) ||
                    (high != 0 && (low <= high * cutoff ||
                                   low < std::numeric_limits<Calc>::min())))
                    return false;
            } else if constexpr (std::same_as<Calc, double>) {
                // FAST cannot refine a binary64 component hidden in the
                // rounding error of its neighbours. Decline the column.
                if (mixed_scales && low <= 0x1p-26 * high)
                    return false;
            }
            if ((Balanced || mixed_scales) && zeros && high != 0 &&
                !structural_zeros(
                    n, zeros, [&](I j) { return rows(j).estimate; },
                    [&](I i) { return input(rhs(i, col)); },
                    [&](I i, I j) { return input(a(i, j)); }))
                return false;
            const auto residual = [&]<typename T, bool Screen = false>() {
                bool ok = true;
                for (I i = 0; i < n; ++i) {
                    auto &r = rows(i);
                    T error = input(rhs(r.source, col)) * r.scale;
                    T scale = magnitude(error);
                    for (I j = 0; j < n; ++j) {
                        const Work coeff = input(a(r.source, j)) * r.scale;
                        const T term = T(coeff) * rows(j).estimate;
                        error -= term;
                        scale += magnitude(term);
                    }
                    constexpr int divisor = Screen ? 2 : 1;
                    ok &= magnitude(error) <= T(tolerance / divisor) * scale;
                    if constexpr (Balanced && !Screen)
                        r.value = static_cast<Work>(error);
                }
                return ok;
            };
            if constexpr (Balanced && std::same_as<Calc, double> &&
                          std::numeric_limits<Check>::digits > Limits::digits) {
                // Each scaled term is normal or zero. Reserve half of the
                // 4*n*epsilon budget for n additions and one product on
                // the longest path. Only an uncertain column needs the
                // extended residual and an optional correction.
                if (!pass && residual.template operator()<Work, true>())
                    break;
            }
            if (residual.template operator()<Check>())
                break;
            if (!Balanced || pass) {
                if constexpr (std::same_as<Calc, float>) {
                    // A homogeneous row can reveal rounding noise in
                    // coordinates that are exactly zero. Certify a proposed
                    // one-column solution in O(n) before clearing any noise.
                    // Each product of two binary32 values is exact in double.
                    I k = 0;
                    for (I j = 1; j < n; ++j)
                        if (magnitude(rows(j).estimate) >
                            magnitude(rows(k).estimate))
                            k = j;
                    const double value = rows(k).estimate;
                    for (I i = 0; i < n; ++i)
                        if (value * input(a(i, k)) != input(rhs(i, col)))
                            return false;
                    for (I j = 0; j < n; ++j)
                        if (j != k)
                            rows(j).estimate = 0;
                    break;
                }
                return false;
            }
            substitute(lu, rows);
        }
        for (I i = 0; i < n; ++i)
            store(i, col, rows(i).estimate);
    }
    return true;
}

template <core::floating_c Calc, std::size_t RhsRows,
          core::Accuracy Accuracy = core::Policy<>::accuracy, core::mdspan_c A,
          core::mdspan_c X>
[[nodiscard]] constexpr bool solve_columns(const A &a, const X &x,
                                           const auto &rhs) {
    if constexpr (Accuracy == core::Accuracy::FAST) {
        return bounded_solve_columns<Calc, RhsRows, false>(a, x, rhs);
    } else {
        if constexpr (Accuracy == core::Accuracy::BALANCED &&
                      core::detail::direct_view<X>) {
            // Reuse the adaptive diagonal kernel for a singleton. During
            // constant evaluation avoid paying for two factorizations.
            // Multi-RHS retries can replace earlier columns. Alias staging
            // has already protected all input values, and only direct,
            // nonvolatile output permits replacing a provisional result.
            if (!std::is_constant_evaluated() && a.extent(0) > 1 &&
                bounded_solve_columns<Calc, RhsRows, true>(a, x, rhs))
                return true;
        }
        return accurate_solve_columns<Calc, RhsRows>(a, x, rhs);
    }
}

} // namespace mdtensor::linalg::detail
