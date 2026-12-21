/**
 * @file
 * @brief Range generation utilities for mdtensor (arange).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "../core/base/checked_cast.hpp"
#include "detail/arguments.hpp"
#include "detail/sequence.hpp"
#include "empty.hpp"

namespace mdtensor {
namespace detail {

[[nodiscard]] constexpr std::uintmax_t
arange_magnitude(core::integral_c auto x) {
    const auto bits = static_cast<std::uintmax_t>(x);
    return core::cmp_less(x, 0) ? std::uintmax_t{0} - bits : bits;
}

// Only the first two samples are converted from the input values. Later
// integer terms use modular arithmetic in the destination dtype.
template <typename I>
constexpr void check_arange_seeds(std::size_t count, const auto &start,
                                  const auto &step) {
    if (count == 0)
        return;
    constexpr auto lo = std::numeric_limits<I>::lowest();
    constexpr auto hi = std::numeric_limits<I>::max();
    if (core::cmp_less(start, lo) || core::cmp_less(hi, start))
        throw std::invalid_argument("arange first sample outside dtype");

    if constexpr (core::integral_c<decltype(step)>) {
        if (count > 1) {
            // The distance to either limit fits in uintmax_t, even across
            // zero. Form that distance instead of an overflowing sum.
            const auto x = static_cast<std::uintmax_t>(start);
            const auto room = core::cmp_less(step, 0)
                                  ? x - static_cast<std::uintmax_t>(lo)
                                  : static_cast<std::uintmax_t>(hi) - x;
            if (arange_magnitude(step) > room)
                throw std::invalid_argument(
                    "arange second sample outside dtype");
        }
    }
}

// NumPy with Python integers rounds the exact quotient to binary64 before
// taking its ceiling. Keep the remainder to avoid rounding either operand.
[[nodiscard]] constexpr std::size_t
arange_integer_length(std::uintmax_t whole, std::uintmax_t rem,
                      std::uintmax_t divisor, bool negative) {
    if (whole == 0) {
        return !negative && rem != 0 ? 1 : 0;
    }

    constexpr int precision = 53; // binary64 significand bits
    const int bits = std::bit_width(whole);
    const int shift = bits > precision ? bits - precision : 0;
    auto units = whole >> shift;

    if (bits < precision) {
        // Integers here have an even significand. A fraction up to half
        // the spacing rounds back to the integer, including an exact tie.
        const auto cutoff = divisor >> (precision + 1 - bits);
        // For a negative quotient, ceil(-x) = -floor(x).
        units += negative ? divisor - rem <= cutoff : rem > cutoff;

    } else if (bits == precision) {
        // Adjacent binary64 values are one integer apart. Round ties to even.
        units +=
            rem > divisor - rem || (rem == divisor - rem && (units & 1) != 0);

    } else {
        // The spacing is now 2^shift. A nonzero remainder breaks a tie.
        const auto half = std::uintmax_t{1} << (shift - 1);
        const auto low = whole % (half * 2);
        units += low > half || (low == half && (rem != 0 || (units & 1) != 0));
    }

    // NumPy checks the signed index range before clamping negative lengths.
    constexpr auto limit =
        static_cast<std::uintmax_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (units > ((limit + negative) >> shift)) {
        throw std::invalid_argument("arange length too large");
    }
    return negative ? 0 : static_cast<std::size_t>(units << shift);
}

// Adding two magnitudes may require one bit more than uintmax_t.
// Keep the carry and round the entire sum once, including half-ulp ties.
template <std::floating_point T>
[[nodiscard]] constexpr T arange_magnitude_sum(std::uintmax_t a,
                                               std::uintmax_t b) {
    const auto low = a + b;
    if (low >= a) {
        return static_cast<T>(low);
    }

    constexpr int width = std::numeric_limits<std::uintmax_t>::digits;
    constexpr int precision = std::numeric_limits<T>::digits;
    if constexpr (precision > width) {
        return static_cast<T>(a) + static_cast<T>(b);
    } else {
        constexpr auto leading = std::uintmax_t{1} << (precision - 1);
        constexpr auto spacing = std::uintmax_t{1} << (width + 1 - precision);
        auto units = leading + low / spacing;
        const auto rem = low % spacing;
        units += rem > spacing / 2 || (rem == spacing / 2 && (units & 1) != 0);
        return static_cast<T>(units) * static_cast<T>(spacing);
    }
}

// Combine the integer magnitudes before converting. Even long double
// may round a 65-bit seed onto the wrong side of a float or double tie.
template <std::floating_point T>
[[nodiscard]] constexpr T arange_integer_sum(core::integral_c auto lhs,
                                             core::integral_c auto rhs,
                                             bool subtract = false) {
    const auto a = arange_magnitude(lhs);
    const auto b = arange_magnitude(rhs);
    const bool neg_a = core::cmp_less(lhs, 0);
    const bool neg_b = core::cmp_less(rhs, 0) != subtract;
    if (neg_a == neg_b) {
        const T sum = arange_magnitude_sum<T>(a, b);
        return neg_a ? -sum : sum;
    }
    const T difference = static_cast<T>(a > b ? a - b : b - a);
    return (neg_a ? a > b : b > a) ? -difference : difference;
}

// For an integer pair, subtract before converting. Neighbouring integers
// can become indistinguishable even when the resulting range has one item.
template <typename T, typename A, typename B>
[[nodiscard]] constexpr T arange_delta(A start, B stop) {
    if constexpr (core::integral_c<A> && core::integral_c<B>) {
        return arange_integer_sum<T>(stop, start, true);
    } else {
        // NumPy subtracts the typed endpoints before it divides by step.
        // A wider step must not change the rounding of a float32 difference.
        using delta_t = core::promote_type_t<A, B>;
        const auto a = core::detail::fp_cast<delta_t>(start);
        const auto b = core::detail::fp_cast<delta_t>(stop);
        return core::detail::fp_cast<T>(core::detail::fp_sum(b, -a));
    }
}

// Count the half-open progression before applying the destination dtype.
template <typename A, typename B, typename S>
[[nodiscard]] constexpr std::size_t arange_length(A start, B stop, S step) {
    if (!core::detail::truth(step)) {
        throw std::invalid_argument("arange step must be nonzero");
    }

    if constexpr (core::integral_c<A> && core::integral_c<B> &&
                  core::integral_c<S>) {
        const bool negative = core::cmp_less(step, 0)
                                  ? core::cmp_less(start, stop)
                                  : core::cmp_less(stop, start);

        // Crossing zero can require one more bit than uintmax_t. Divide
        // the magnitudes separately and combine their remainders exactly.
        const auto a = arange_magnitude(start);
        const auto b = arange_magnitude(stop);
        const auto d = arange_magnitude(step);
        const bool split = core::cmp_less(start, 0) != core::cmp_less(stop, 0);
        const auto x = split ? a : (a > b ? a - b : b - a);
        const auto y = split ? b : 0;

        const auto r = x % d;
        const auto t = y % d;
        const bool carry = r >= d - t;
        const auto rem = carry ? r - (d - t) : r + t;
        const auto qx = x / d;
        const auto qy = y / d;
        if (qx > std::numeric_limits<std::uintmax_t>::max() - qy - carry) {
            throw std::invalid_argument("arange length too large");
        }

        return arange_integer_length(qx + qy + carry, rem, d, negative);

    } else {
        // Subtraction and division are two separate promotions. For
        // example, uint16 - int16 yields int32 before a float32 step.
        using T = core::promote_type_t<core::promote_type_t<A, B>, S>;
        using index_limits = std::numeric_limits<std::ptrdiff_t>;
        constexpr auto lower = static_cast<T>(index_limits::min());
        constexpr auto upper = static_cast<T>(index_limits::max());

        const T stride = core::detail::fp_cast<T>(step);
        if (!core::is_finite_value(stride)) {
            throw std::invalid_argument("arange step must be finite");
        }

        T delta = arange_delta<T>(start, stop);
        T divisor = stride;
        if constexpr (core::detail::binary_float<T>) {
            // A tiny distance can still select the first sample. Compare
            // stored magnitudes before dividing in a DAZ environment.
            using namespace core::detail;
            if (fp_magnitude(delta) <= fp_magnitude(stride))
                return truth(delta) &&
                       fp_negative(delta) == fp_negative(stride);
            if (subnormal(stride)) {
                // A larger numerator would exceed the signed length limit.
                constexpr T limit = std::numeric_limits<T>::min() * T{0x1p64};
                if (fp_magnitude(delta) >= fp_magnitude(limit))
                    throw std::invalid_argument("invalid arange length");
                delta = scale_up_64(delta);
                divisor = scale_up_64(stride);
            }
        }
        // Keep a long double quotient through the ceiling. Narrowing to
        // binary64 as in NumPy 2.3.5 can discard a final in-range sample.
        // A rounded reciprocal can also change the ceiling by one.
        const T n = [&] {
            if (std::is_constant_evaluated()) {
                return delta / divisor;
            }
            const volatile T rounded = divisor;
            return delta / rounded;
        }();

        // Check ceil(n) before conversion. The cast of max() may round up
        // to -lower, while a value just below lower can still ceil to it.
        if (!core::is_finite_value(n) || n >= -lower || n > upper ||
            (n < lower && n <= lower - 1)) {
            throw std::invalid_argument("invalid arange length");
        }

        if (n <= 0) {
            // A positive nonzero quotient may have underflowed to zero.
            const bool forward =
                core::cmp_less(delta, T{0}) == core::cmp_less(step, 0);
            return n == 0 && core::detail::truth(delta) && forward ? 1 : 0;
        }

        const auto whole = static_cast<std::size_t>(n);
        return whole + (n > static_cast<T>(whole));
    }
}

// Template deduction treats a braced argument (e.g. {1}) like an omitted
// argument. Keep such calls on their original, explicitly typed int path.
struct arange_default_step {
    constexpr arange_default_step(int step = 0) : value(step) {}
    int value;
    bool omitted = false;
};

template <typename Step> constexpr auto arange_unit() {
    auto unit = Step{1};
    if constexpr (std::same_as<Step, arange_default_step>)
        unit.omitted = true;
    return unit;
}

} // namespace detail

template <typename dtype = void, core::extents_c exts_t,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(exts_t &&exts, start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    static_assert(std::remove_cvref_t<exts_t>::rank() == 1,
                  "arange only supports rank-1 extents");

    using calc_t = core::calc_type_t<dtype, start_t, step_t>;

    // Validate a supplied shape first. For owned results reject invalid
    // integer seeds before allocating a potentially large range.
    const auto check_seeds = [&](const auto &shape) {
        if constexpr (core::integral_c<dtype> && !core::bool_c<dtype> &&
                      core::integral_c<start_t>)
            detail::check_arange_seeds<calc_t>(shape.extent(0), start, step);
    };
    if constexpr (core::nullopt_t_c<out_t>)
        check_seeds(exts);

    auto out_md = core::resolve_output<calc_t>(
        core::forward_output<out_t>(out), std::forward<decltype(exts)>(exts));
    if constexpr (!core::nullopt_t_c<out_t>)
        check_seeds(out_md);

    if (out_md.extent(0) == 0) {
        return out_md;
    }

    using index_t = typename decltype(out_md)::index_type;

    if constexpr (core::bool_c<calc_t>) {
        if constexpr (core::integral_c<start_t> && core::integral_c<step_t>) {
            const auto a = detail::arange_magnitude(start);
            const auto d = detail::arange_magnitude(step);
            const bool crosses =
                d != 0 && a % d == 0 &&
                (a == 0 || core::cmp_less(start, 0) != core::cmp_less(step, 0));
            const auto zero = crosses ? a / d : std::uintmax_t{0};

            for (index_t i = 0; i < out_md.extent(0); i++) {
                const bool hit =
                    crosses && static_cast<std::uintmax_t>(i) == zero;
                out_md(i) = d == 0 ? a != 0 : !hit;
            }

        } else {
            // Match the numeric path's input promotion before testing zero.
            using work_t = core::calc_type_t<void, start_t, step_t>;

            const auto first = core::detail::fp_cast<work_t>(start);
            const auto stride = core::detail::fp_cast<work_t>(step);

            for (index_t i = 0; i < out_md.extent(0); i++) {
                const auto offset =
                    core::detail::fp_product(static_cast<work_t>(i), stride);
                out_md(i) = !core::cmp_equal(first, -offset);
            }
        }

    } else if constexpr (core::integral_c<start_t> &&
                         core::integral_c<step_t> && core::integral_c<calc_t>) {
        auto value = static_cast<std::uintmax_t>(start);
        const auto stride = static_cast<std::uintmax_t>(step);

        for (index_t i = 0; i < out_md.extent(0); i++, value += stride) {
            out_md(i) = static_cast<calc_t>(value);
        }

    } else {
        const auto convert = [](auto value) {
            if constexpr (core::integral_c<calc_t> &&
                          core::floating_c<decltype(value)>) {
                return core::checked_integer_cast<calc_t>(value);
            } else {
                return core::detail::fp_cast<calc_t>(value);
            }
        };
        using dst_t = typename decltype(out_md)::value_type;
        const auto first = convert(start);
        if (out_md.extent(0) == 1) {
            out_md(0) = core::detail::fp_cast<dst_t>(first);
            return out_md;
        }

        // NumPy seeds the range with dtype(start) and dtype(start + step).
        const auto second = [&] {
            if constexpr (core::integral_c<start_t> &&
                          core::integral_c<step_t>) {
                return detail::arange_integer_sum<calc_t>(start, step);
            } else {
                using add_t = core::calc_type_t<void, start_t, step_t>;
                const auto a = core::detail::fp_cast<add_t>(start);
                const auto b = core::detail::fp_cast<add_t>(step);
                return convert(core::detail::fp_sum(a, b));
            }
        }();

        // Index from the first sample so neither rounding drift nor the
        // storage type of out feeds back into subsequent samples.
        using work_t = std::conditional_t<core::integral_c<calc_t>,
                                          std::uintmax_t, calc_t>;
        // Preserve NumPy's separate rounding of the second sample and
        // each offset. Reassociation can erase the effective stride and
        // a fused multiply-add can turn an exact midpoint into a residual.
        const auto rounded = [](work_t value) {
            if constexpr (core::floating_c<work_t>) {
                if (!std::is_constant_evaluated()) {
                    const volatile work_t sample = value;
                    return static_cast<work_t>(sample);
                }
            }
            return value;
        };
        const auto base = static_cast<work_t>(first);
        const auto next = rounded(static_cast<work_t>(second));
        out_md(0) = core::detail::fp_cast<dst_t>(first);
        out_md(1) = core::detail::fp_cast<dst_t>(second);
        if constexpr (core::detail::binary_float<work_t>) {
            // Only tiny seeds can lose a stride or sample to underflow.
            // Keep the ordinary index loop free of per-element checks.
            constexpr work_t low =
                std::numeric_limits<work_t>::min() * work_t{0x1p64};
            using core::detail::fp_magnitude;
            if (!std::is_constant_evaluated() &&
                fp_magnitude(base) < fp_magnitude(low) &&
                fp_magnitude(next) < fp_magnitude(low)) {
                const auto stride = core::detail::fp_sum(next, -base);
                for (index_t i = 2; i < out_md.extent(0); ++i) {
                    const auto offset = rounded(core::detail::fp_product(
                        static_cast<work_t>(i), stride));
                    out_md(i) = core::detail::fp_cast<dst_t>(
                        core::detail::fp_sum(base, offset));
                }
                return out_md;
            }
        }
        const auto stride = next - base;
        if constexpr (core::detail::binary_float<work_t>) {
            if (!std::is_constant_evaluated() &&
                detail::fill_sequence<2>(out_md, out_md.extent(0), base,
                                         stride))
                return out_md;
        }
        for (index_t i = 2; i < out_md.extent(0); i++) {
            const auto offset = rounded(static_cast<work_t>(i) * stride);
            out_md(i) = static_cast<calc_t>(base + offset);
        }
    }

    return out_md;
}

/// Integral start and step form the second sample with a single rounding
/// of their exact sum. This can differ by one float32 ULP from NumPy 2.3.5
/// when converting Python integers through binary64 loses a tie-breaking bit.
template <typename dtype = void, core::arithmetic_c start_t,
          core::arithmetic_c stop_t,
          typename step_t = detail::arange_default_step,
          detail::generator_output_c out_t = std::nullopt_t>
    requires(core::arithmetic_c<step_t> ||
             std::same_as<step_t, detail::arange_default_step>)
[[nodiscard]] constexpr auto
arange(start_t &&start, stop_t &&stop,
       step_t &&step = detail::arange_unit<step_t>(),
       out_t &&out = out_t{std::nullopt}) {
    // Keep the historical integer unit for result promotion. For an omitted
    // unit NumPy adds one in the floating start type before casting the seed.
    constexpr bool default_step =
        std::same_as<step_t, detail::arange_default_step>;
    using nominal_t = std::conditional_t<default_step, int, step_t>;
    using calc_t = core::calc_type_t<dtype, start_t, stop_t, nominal_t>;
    const auto generate = [&](auto stride) {
        const auto num = detail::arange_length(start, stop, stride);
        return arange<calc_t>(core::dims<1>{num}, std::forward<start_t>(start),
                              stride, std::forward<out_t>(out));
    };
    if constexpr (default_step) {
        if constexpr (core::floating_c<start_t>) {
            if (step.omitted)
                return generate(std::remove_cvref_t<start_t>{1});
        }
        return generate(step.value);
    } else {
        return generate(step);
    }
}

template <typename dtype = void, core::arithmetic_c stop_t>
[[nodiscard]] constexpr auto arange(stop_t &&stop) {
    using start_t = typename std::remove_cvref_t<stop_t>;

    return arange<dtype>(start_t{0}, std::forward<stop_t>(stop), start_t{1});
}

template <std::size_t num, typename dtype = void,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    return arange<dtype>(core::extents<std::size_t, num>{},
                         std::forward<start_t>(start),
                         std::forward<step_t>(step), std::forward<out_t>(out));
}

} // namespace mdtensor
