/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

#include "../math/absolute.hpp"
#include "isinf.hpp"
#include "isnan.hpp"

namespace mdtensor {
namespace ufunc {
namespace detail {

// Keep the low bits of wide integers through subtraction and scaling, even
// on platforms where long double has only the precision of double.
struct close_value {
    long double high;
    long double low;
};

template <typename T>
[[nodiscard]] constexpr close_value close_parts(T x) noexcept {
    if constexpr (core::integral_c<T> &&
                  std::numeric_limits<T>::digits >
                      std::numeric_limits<long double>::digits) {
        constexpr T base = T{1} << (std::numeric_limits<T>::digits / 2);
        const auto low = x % base;
        if (x != low) {
            return {static_cast<long double>(x - low),
                    static_cast<long double>(low)};
        }
    }
    return {static_cast<long double>(x), 0};
}

// TwoSum recovers the rounding error of the leading terms. Renormalize
// after adding the low terms so both sides can be compared lexicographically.
[[nodiscard]] constexpr close_value close_sum(close_value a,
                                              close_value b) noexcept {
    const auto sum = a.high + b.high;
    if (sum > std::numeric_limits<long double>::max() ||
        sum < std::numeric_limits<long double>::lowest()) {
        return {sum, 0};
    }
    const auto part = sum - a.high;
    const auto error = (a.high - (sum - part)) + (b.high - part);
    const auto rest = error + (a.low + b.low);
    const auto high = sum + rest;
    return {high, rest - (high - sum)};
}

// Dekker's split recovers the rounding error of rtol * |y| in C++20
// constant expressions as well as at run time.
[[nodiscard]] constexpr close_value close_split(long double x) noexcept {
    using limits = std::numeric_limits<long double>;
    constexpr long double factor =
        (std::uintmax_t{1} << ((limits::digits + 1) / 2)) + 1;
    if (x > limits::max() / factor || x < limits::lowest() / factor) {
        return {x, 0};
    }
    const auto scaled = factor * x;
    const auto high = scaled - (scaled - x);
    return {high, x - high};
}

[[nodiscard]] constexpr close_value close_product(close_value a,
                                                  close_value b) noexcept {
    const auto product = a.high * b.high;
    if (a.high == 0 || b.high == 0 ||
        product > std::numeric_limits<long double>::max() ||
        product < std::numeric_limits<long double>::lowest()) {
        return {product, 0};
    }
    const auto x = close_split(a.high);
    const auto y = close_split(b.high);
    const auto error = (x.high * y.high - product) + x.high * y.low +
                       x.low * y.high + x.low * y.low;
    return {product, error + a.high * b.low + a.low * b.high + a.low * b.low};
}

[[nodiscard]] constexpr bool close_with_integer(auto x, auto y, auto rtol,
                                                auto atol) noexcept {
    const auto a = close_parts(x);
    const auto b = close_parts(y);
    auto distance = close_sum(a, {-b.high, -b.low});
    if (distance.high < 0) {
        distance = {-distance.high, -distance.low};
    }

    const auto scale = b.high < 0 ? close_value{-b.high, -b.low} : b;
    const auto tolerance =
        close_sum(close_parts(atol), close_product(close_parts(rtol), scale));
    return distance.high < tolerance.high ||
           (distance.high == tolerance.high && distance.low <= tolerance.low);
}

} // namespace detail

constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using common_t = core::promote_type_t<decltype(in1), decltype(in2),
                                          decltype(rtol), decltype(atol)>;

    const bool is_in1_nan = isnan(in1);
    const bool is_in2_nan = isnan(in2);

    if (is_in1_nan || is_in2_nan) {
        // true if equal_nan is true and both inputs are nan
        out = equal_nan && is_in1_nan && is_in2_nan;

    } else if (core::cmp_equal(in1, in2)) {
        // true when exact finite equality, signed zeroes, or same-sign
        // infinities
        out = true;

    } else if ((rtol == 0 && atol == 0) || isinf(in1) || isinf(in2)) {
        // Do not round unequal inputs back to equality at zero tolerance.
        out = false;

    } else if constexpr (core::integral_c<decltype(in1)> &&
                         core::integral_c<decltype(in2)> &&
                         core::integral_c<decltype(rtol)> &&
                         core::integral_c<decltype(atol)>) {
        if (core::cmp_less(rtol, 0) || core::cmp_less(atol, 0)) {
            out = detail::close_with_integer(in1, in2, rtol, atol);
            return;
        }

        using uint_t = std::uintmax_t;
        const auto magnitude = [](auto x) {
            const auto u = static_cast<uint_t>(x);
            return core::cmp_less(x, 0) ? uint_t{0} - u : u;
        };

        const auto a = magnitude(in1);
        const auto b = magnitude(in2);
        const bool opposite = core::cmp_less(in1, 0) != core::cmp_less(in2, 0);
        const auto diff = a < b ? b - a : a - b;
        const auto r = static_cast<uint_t>(rtol);
        const auto t = static_cast<uint_t>(atol);

        if (opposite && r == 0) {
            out = a <= t && b <= t - a;

        } else {
            const auto d = opposite ? a : diff;
            const auto k = opposite ? r - 1 : r;
            out = d <= t || (k != 0 && b > (d - t - 1) / k);
        }

    } else {
        const auto x = static_cast<common_t>(in1);
        const auto y = static_cast<common_t>(in2);
        const auto distance = absolute(x - y);
        const auto tolerance = static_cast<common_t>(atol) +
                               static_cast<common_t>(rtol) * absolute(y);

        if constexpr (core::integral_c<decltype(in1)> ||
                      core::integral_c<decltype(in2)>) {
            // Only pay for compensated arithmetic near the decision boundary.
            // Include the original operands because x - y can cancel.
            const auto scale = std::max({x, -x, y, -y, tolerance, -tolerance});
            constexpr auto guard = 8 * std::numeric_limits<common_t>::epsilon();
            const auto gap = distance - tolerance;
            if (gap <= guard * scale && gap >= -guard * scale) {
                out = detail::close_with_integer(in1, in2, rtol, atol);
                return;
            }
        }

        out = distance <= tolerance;
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename rtol_t = double, typename atol_t = double,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(auto &&in1, auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto rtol_mds =
        core::to_const_mdspan(std::forward<decltype(rtol)>(rtol));
    const auto atol_mds =
        core::to_const_mdspan(std::forward<decltype(atol)>(atol));

    auto out_md = core::resolve_broadcasted_output<bool>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, rtol_mds, atol_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>>(
        [&](auto &&...elems) {
            ufunc::isclose_ufunc(std::forward<decltype(elems)>(elems)...,
                                 equal_nan);
        },
        std::integer_sequence<bool, true, true, false, true, true>{}, in1_mds,
        in2_mds, out_md, rtol_mds, atol_mds);

    return out_md;
}

} // namespace mdtensor
