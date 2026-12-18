/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include "../math/absolute.hpp"
#include "isinf.hpp"
#include "isnan.hpp"

namespace mdtensor {
namespace ufunc {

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

    } else if (isinf(in1) || isinf(in2)) {
        // false when one input is infinite and the other is finite or
        // opposite-sign infinity
        out = false;

    } else if constexpr (core::integral_c<decltype(in1)> &&
                         core::integral_c<decltype(in2)>) {
        using uint_t = std::uintmax_t;

        const auto magnitude = [](auto x) {
            const auto u = static_cast<uint_t>(x);
            return core::cmp_less(x, 0) ? uint_t{0} - u : u;
        };

        const auto a = magnitude(in1);
        const auto b = magnitude(in2);
        const bool opposite = core::cmp_less(in1, 0) != core::cmp_less(in2, 0);
        const auto diff = a < b ? b - a : a - b;

        if constexpr (core::integral_c<decltype(rtol)> &&
                      core::integral_c<decltype(atol)>) {
            if (!core::cmp_less(rtol, 0) && !core::cmp_less(atol, 0)) {
                const auto r = static_cast<uint_t>(rtol);
                const auto t = static_cast<uint_t>(atol);

                if (opposite && r == 0) {
                    out = a <= t && b <= t - a;

                } else {
                    const auto d = opposite ? a : diff;
                    const auto k = opposite ? r - 1 : r;
                    out = d <= t || (k != 0 && b > (d - t - 1) / k);
                }

                return;
            }
        }

        using real_t = std::conditional_t<core::floating_c<common_t>, common_t,
                                          long double>;
        const auto distance =
            opposite ? static_cast<real_t>(a) + b : static_cast<real_t>(diff);

        out = distance <=
              static_cast<real_t>(atol) + static_cast<real_t>(rtol) * b;

    } else {
        out =
            absolute(static_cast<common_t>(in1) - static_cast<common_t>(in2)) <=
            (static_cast<common_t>(atol) +
             static_cast<common_t>(rtol) *
                 absolute(static_cast<common_t>(in2)));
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
        in1_mds, in2_mds, rtol_mds, atol_mds);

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
