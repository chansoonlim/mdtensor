/**
 * @file
 * @brief All-close comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "isclose.hpp"

namespace mdtensor {

template <core::Backend backend = core::Backend::AUTO,
          typename rtol_t = detail::default_tolerance,
          typename atol_t = detail::default_tolerance>
[[nodiscard]] constexpr bool
allclose(auto &&in1, auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
         atol_t &&atol = atol_t{1e-08}, const bool equal_nan = false) {
    const auto run = [equal_nan](const auto &...inputs) {
        return core::batch_while(
            [equal_nan](const auto &x, const auto &y, const auto &r,
                        const auto &a) {
                bool out;
                ufunc::isclose_ufunc(x, y, out, r, a, equal_nan);
                return out;
            },
            std::integer_sequence<bool, true, true, true, true>{}, inputs...);
    };
    return detail::with_close_inputs(in1, in2, rtol, atol, run);
}

} // namespace mdtensor
