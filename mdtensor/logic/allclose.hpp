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
    using ref_t =
        detail::close_reference_t<core::common_value_type_t<decltype(in2)>>;
    const auto &r = detail::close_tolerance<ref_t>(rtol);
    using scale_t = core::common_value_type_t<ref_t, decltype(r)>;
    const auto &a = detail::close_tolerance<scale_t>(atol);

    return core::batch_while(
        [equal_nan](auto &&in1_u, auto &&in2_u, auto &&rtol_u, auto &&atol_u) {
            bool out;
            ufunc::isclose_ufunc(std::forward<decltype(in1_u)>(in1_u),
                                 std::forward<decltype(in2_u)>(in2_u), out,
                                 std::forward<decltype(rtol_u)>(rtol_u),
                                 std::forward<decltype(atol_u)>(atol_u),
                                 equal_nan);
            return out;
        },
        std::integer_sequence<bool, true, true, true, true>{},
        std::forward<decltype(in1)>(in1), std::forward<decltype(in2)>(in2),
        r, a);
}

} // namespace mdtensor
