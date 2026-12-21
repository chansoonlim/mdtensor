/**
 * @file
 * @brief Element-wise atan2 utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"
#include "detail/tiny_ratio.hpp"

namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
atan2_ufunc(const core::arithmetic_c auto &in1,
            const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto y = core::detail::fp_cast<calc_t>(in1);
    const auto x = core::detail::fp_cast<calc_t>(in2);
    if constexpr (core::detail::binary_float<calc_t>) {
        if (!std::is_constant_evaluated() && !core::detail::fp_negative(x) &&
            core::detail::tiny_ratio_possible(y, x)) {
            core::detail::store_result(out, core::detail::tiny_ratio(y, x));
            return;
        }
        // Only apply a common shift when it fits. At a larger exponent
        // gap the direction rounds to an axis. Take the quadrant from
        // the bits, since even libm can lose the sign of y under DAZ.
        if (core::detail::subnormal(y) || core::detail::subnormal(x)) {
            constexpr auto upper =
                std::numeric_limits<calc_t>::max() * calc_t{0x1p-64};
            const auto ax = core::detail::fp_magnitude(x);
            const auto ay = core::detail::fp_magnitude(y);
            const auto limit = core::detail::fp_magnitude(upper);
            const auto inf = core::detail::fp_magnitude(
                std::numeric_limits<calc_t>::infinity());
            if (ax <= limit && ay <= limit) {
                core::detail::store_result(
                    out, std::atan2(core::detail::scale_up_64(y),
                                    core::detail::scale_up_64(x)));
                return;
            }
            if (ax <= inf && ay <= inf) {
                constexpr auto pi = std::numbers::pi_v<calc_t>;
                const calc_t angle = ay > limit                     ? pi / 2
                                     : core::detail::fp_negative(x) ? pi
                                                                    : calc_t{};
                using U = core::detail::fp_uint<calc_t>;
                const U sign = std::bit_cast<U>(y) ^ ay;
                out = std::bit_cast<calc_t>(std::bit_cast<U>(angle) | sign);
                return;
            }
        }
    }
    core::detail::store_result(out, std::atan2(y, x));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(P, const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::atan2_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::atan2<dtype>(exec::default_policy, in1, in2,
                                  std::forward<out_t>(out), where);
}

} // namespace mdtensor
