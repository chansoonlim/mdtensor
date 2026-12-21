/**
 * @file
 * @brief Element-wise square root utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>
#include <utility>

#include "../core/core.hpp"
#include "detail/scalar_sqrt.hpp"

namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
sqrt_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const calc_t x = core::detail::fp_cast<calc_t>(in);

    if constexpr (core::bool_c<decltype(in)>) {
        // sqrt(false) == 0, sqrt(true) == 1.
        out = x;
    } else {
        if constexpr (core::detail::binary_float<calc_t>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(x)) {
                out = detail::scalar_sqrt(core::detail::scale_up_64(x)) *
                      calc_t{0x1p-32};
                return;
            }
        }
        out = detail::scalar_sqrt(x);
    }
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(P, const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::sqrt_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::sqrt<dtype>(exec::default_policy, in,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
