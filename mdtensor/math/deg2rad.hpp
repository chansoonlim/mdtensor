/**
 * @file
 * @brief Degree-to-radian conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <numbers>
#include <optional>
#include <utility>

#include "../core/core.hpp"
#include "multiply.hpp"

namespace mdtensor {

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
deg2rad(P, const core::arithmetic_tensor_c auto &in,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    constexpr calc_t D2R = std::numbers::pi_v<calc_t> / calc_t{180};

    return mdtensor::multiply<calc_t>(P{}, in, D2R, std::forward<out_t>(out),
                                      where);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto deg2rad(const core::arithmetic_tensor_c auto &in,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::deg2rad<dtype>(exec::default_policy, in,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
