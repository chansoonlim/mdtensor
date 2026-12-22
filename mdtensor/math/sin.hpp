/**
 * @file
 * @brief Element-wise sine utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
sin_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto x = core::detail::fp_cast<calc_t>(in);
    // For a subnormal argument the cubic correction is below half an ulp.
    core::detail::store_result(out,
                               core::detail::subnormal(x) ? x : std::sin(x));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sin(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend,
                                           core::AliasMode::AUTO,
                                           core::detail::sine_threshold>(
        [](auto &&...elems) { ufunc::sin_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sin(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::sin<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
