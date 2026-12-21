/**
 * @file
 * @brief Element-wise maximum utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "../core/core.hpp"
#include "../logic/isnan.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
maximum_ufunc(const core::arithmetic_c auto &in1,
              const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
              const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    // Propagate a NaN from either side. Equal values use the second
    // operand so the sign of zero follows the NumPy element-wise loop.
    if constexpr (core::floating_c<calc_t>) {
        if (mdtensor::detail::is_nan(in1_casted)) {
            out = in1_casted;
            return;
        }
        if (mdtensor::detail::is_nan(in2_casted)) {
            out = in2_casted;
            return;
        }
    }
    const auto selected = core::cmp_greater(in1_casted, in2_casted)
                              ? in1_casted
                              : in2_casted;
    core::detail::store_result(out, selected);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
maximum(P, const core::arithmetic_tensor_c auto &in1,
        const core::arithmetic_tensor_c auto &in2,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::maximum_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto maximum(const core::arithmetic_tensor_c auto &in1,
                                     const core::arithmetic_tensor_c auto &in2,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::maximum<dtype>(exec::default_policy, in1, in2,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
