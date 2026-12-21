/**
 * @file
 * @brief Element-wise clipping utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "maximum.hpp"
#include "minimum.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
clip_ufunc(const core::arithmetic_c auto &in,
           const core::arithmetic_or_nullopt_t_c auto &min,
           const core::arithmetic_or_nullopt_t_c auto &max,
           core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    // NumPy's two-sided clip keeps the input on equality, including signed
    // zero. A single bound delegates to maximum/minimum and wins the tie.
    // Applying the upper bound last also handles reversed limits.
    constexpr bool lower = !core::nullopt_t_c<decltype(min)>;
    constexpr bool upper = !core::nullopt_t_c<decltype(max)>;
    auto value = core::detail::fp_cast<calc_t>(in);
    if constexpr (lower && upper) {
        maximum_ufunc<calc_t>(min, value, value, std::nullopt);
        minimum_ufunc<calc_t>(max, value, value, std::nullopt);
    } else if constexpr (lower) {
        maximum_ufunc<calc_t>(value, min, value, std::nullopt);
    } else if constexpr (upper) {
        minimum_ufunc<calc_t>(value, max, value, std::nullopt);
    }
    core::detail::store_result(out, value);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::policy_c P,
          core::ufunc_optional_input_c min_t = std::nullopt_t,
          core::ufunc_optional_input_c max_t = std::nullopt_t,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
clip(P, const core::arithmetic_tensor_c auto &in,
     const min_t &min = std::nullopt, const max_t &max = std::nullopt,
     out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in), min_t, max_t> &&
             // With no bounds, NumPy uses positive, which has no bool loop.
             (!(core::nullopt_t_c<min_t> && core::nullopt_t_c<max_t> &&
                core::bool_c<core::calc_type_t<dtype, decltype(in)>>)) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in), min_t, max_t>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in), min_t, max_t>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::clip_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in, min, max);
}

template <core::ufunc_dtype_c dtype = void,
          core::ufunc_optional_input_c min_t = std::nullopt_t,
          core::ufunc_optional_input_c max_t = std::nullopt_t,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
clip(const core::arithmetic_tensor_c auto &in,
     const min_t &min = std::nullopt, const max_t &max = std::nullopt,
     out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in), min_t, max_t> &&
             // With no bounds, NumPy uses positive, which has no bool loop.
             (!(core::nullopt_t_c<min_t> && core::nullopt_t_c<max_t> &&
                core::bool_c<core::calc_type_t<dtype, decltype(in)>>)) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in), min_t, max_t>>
{
    return mdtensor::clip<dtype>(exec::default_policy, in, min, max,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
