/**
 * @file
 * @brief Minimum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>
#include <utility>

#include "detail/nan_extreme.hpp"

namespace mdtensor {

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmin(P, const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return detail::reduce_extreme<false, true, dtype, keepdims, P::backend>(
        in, dims, std::forward<out_t>(out), initial, where);
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmin(P execution,
                                    const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmin<dtype>(execution, in, axes<>{}, std::nullopt,
                                   initial, where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmin(const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return mdtensor::nanmin<dtype, keepdims>(exec::default_policy, in, dims,
                                             std::forward<out_t>(out), initial,
                                             where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmin(const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmin<dtype>(exec::default_policy, in, axes<>{},
                                   std::nullopt, initial, where);
}

} // namespace mdtensor
