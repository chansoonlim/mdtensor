/**
 * @file
 * @brief Element-wise positive utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
positive_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    core::detail::store_result(out, core::detail::fp_cast<calc_t>(in));
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
positive(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt},
         const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::positive_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto positive(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::positive<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

namespace operators {

template <detail::unary_numeric_c in_t>
[[nodiscard]] constexpr auto operator+(const in_t &in) {
    return mdtensor::positive(in);
}

} // namespace operators
} // namespace mdtensor
