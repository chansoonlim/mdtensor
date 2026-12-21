/**
 * @file
 * @brief Element-wise negation utilities for mdtensor.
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
negative_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto value = core::detail::fp_cast<calc_t>(in);

    if constexpr (core::integral_c<calc_t>) {
        using unsigned_t = std::make_unsigned_t<decltype(-value)>;

        out = static_cast<calc_t>(-static_cast<unsigned_t>(value));

    } else {
        core::detail::store_result(out, -value);
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
negative(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt},
         const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::negative_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto negative(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::negative<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

namespace operators {

template <detail::unary_numeric_c in_t>
[[nodiscard]] constexpr auto operator-(const in_t &in) {
    return mdtensor::negative(in);
}

} // namespace operators
} // namespace mdtensor
