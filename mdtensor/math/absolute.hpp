/**
 * @file
 * @brief Element-wise absolute value utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
absolute_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto value = core::detail::fp_cast<calc_t>(in);

    if constexpr (!std::is_signed_v<calc_t>) {
        out = value;

    } else if constexpr (core::integral_c<calc_t>) {
        // Keep the signed minimum in its original width without overflowing.
        using unsigned_t = std::make_unsigned_t<decltype(-value)>;

        out = value < 0 ? static_cast<calc_t>(-static_cast<unsigned_t>(value))
                        : value;

    } else if (std::is_constant_evaluated()) {
        // std::abs is not required to be constexpr in C++20.
        out = value == 0 ? calc_t{0} : (value < 0 ? -value : value);

    } else {
        core::detail::store_result(out, std::abs(value));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
absolute(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt},
         const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::absolute_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto absolute(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::absolute<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

} // namespace mdtensor
