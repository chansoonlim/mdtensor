/**
 * @file
 * @brief Element-wise isneginf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void
isneginf_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using limits = std::numeric_limits<std::remove_cvref_t<decltype(in)>>;

    if constexpr (limits::has_infinity) {
        out = in == -limits::infinity();

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isneginf(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt},
         const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isneginf_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isneginf(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isneginf(exec::default_policy, in,
                              std::forward<out_t>(out), where);
}

} // namespace mdtensor
