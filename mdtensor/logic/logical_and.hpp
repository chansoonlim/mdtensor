/**
 * @file
 * @brief Element-wise logical AND utilities for mdtensor.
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

namespace mdtensor {
namespace ufunc {

constexpr void
logical_and_ufunc(const core::arithmetic_c auto &in1,
                  const core::arithmetic_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::detail::truth(in1) && core::detail::truth(in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_and(P, const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::logical_and_ufunc(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_and(const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::logical_and(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
