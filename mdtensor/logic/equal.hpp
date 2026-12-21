/**
 * @file
 * @brief Element-wise equality utilities for mdtensor.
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
equal_ufunc(const core::arithmetic_c auto &in1,
            const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_equal(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(P, const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::equal_ufunc(elems...); },
            std::equal_to<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::equal(exec::default_policy, in1, in2,
                           std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator==(const in1_t &in1, const in2_t &in2) {
    return mdtensor::equal(in1, in2);
}

} // namespace operators
} // namespace mdtensor
