/**
 * @file
 * @brief Bit-wise invert utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
invert_ufunc(const core::integral_c auto &in, core::arithmetic_c auto &out,
             const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    if constexpr (core::bool_c<calc_t>) {
        out = !in;

    } else {
        out = std::bit_not<calc_t>{}(in);
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto invert(P, const core::integral_tensor_c auto &in,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, core::calc_type_t<void, decltype(in)>>
{
    using calc_t = core::calc_type_t<void, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::invert_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto invert(const core::integral_tensor_c auto &in,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, core::calc_type_t<void, decltype(in)>>
{
    return mdtensor::invert(exec::default_policy, in, std::forward<out_t>(out),
                            where);
}

namespace operators {

[[nodiscard]] constexpr auto operator~(const core::integral_md_c auto &in1) {
    return mdtensor::invert(in1);
}

} // namespace operators
} // namespace mdtensor
