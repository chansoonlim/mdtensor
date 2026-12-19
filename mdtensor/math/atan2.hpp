/**
 * @file
 * @brief Element-wise atan2 utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
atan2_ufunc(const core::arithmetic_c auto &in1,
            const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::atan2(static_cast<calc_t>(in1), static_cast<calc_t>(in2));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, backend, mode>(
        [](auto &&...elems) { ufunc::atan2_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

} // namespace mdtensor
