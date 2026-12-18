/**
 * @file
 * @brief Element-wise greater-than comparison utilities for mdtensor.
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
greater_ufunc(const core::arithmetic_c auto &in1,
              const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
              const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = core::cmp_greater(in1, in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto greater(const core::arithmetic_tensor_c auto &in1,
                                     const core::arithmetic_tensor_c auto &in2,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt) {
    const auto in1_mds = core::ufunc_input(in1);
    const auto in2_mds = core::ufunc_input(in2);
    const auto where_mds = core::ufunc_input(where);

    auto out_md = core::resolve_broadcasted_output<bool>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::greater_ufunc(elems...); },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(core::arithmetic_md_c<in1_t> || core::arithmetic_md_c<in2_t>)
[[nodiscard]] constexpr auto operator>(const in1_t &in1, const in2_t &in2) {
    return mdtensor::greater(in1, in2);
}

} // namespace operators
} // namespace mdtensor
