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
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (core::bool_c<calc_t>) {
        out = !in;

    } else {
        out = std::bit_not<calc_t>{}(in);
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto invert(const core::integral_tensor_c auto &in,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt) {
    const auto in_mds = core::ufunc_input(in);
    const auto where_mds = core::ufunc_input(where);

    using calc_t = core::calc_type_t<void, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{}, in_mds,
        where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::invert_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        where_mds);

    return out_md;
}

namespace operators {

[[nodiscard]] constexpr auto operator~(const core::integral_md_c auto &in1) {
    return mdtensor::invert(in1);
}

} // namespace operators
} // namespace mdtensor
