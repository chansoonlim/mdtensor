/**
 * @file
 * @brief Element-wise clipping utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "maximum.hpp"
#include "minimum.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
clip_ufunc(const core::arithmetic_c auto &in,
           const core::arithmetic_or_nullopt_t_c auto &min,
           const core::arithmetic_or_nullopt_t_c auto &max,
           core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    // Apply the limits in order so reversed bounds produce the upper limit.
    auto value = static_cast<calc_t>(in);
    if constexpr (!core::nullopt_t_c<decltype(min)>) {
        maximum_ufunc<calc_t>(value, min, value, std::nullopt);
    }
    if constexpr (!core::nullopt_t_c<decltype(max)>) {
        minimum_ufunc<calc_t>(value, max, value, std::nullopt);
    }
    out = value;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename min_t = std::nullopt_t, typename max_t = std::nullopt_t,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto clip(const core::arithmetic_tensor_c auto &in,
                                  const min_t &min = std::nullopt,
                                  const max_t &max = std::nullopt,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt) {
    const auto in_mds = core::ufunc_input(in);
    const auto min_mds = core::ufunc_input(min);
    const auto max_mds = core::ufunc_input(max);
    const auto where_mds = core::ufunc_input(where);

    using calc_t = core::calc_type_t<dtype, decltype(in_mds), decltype(min_mds),
                                     decltype(max_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<out_t>(out), core::extents<std::uint8_t>{}, in_mds,
        min_mds, max_mds, where_mds, out);

    core::batch<backend>(
        [](auto &&...elems) { ufunc::clip_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, true, true, false, true>{}, in_mds,
        min_mds, max_mds, out_md, where_mds);

    return out_md;
}

} // namespace mdtensor
