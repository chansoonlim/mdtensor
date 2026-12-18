/**
 * @file
 * @brief Full creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <type_traits>

#include "empty.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void full_ufunc(auto &&out, auto &&val) {
    if constexpr (std::is_void_v<dtype>) {
        out = val;

    } else {
        out = static_cast<dtype>(val);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full(auto &&shape, auto &&val,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto val_mds =
        core::to_const_mdspan(std::forward<decltype(val)>(val));

    using value_t = core::calc_type_t<dtype, decltype(val_mds)>;

    auto out_md = core::resolve_output<value_t>(
        core::forward_output<out_t>(out),
        core::to_extents(std::forward<decltype(shape)>(shape)));

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>>(
        [](auto &&...elems) {
            ufunc::full_ufunc<value_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true>{}, out_md, val_mds);

    return out_md;
}

} // namespace mdtensor
