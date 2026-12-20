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

#include "../manipulation/copyto.hpp"
#include "empty.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void full_ufunc(auto &&out, auto &&val) {
    copyto_ufunc<dtype>(out, val, std::nullopt);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full(auto &&shape, auto &&val,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto val_mds = core::detail::kernel_input(val);

    using value_t = core::calc_type_t<dtype, decltype(val_mds)>;

    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    // Validate before allocating, reading a custom value or staging aliases.
    const auto mask = core::to_const_mdspan(std::nullopt);
    if (!detail::copy_shape<false>(exts, val_mds.extents(), mask.extents()))
        throw std::invalid_argument("Incompatible full shapes.");
    auto out_md = core::resolve_output<value_t>(
        core::forward_output<out_t>(out), exts);
    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    detail::copy_values<value_t, backend, policy, core::nullopt_t_c<out_t>>(
        core::to_mdspan(out_md), val_mds, mask);
    return out_md;
}

} // namespace mdtensor
