/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copyto_ufunc(auto &&dst, auto &&src, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (std::is_void_v<dtype>) {
        dst = src;

    } else {
        dst = static_cast<dtype>(src);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename where_t = std::nullopt_t>
constexpr void copyto(auto &&dst, auto &&src,
                      where_t &&where = where_t{std::nullopt}) {
    const auto dst_mds = core::to_mdspan(std::forward<decltype(dst)>(dst));
    const auto src_mds =
        core::to_const_mdspan(std::forward<decltype(src)>(src));

    using calc_t =
        core::calc_type_t<dtype, decltype(dst_mds), decltype(src_mds)>;

    if constexpr (core::alias_output_c<decltype(dst)> ||
                  mode != core::AliasMode::AUTO) {
        core::assert_same_extents(
            dst_mds.extents(),
            core::get_broadcast_extents(std::index_sequence<0, 0, 0>{}, dst_mds,
                                        src_mds, core::to_mdspan(where)));
    }

    core::batch<backend, core::alias_mode_v<decltype(dst), mode>>(
        [](auto &&...elems) {
            ufunc::copyto_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true, true>{}, dst_mds, src_mds,
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
