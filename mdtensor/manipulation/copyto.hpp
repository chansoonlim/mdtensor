/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>
#include <type_traits>
#include <utility>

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

template <core::ufunc_dtype_c dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
constexpr void copyto(core::ufunc_destination_c auto &&dst,
                      core::arithmetic_tensor_c auto &&src,
                      where_t &&where = where_t{std::nullopt})
    requires core::same_kind_cast_c<
        core::calc_type_t<dtype, decltype(src)>,
        typename core::output_view_t<decltype(dst)>::value_type>
{
    const auto dst_mds = core::to_mdspan(std::forward<decltype(dst)>(dst));
    const auto src_mds =
        core::to_const_mdspan(std::forward<decltype(src)>(src));

    // Copy directly unless an intermediate dtype was explicitly requested.
    // A common dtype could round mixed int64/uint64 through double.
    constexpr auto policy = core::alias_mode_v<decltype(dst), mode>;
    core::elementwise_batch<backend, policy, true>(
        [](auto &&...elems) {
            ufunc::copyto_ufunc<dtype>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true, true>{}, dst_mds, src_mds,
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
