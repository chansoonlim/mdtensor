/**
 * @file
 * @brief Element-wise logical NOT utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "../creation/empty_like.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void logical_not_ufunc(core::arithmetic_c auto &&in,
                                 core::arithmetic_c auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (!static_cast<bool>(in));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_not(auto &&in, out_t &&out = out_t{std::nullopt},
            where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::logical_not_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

namespace operators {

template <typename in_t>
    requires(core::tensor_c<in_t>)
[[nodiscard]] constexpr auto operator!(in_t &&in) {
    return logical_not(std::forward<in_t>(in));
}

} // namespace operators
} // namespace mdtensor
