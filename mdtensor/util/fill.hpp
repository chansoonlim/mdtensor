/**
 * @file
 * @brief Fill utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void fill_ufunc(core::arithmetic_c auto &out,
                          const core::arithmetic_c auto &val) {
    out = val;
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO>
constexpr void fill(auto &&out, const core::arithmetic_c auto &val) {
    const auto out_mds =
        core::to_output_mdspan(core::forward_output<decltype(out)>(out));

    core::batch<backend>(
        [&](auto &&...elems) {
            ufunc::fill_ufunc(std::forward<decltype(elems)>(elems)..., val);
        },
        out_mds);
}

} // namespace mdtensor
