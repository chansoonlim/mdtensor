/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../manipulation/copyto.hpp"
#include "empty_like.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copy_ufunc(auto &&in, auto &&out) {
    copyto_ufunc<dtype>(out, in, std::nullopt);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO>
[[nodiscard]] constexpr auto copy(auto &&in) {
    const auto in_mds = core::detail::kernel_input(in);

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out = empty_like<calc_t>(in_mds);

    detail::copy_fresh<calc_t, backend>(core::to_mdspan(out), in_mds);
    return out;
}

} // namespace mdtensor
