/**
 * @file
 * @brief Element-wise absolute value utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../creation/empty_like.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
absolute_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (!std::is_signed_v<calc_t>) {
        out = static_cast<calc_t>(in);

    } else if (std::is_constant_evaluated()) {
        // NOTE: std::abs is not required to be constexpr in C++20.
        out = static_cast<calc_t>(in) < 0 ? -static_cast<calc_t>(in)
                                          : static_cast<calc_t>(in);

    } else {
        out = std::abs(static_cast<calc_t>(in));
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto absolute(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt) {
    const auto in_mds = core::to_const_mdspan(in);
    const auto where_mds = core::to_const_mdspan(where);

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<out_t>(out), core::extents<std::uint8_t>{}, in_mds,
        where_mds, out);

    core::batch<backend>(
        [](auto &&...elems) { ufunc::absolute_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        where_mds);

    return out_md;
}

} // namespace mdtensor
