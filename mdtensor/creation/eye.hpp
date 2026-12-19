/**
 * @file
 * @brief Identity matrix (eye) creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "empty.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void eye_ufunc(auto &&out, const int &k) {
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(out_mds)::index_type;

    // Compare nonnegative distances. Neither i + k nor -INT_MIN is safe.
    const auto offset = k < 0 ? static_cast<unsigned>(-(k + 1)) + 1u
                              : static_cast<unsigned>(k);
    for (index_t i = 0; i < out_mds.extent(0); i++) {
        for (index_t j = 0; j < out_mds.extent(1); j++) {
            const bool on_diagonal =
                k < 0 ? i >= j && core::cmp_equal(i - j, offset)
                      : j >= i && core::cmp_equal(j - i, offset);
            out_mds(i, j) = on_diagonal ? 1 : 0;
        }
    }
}

} // namespace ufunc

template <core::arithmetic value_t = std::int8_t,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto eye(auto &&shape, const int k = 0,
                                 out_t &&out = out_t{std::nullopt})
    requires ((core::integral_c<decltype(shape)> &&
               !core::bool_c<decltype(shape)>) ||
              (core::extents_c<decltype(shape)> &&
               std::remove_cvref_t<decltype(shape)>::rank() >= 2))
{
    using shape_t = std::remove_cvref_t<decltype(shape)>;

    if constexpr (core::extents_c<shape_t>) {
        const auto exts =
            core::to_extents(std::forward<decltype(shape)>(shape));

        auto out_md = core::resolve_output<value_t>(
            core::forward_output<out_t>(out), exts);

        core::batch<backend>(
            [&](auto &&...elems) {
                ufunc::eye_ufunc(std::forward<decltype(elems)>(elems)..., k);
            },
            std::index_sequence<2>{}, std::integer_sequence<bool, false>{},
            out_md);

        return out_md;

    } else {
        // Only the inferred square may widen the caller's index type.
        const auto side = core::to_extents(shape);
        return eye<value_t, backend>(core::compose_extents(side, side), k,
                                     std::forward<out_t>(out));
    }
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto eye(const int &k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return eye<value_t, backend>(core::extents<std::size_t, N, N>{}, k,
                                 std::forward<out_t>(out));
}

} // namespace mdtensor
