/**
 * @file
 * @brief Matrix-vector multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "detail/contract.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void matvec_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using in1_index_t = typename decltype(in1_mds)::index_type;

    out_index_t i = 0;
    if constexpr (std::is_same_v<calc_t, float> &&
                  core::detail::direct_view<decltype(in1_mds)> &&
                  core::detail::direct_view<decltype(in2_mds)> &&
                  core::detail::direct_view<decltype(out_mds)>) {
        // Interleave independent rows to hide double accumulation latency.
        // Each row still visits its products in increasing column order.
        constexpr int rows = 4;
        for (; out_mds.extent(0) - i >= rows; i += rows) {
            detail::product_accumulator<calc_t> acc[rows]{};
            for (in1_index_t j = 0; j < in1_mds.extent(1); j++) {
                const auto y = in2_mds(j);
                for (int r = 0; r < rows; r++) {
                    acc[r].add(in1_mds(i + r, j), y);
                }
            }
            for (int r = 0; r < rows; r++) {
                out_mds(i + r) = acc[r].value(
                    in1_mds.extent(1),
                    [&](auto j) { return in1_mds(i + r, j); }, in2_mds);
            }
        }
    }

    for (; i < out_mds.extent(0); i++) {
        out_mds(i) = detail::contract<calc_t>(
            in1_mds.extent(1),
            [&](auto j) -> decltype(auto) { return in1_mds(i, j); }, in2_mds);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matvec, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    core::assert_same_extents(
        core::slice_extents_from_right<1>(in1_mds.extents()),
        core::slice_extents_from_right<1>(in2_mds.extents()));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_left<1>(
        core::slice_extents_from_right<2>(in1_mds.extents()));

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<2, 1>{},
        uout_exts, in1_mds, in2_mds);

    core::batch<backend, core::alias_mode_v<out_t, mode>>(
        [](auto &&...elems) {
            ufunc::matvec_ufunc_native<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 1>{},
        std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
        out_md);

    return out_md;
}

} // namespace mdtensor::linalg
