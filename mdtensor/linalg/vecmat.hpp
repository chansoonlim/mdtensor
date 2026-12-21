/**
 * @file
 * @brief Vector-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "detail/contract.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void vecmat_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using storage_t = typename decltype(out_mds)::value_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        out_mds(i) = detail::contract<calc_t, storage_t, accuracy>(
            in1_mds.extent(0),
            [&](auto j) { return detail::product_element(in1_mds, j); },
            [&](auto j) { return detail::product_element(in2_mds, j, i); });
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(P, auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::vecmat, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    core::assert_same_extents(
        core::slice_extents_from_right<1>(in1_mds.extents()),
        core::slice_extents_from_left<1>(
            core::slice_extents_from_right<2>(in2_mds.extents())));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_right<1>(in2_mds.extents());

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<1, 2>{},
        uout_exts, in1_mds, in2_mds);

    detail::product_batch<P::backend, core::alias_mode_v<out_t>>(
        [](auto &&...elems) {
            ufunc::vecmat_ufunc_native<calc_t, P::accuracy>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<1, 2, 1>{}, in1_mds, in2_mds, out_md);

    return out_md;
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::vecmat, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::vecmat<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
