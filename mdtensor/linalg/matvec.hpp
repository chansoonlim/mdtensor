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
namespace detail {

// Interleave independent rows, using the same block length and rounding
// bound as contract<float>. Keep the four partial sums in fixed storage.
template <int Rows, bool protect, class Index>
constexpr void matvec_float_rows_impl(const auto &a, const auto &b,
                                      const auto &out, Index i) {
    using acc_t = product_accumulator<float, protect>;
    const auto n = a.extent(1);
    using col_t = typename std::remove_cvref_t<decltype(a)>::index_type;
    const auto accumulate = [&](auto &sums, col_t first, col_t last) {
        for (col_t j = first; j < last; ++j) {
            const auto y = b(j);
            for (int r = 0; r < Rows; ++r)
                sums[r].add(a(i + r, j), y);
        }
    };
    acc_t sums[Rows]{};
    const auto len = std::size_t(n);
    col_t first = static_cast<col_t>(std::min(acc_t::block_size, len));
    accumulate(sums, 0, first);
    while (first < n) {
        acc_t part[Rows]{};
        const auto count =
            std::min(acc_t::block_size, len - std::size_t(first));
        const auto last = static_cast<col_t>(first + count);
        accumulate(part, first, last);
        for (int r = 0; r < Rows; ++r)
            sums[r].merge(part[r]);
        first = last;
    }
    for (int r = 0; r < Rows; ++r) {
        const auto result = sums[r].value(
            n, [&](auto j) { return a(i + r, j); }, b,
            acc_t::blocked_depth(len));
        using storage_t =
            typename std::remove_cvref_t<decltype(out)>::value_type;
        out(i + r) = product_result<storage_t>(result);
    }
}

template <int Rows, class Index>
constexpr void matvec_float_rows(const auto &a, const auto &b, const auto &out,
                                 Index i) {
    if (core::detail::protect_subnormals())
        matvec_float_rows_impl<Rows, true>(a, b, out, i);
    else
        matvec_float_rows_impl<Rows, false>(a, b, out, i);
}

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void matvec_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using storage_t = typename decltype(out_mds)::value_type;

    out_index_t i = 0;
    if constexpr (accuracy == core::Accuracy::ACCURATE &&
                  std::is_same_v<calc_t, float> &&
                  core::detail::direct_view<decltype(in1_mds)> &&
                  core::detail::direct_view<decltype(in2_mds)> &&
                  core::detail::direct_view<decltype(out_mds)>) {
        constexpr int rows = 4;
        for (; out_mds.extent(0) - i >= rows; i += rows) {
            detail::matvec_float_rows<rows>(in1_mds, in2_mds, out_mds, i);
        }
    }

    for (; i < out_mds.extent(0); i++) {
        out_mds(i) = detail::contract<calc_t, storage_t, accuracy>(
            in1_mds.extent(1),
            [&](auto j) { return detail::product_element(in1_mds, i, j); },
            [&](auto j) { return detail::product_element(in2_mds, j); });
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(P, auto &&in1, auto &&in2,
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

    detail::product_batch<P::backend, core::alias_mode_v<out_t>>(
        [](auto &&...elems) {
            ufunc::matvec_ufunc_native<calc_t, P::accuracy>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 1>{}, in1_mds, in2_mds, out_md);

    return out_md;
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matvec, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::matvec<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
