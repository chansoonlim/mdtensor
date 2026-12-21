/**
 * @file
 * @brief Linear system solve utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "detail/solve.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr bool solve_ufunc(auto &&a, auto &&b, auto &&x) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    const auto x_mds = core::to_output_mdspan(std::forward<decltype(x)>(x));

    return detail::solve_columns<calc_t, decltype(b_mds)::static_extent(0),
                                 accuracy>(
        a_mds, x_mds, [&](auto i, auto col) {
            if constexpr (decltype(b_mds)::rank() == 1) {
                return b_mds(i);
            } else {
                return b_mds(i, col);
            }
        });
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(P, auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt})
    requires detail::solve_call_c<dtype, decltype(a), decltype(b), out_t>
{
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    detail::check_square(a_mds, b_mds);

    using calc_t =
        detail::factorization_type_t<dtype, decltype(a_mds), decltype(b_mds)>;

    constexpr auto rhs_rank = detail::rhs_rank_v<decltype(b_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<2, rhs_rank>{},
        core::slice_extents_from_right<rhs_rank>(b_mds.extents()), a_mds,
        b_mds);

    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2, rhs_rank>{}, core::extents<std::uint8_t>{},
        a_mds, b_mds);

    constexpr auto policy = core::alias_mode_v<out_t>;
    const auto run = [&](const auto &lhs, const auto &rhs) {
        core::batch<P::backend, policy>(
            [](auto &&a, auto &&b, auto &&o, auto &&valid) {
                valid = ufunc::solve_ufunc<calc_t, P::accuracy>(
                    std::forward<decltype(a)>(a), std::forward<decltype(b)>(b),
                    std::forward<decltype(o)>(o));
            },
            std::index_sequence<2, rhs_rank, rhs_rank, 0>{},
            std::integer_sequence<bool, true, true, false, false>{}, lhs, rhs,
            out_md, core::detail::scratch_output{valid});
    };

    // Reuse the same values for pivots, residuals and precision retries.
    // AUTO and ALWAYS_COPY already stage non-direct inputs. A broadcast
    // with no systems must not read even a singleton operand.
    if (!core::to_mdspan(valid).empty()) {
        if constexpr (policy == core::AliasMode::NO_ALIAS)
            core::detail::with_stable_inputs(a_mds, b_mds, run);
        else
            run(a_mds, b_mds);
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt})
    requires detail::solve_call_c<dtype, decltype(a), decltype(b), out_t>
{
    return mdtensor::linalg::solve<dtype>(
        exec::default_policy, std::forward<decltype(a)>(a),
        std::forward<decltype(b)>(b), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
