/**
 * @file
 * @brief Matrix inverse utilities for mdtensor (linalg).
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
[[nodiscard]] constexpr bool inv_ufunc_native(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    // Generate the identity on demand. Its order also equals the output
    // column count, which can be the only statically known dimension.
    return detail::solve_columns<calc_t, decltype(out_mds)::static_extent(1),
                                 accuracy>(
        in_mds, out_mds,
        [](std::size_t i, std::size_t col) { return i == col; });
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto inv(P, auto &&in,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    constexpr auto policy = core::alias_mode_v<out_t>;
    const auto run = [&](const auto &matrix) {
        core::batch<P::backend, policy>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::inv_ufunc_native<calc_t, P::accuracy>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, matrix, out_md,
            core::detail::scratch_output{valid});
    };

    // Reuse the same values for pivots, residuals and precision retries.
    // AUTO and ALWAYS_COPY already stage non-direct inputs. A broadcast
    // with no systems must not read even a singleton operand.
    if (!core::to_mdspan(valid).empty()) {
        if constexpr (policy == core::AliasMode::NO_ALIAS)
            core::detail::with_stable_input(in_mds, run);
        else
            run(in_mds);
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto inv(auto &&in, out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    return mdtensor::linalg::inv<dtype>(exec::default_policy,
                                        std::forward<decltype(in)>(in),
                                        std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
