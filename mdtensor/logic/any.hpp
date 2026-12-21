/**
 * @file
 * @brief Logical any-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "detail/reduction.hpp"
#include "logical_or.hpp"

namespace mdtensor {

template <bool keepdims = false, core::policy_c P, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
any(P, auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    using value_t = typename decltype(in_mds)::value_type;
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    static_cast<void>(core::broadcast_to(where_mds, in_mds.extents()));

    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(in_mds),
        decltype(where_mds)>;
    if constexpr (sizeof...(axes) == 0 && !keepdims &&
                  core::nullopt_t_c<out_t>) {
        return !core::masked_batch_while<policy>(
            [](const auto &in_u, const auto &where_u) {
                if constexpr (!core::nullopt_t_c<decltype(where_u)>) {
                    if (!core::detail::truth(where_u)) {
                        return true;
                    }
                }

                return !core::detail::truth(static_cast<value_t>(in_u));
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);
    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            core::forward_output<out_t>(out), dims,
            core::extents<std::uint8_t>{}, in_mds);

        detail::logical_reduce<false, keepdims, P::backend, policy>(
            dims, in_mds, out_md, where_mds,
            [](const auto &in_u, auto &out_u, const auto &where_u) {
                const auto value = static_cast<value_t>(in_u);
                ufunc::logical_or_ufunc(value, out_u, out_u, where_u);
            });
        return out_md;
    }
}

template <core::policy_c P, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool any(P execution,
                                 core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::any(execution, std::forward<decltype(in)>(in), axes<>{},
                         std::nullopt, std::forward<where_t>(where));
}

template <bool keepdims = false, std::integral axes_t, axes_t... axes,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
any(auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    return mdtensor::any<keepdims>(
        exec::default_policy, std::forward<decltype(in)>(in), dims,
        std::forward<out_t>(out), std::forward<where_t>(where));
}

template <typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool any(core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::any(exec::default_policy, std::forward<decltype(in)>(in),
                         axes<>{}, std::nullopt, std::forward<where_t>(where));
}

} // namespace mdtensor
