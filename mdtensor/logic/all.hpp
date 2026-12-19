/**
 * @file
 * @brief Logical all-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../util/fill.hpp"
#include "logical_and.hpp"

namespace mdtensor {

template <bool keepdims = false, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto all(auto &&in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt})
    requires(core::reduction_input_c<decltype(in), sizeof...(axes)> &&
             core::ufunc_optional_input_c<where_t> &&
             core::ufunc_output_c<out_t, bool>)
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    using value_t = typename decltype(in_mds)::value_type;
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    static_cast<void>(core::broadcast_to(where_mds, in_mds.extents()));

    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    if constexpr (sizeof...(axes) == 0 && !keepdims &&
                  core::nullopt_t_c<out_t>) {
        return core::masked_batch_while<policy>(
            [](const auto &in_u, const auto &where_u) {
                if constexpr (requires { static_cast<bool>(where_u); }) {
                    if (!static_cast<bool>(where_u)) {
                        return true;
                    }
                }

                return static_cast<bool>(static_cast<value_t>(in_u));
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);
    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            core::forward_output<out_t>(out), dims,
            core::extents<std::uint8_t>{}, in_mds);

        // Initialize only after reduce_masked has staged overlapping inputs
        // and masks. Empty or fully masked slices retain the identity.
        core::detail::reduce_masked<keepdims, backend, policy>(
            [&] { fill<backend>(out_md, true); },
            [](const auto &in_u, auto &out_u, const auto &where_u) {
                const auto value = static_cast<value_t>(in_u);
                ufunc::logical_and_ufunc(value, out_u, out_u, where_u);
            },
            dims,
            std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
            where_mds);

        return out_md;
    }
}

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename where_t = std::nullopt_t>
    requires core::ufunc_optional_input_c<where_t>
[[nodiscard]] constexpr bool all(core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt}) {
    return all<false, backend, mode>(
        std::forward<decltype(in)>(in), axes<>{}, std::nullopt,
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
