/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <utility>

#include "../creation/full_like.hpp"
#include "../util/fill.hpp"
#include "add.hpp"

namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt) {
    const auto in_mds = core::ufunc_input(in);
    const auto mask = core::ufunc_input(where);
    // A reduction mask must broadcast to the input, without adding axes.
    // Keep the original mask for staging before broadcast.
    static_cast<void>(
        core::broadcast_to(mask, core::to_const_mdspan(in_mds).extents()));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_reduced_output<calc_t, keepdims>(
        core::forward_output<out_t>(out),
        std::integer_sequence<axes_t, axes...>{}, core::extents<std::uint8_t>{},
        in_mds);

    auto init = full_like<bool, backend>(out_md, false);

    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    core::detail::reduce_with_init<keepdims, false, policy>(
        [&] {
            if constexpr (!core::nullopt_t_c<initial_t>) {
                static_cast<void>(full<calc_t, backend, policy>(
                    core::to_mdspan(out_md).extents(), initial, out_md));
                fill<backend>(init, true);
            }
        },
        [&](auto &&...elems) {
            core::batch<backend, core::AliasMode::NO_ALIAS>(
                [](const auto &in_u, auto &out_u, auto &init_u,
                   const auto &where_u) {
                    if (core::initialize_ufunc(init_u, where_u)) {
                        out_u = static_cast<calc_t>(in_u);
                    } else {
                        ufunc::add_ufunc<calc_t>(in_u, out_u, out_u, where_u);
                    }
                },
                std::integer_sequence<bool, true, false, false, true>{},
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<axes_t, axes...>{},
        std::index_sequence<0, 0, 0, 0>{},
        std::integer_sequence<bool, true, false, false, true>{}, in_mds, out_md,
        core::detail::scratch_output{init}, mask);

    // Empty and fully masked slices have the additive identity.
    if constexpr (core::nullopt_t_c<initial_t>) {
        core::batch<backend>(
            [](auto &value, const auto &initialized) {
                if (!initialized) {
                    value = calc_t{0};
                }
            },
            out_md, init);
    }

    return out_md;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt) {
    return sum<dtype, false, backend, mode>(
        in, std::index_sequence<>{}, std::nullopt, initial, where);
}

} // namespace mdtensor
