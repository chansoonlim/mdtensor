/**
 * @file
 * @brief Maximum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>
#include <utility>

#include "../creation/full_like.hpp"
#include "../logic/isnan.hpp"
#include "../logic/logical_not.hpp"
#include "max.hpp"

namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmax(const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...>,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt) {
    const auto in_mds = core::ufunc_input(in);
    const auto mask = [&]() {
        if constexpr (core::nullopt_t_c<where_t>) {
            return logical_not(isnan(in_mds));
        } else {
            // Excluded elements may be uninitialized, including in constexpr.
            auto invalid = full_like<bool>(in_mds, true);
            static_cast<void>(isnan(in_mds, invalid, where));
            return logical_not(invalid);
        }
    }();

    return max<dtype, keepdims, backend, mode>(
        in_mds, std::integer_sequence<axes_t, axes...>{},
        std::forward<out_t>(out), initial, mask);
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto nanmax(const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt) {
    return nanmax<dtype, false, backend, mode>(
        in, std::index_sequence<>{}, std::nullopt, initial, where);
}

} // namespace mdtensor
