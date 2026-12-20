/**
 * @file
 * @brief Shared execution of built-in masked, single-output scalar kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <tuple>
#include <utility>

#include "../tensor/resolve_broadcasted_output.hpp"
#include "ufunc.hpp"

namespace mdtensor::core::detail {

[[nodiscard]] constexpr bool where_enabled(const auto &mask) noexcept {
    if constexpr (nullopt_t_c<decltype(mask)>) {
        return true;
    } else {
        return static_cast<bool>(mask);
    }
}

// Only built-in kernels that read their inputs before writing the result
// may use elementwise_batch's same-mapping alias optimization.
template <typename Result, Backend backend, AliasMode mode, typename Kernel,
          typename Out, typename Where, typename... In>
[[nodiscard]] constexpr auto apply_elementwise(Kernel kernel, Out &&out,
                                               const Where &where,
                                               const In &...in) {
    constexpr auto policy = alias_mode_v<Out, mode>;
    const auto mask = core::ufunc_input(where);

    // Check shape without reading scalar or rank-zero operands. A supplied
    // destination already contains all of the masked-off values.
    if constexpr (!nullopt_t_c<Out> && arithmetic_c<decltype(mask)> &&
                  policy != AliasMode::ALWAYS_COPY) {
        if (!where_enabled(mask)) {
            return resolve_broadcasted_output<Result>(forward_output<Out>(out),
                                                      extents<std::uint8_t>{},
                                                      in..., mask, out);
        }
    }

    // Snapshot scalars in input order before the first write. Higher ranks
    // contribute non-owning views, never a copy of the tensor.
    const auto inputs = std::tuple{core::ufunc_input(in)...};
    return std::apply(
        [&](const auto &...xs) {
            auto result = resolve_broadcasted_output<Result>(
                forward_output<Out>(out), extents<std::uint8_t>{}, xs..., mask,
                out);

            // The last two arguments are always the output and the mask.
            using roles = std::integer_sequence<
                bool, (static_cast<void>(sizeof(In)), true)..., false, true>;
            builtin_elementwise_batch<backend, policy>(kernel, roles{}, xs...,
                                                       result, mask);
            return result;
        },
        inputs);
}

} // namespace mdtensor::core::detail
