/**
 * @file
 * @brief Select independent batch axes for built-in row kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <type_traits>

#include "batch.hpp"

#ifdef MDTENSOR_USE_OPENMP

namespace mdtensor::core::detail {

// A singleton carries no independent work. Never skip an empty axis.
template <std::size_t End>
[[nodiscard]] constexpr std::size_t split_axis(const auto &shape) {
    std::size_t axis = 0;
    while (axis < End && shape.extent(axis) == 1) ++axis;
    return axis;
}

// Slice all staged views together, including broadcast masks and seeds.
// The remaining batch rank is static even when the split axis is dynamic.
// Only built-in kernels opt in. User callbacks keep their traversal.
template <std::size_t Rank>
inline void split_batch(const auto &run, const auto &first, const auto &...rest) {
    // The first operand always retains the row or matrix being processed.
    constexpr auto outer = std::remove_cvref_t<decltype(first)>::static_extent(0);
    if constexpr (Rank > 0 && (outer == dyn || outer == 1)) {
        if (outer == 1 || first.extent(0) == 1) {
            return split_batch<Rank - 1>(
                run, submdspan_from_left(first, 0),
                submdspan_from_left(rest, 0)...);
        }
    }
    if constexpr (Rank == 0 || outer != 1) {
        run.template operator()<Rank>(first, rest...);
    }
}

} // namespace mdtensor::core::detail

#endif
