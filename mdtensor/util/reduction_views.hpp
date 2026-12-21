/**
 * @file
 * @brief Align independent output axes and their reduction slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../manipulation/transpose.hpp"

namespace mdtensor::detail {

// Move the reduced axes to the end of a view.
template <auto Reduced, typename View>
[[nodiscard]] constexpr auto reduction_rows(const View &view) {
    constexpr auto rank = View::rank();
    constexpr auto order = [&] {
        std::array<std::size_t, rank> axes{};
        std::size_t n = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            if (!core::detail::contains(Reduced, i)) {
                axes[n++] = i;
            }
        }
        for (auto axis : Reduced) {
            axes[n++] = axis;
        }
        return axes;
    }();
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (((order[I] == I) && ...)) {
            return view;
        } else {
            return transpose(view, std::index_sequence<order[I]...>{});
        }
    }(std::make_index_sequence<rank>{});
}

// The output and its initial values have one element per reduction row.
// Strip any retained singleton axes from both views for the batch loop.
template <bool Keep, auto Reduced, typename View>
[[nodiscard]] constexpr auto reduction_batch_view(const View &view) {
    if constexpr (!Keep) {
        return view;
    } else {
        const auto slice = []<std::size_t I>() {
            if constexpr (core::detail::contains(Reduced, I)) {
                return 0;
            } else {
                return core::full_extent;
            }
        };
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return core::submdspan(view, slice.template operator()<I>()...);
        }(std::make_index_sequence<View::rank()>{});
    }
}

} // namespace mdtensor::detail
