/**
 * @file
 * @brief Lifetime and origin handling for non-owning tensor views.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../broadcast/bcast_to.hpp"

namespace mdtensor::core::detail {

// Constrain escaping views only. Eager kernels may borrow a temporary
// internally for the duration of the call.
template <typename T>
concept borrowed_source = std::is_lvalue_reference_v<T> || mdspan_c<T>;

template <mdspan_c View, extents_c Shape>
[[nodiscard]] constexpr auto remap_strides(
    const View &view, const Shape &shape,
    std::array<typename Shape::index_type, Shape::rank()> strides) {
    // A permutation or singleton insertion must retain any repeated axes.
    using layout_t = std::conditional_t<
        std::same_as<typename View::layout_type, layout_broadcast>,
        layout_broadcast, stdex::layout_stride>;
    if constexpr (std::same_as<layout_t, stdex::layout_stride>) {
        if (!view.is_unique()) {
            throw std::invalid_argument(
                "A non-unique source cannot use layout_stride.");
        }
        // A dense tensor with an empty axis may have zero pitches. No
        // element is accessible, but layout_stride needs positive strides.
        if (view.empty()) {
            for (auto &stride : strides) {
                if (stride == 0) {
                    stride = 1;
                }
            }
        }
    }
    using mapping_t = typename layout_t::template mapping<Shape>;
    return remap_view(view, mapping_t{shape, strides});
}

} // namespace mdtensor::core::detail
