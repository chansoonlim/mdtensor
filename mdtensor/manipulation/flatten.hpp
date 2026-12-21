/**
 * @file
 * @brief Flatten utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "reshape.hpp"

namespace mdtensor {
namespace detail {

template <core::extents_c Shape>
[[nodiscard]] constexpr auto flatten_extents(const Shape &in) {
    using index_t =
        core::derived_index_t<Shape::rank(), typename Shape::index_type>;
    if constexpr (Shape::rank_dynamic() == 0) {
        // The empty product of a scalar shape is one.
        return core::extents<index_t, core::extents_size(Shape{})>{};
    } else {
        return core::dims<1, index_t>{
            static_cast<index_t>(core::extents_size(in))};
    }
}

} // namespace detail

[[nodiscard]] constexpr auto flatten(core::detail::data_operand auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    return reshape<core::CopyMode::TRUE>(
        in_mds, detail::flatten_extents(in_mds.extents()));
}

} // namespace mdtensor
