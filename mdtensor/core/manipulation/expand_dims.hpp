/**
 * @file
 * @brief Expand dimensions utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "view.hpp"

namespace mdtensor::core {
namespace detail {

template <mdspan_c View, extents_c Shape, typename Axes>
[[nodiscard]] constexpr auto expand_strided_view(const View &view,
                                                 const Shape &shape,
                                                 Axes positions) {
    if (!view.is_strided()) {
        throw std::invalid_argument("expand_dims requires a strided view.");
    }

    constexpr auto inserted =
        get_sorted_axes<Shape::rank()>(positions, std::less<>{});
    std::array<typename Shape::index_type, Shape::rank()> strides{};
    std::size_t added = 0;
    for (std::size_t i = 0; i < strides.size(); ++i) {
        if (added < inserted.size() && inserted[added] == i) {
            // A singleton axis contributes no offset.
            strides[i] = 1;
            ++added;
        } else if constexpr (View::rank() > 0) {
            strides[i] = view.stride(i - added);
        }
    }

    return remap_strides(view, shape, strides);
}

} // namespace detail

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_dims(detail::borrowed_source auto &&in,
            std::integer_sequence<axes_t, axes...> positions) {
    const auto view = to_mdspan(std::forward<decltype(in)>(in));
    using view_t = decltype(view);
    using layout_t = typename view_t::layout_type;

    if constexpr (sizeof...(axes) == 0) {
        return view;
    } else {
        const auto shape = expand_extents_dims(view.extents(), positions);
        if constexpr (std::same_as<layout_t, stdex::layout_right> ||
                      std::same_as<layout_t, stdex::layout_left>) {
            using result_t = mdspan<typename view_t::element_type,
                                    std::remove_cv_t<decltype(shape)>, layout_t,
                                    typename view_t::accessor_type>;
            return result_t{view.data_handle(),
                            typename result_t::mapping_type{shape},
                            view.accessor()};
        } else {
            return detail::expand_strided_view(view, shape, positions);
        }
    }
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto expand_dims(detail::borrowed_source auto &&in) {
    return core::expand_dims(std::forward<decltype(in)>(in),
                             std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor::core
