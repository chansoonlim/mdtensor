/**
 * @file
 * @brief Expand dimensions utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../broadcast/bcast_to.hpp"
#include "../ufunc/overlap.hpp"

namespace mdtensor::core {
namespace detail {

// The returned view borrows its input. Only an mdspan can be temporary.
template <typename T>
concept expand_dims_source = std::is_lvalue_reference_v<T> || mdspan_c<T>;

template <mdspan_c View, extents_c Shape, typename Axes>
[[nodiscard]] constexpr auto expand_strided_view(const View &view,
                                                 const Shape &shape,
                                                 Axes positions) {
    if (!view.is_strided()) {
        throw std::invalid_argument("expand_dims requires a strided view.");
    }

    constexpr auto inserted =
        get_sorted_axes<Shape::rank()>(positions, std::less<>{});
    std::array<typename View::index_type, Shape::rank()> strides{};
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

    using layout_t = typename View::layout_type;
    using element_t = typename View::element_type;
    using accessor_t = typename View::accessor_type;
    const stdex::layout_stride::mapping<Shape> mapping{shape, strides};

    if constexpr (std::same_as<layout_t, stdex::layout_stride> ||
                  is_padded_layout_v<layout_t>) {
        return mdspan<element_t, Shape, stdex::layout_stride, accessor_t>{
            view.data_handle(), mapping, view.accessor()};
    } else {
        // A custom mapping can have a nonzero origin. Apply it once using
        // the accessor's offset policy, just as for a broadcast view.
        using offset_t = typename accessor_t::offset_policy;
        return mdspan<element_t, Shape, stdex::layout_stride, offset_t>{
            broadcast_handle(view, shape), mapping, offset_t{view.accessor()}};
    }
}

} // namespace detail

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_dims(detail::expand_dims_source auto &&in,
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
[[nodiscard]] constexpr auto expand_dims(detail::expand_dims_source auto &&in) {
    return core::expand_dims(std::forward<decltype(in)>(in),
                             std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor::core
