/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "layout_broadcast.hpp"

namespace mdtensor::core {
namespace detail {

// Both reshape and broadcast_to use an unqualified call so user-defined
// shape adapters can supply to_extents by argument-dependent lookup.
template <class T>
concept view_shape = !policy_c<T> && !alias_output_c<T> && requires(T &&shape) {
    { to_extents(std::forward<T>(shape)) } -> extents_c;
};

// Strides and offsets must fit the index type of the broadcast view.
// A small target shape can still refer to a view with a large row pitch.
template <mdspan_c View, typename Index, std::size_t... Dims>
[[nodiscard]] constexpr auto
broadcast_mapping(const View &in, const extents<Index, Dims...> &shape) {
    constexpr auto rank = sizeof...(Dims);
    constexpr auto leading = rank - View::rank();
    using source_t =
        std::conditional_t<View::rank() == 0, Index, typename View::index_type>;
    using index_t = derived_index_t<rank, source_t, Index>;
    using shape_t = extents<index_t, Dims...>;
    (void)checked_size<index_t>(shape);

    // New leading axes and expanded singleton axes repeat the same element.
    std::array<index_t, rank> strides{};
    if constexpr (View::rank() > 0) {
        if constexpr (!std::same_as<typename View::layout_type,
                                    layout_broadcast>) {
            if (!in.is_strided() || !in.is_unique()) {
                throw std::invalid_argument(
                    "Broadcast source must have unique, strided storage.");
            }
        }
        static_assert(
            [] {
                for (std::size_t i = 0; i < View::rank(); i++) {
                    const auto src = View::static_extent(i);
                    const auto dst = shape_t::static_extent(leading + i);
                    if (src != dyn && dst != dyn && src != dst && src != 1) {
                        return false;
                    }
                }
                return true;
            }(),
            "Incompatible extents for broadcasting.");

        for (std::size_t i = 0; i < View::rank(); i++) {
            if (cmp_equal(in.extent(i), shape.extent(leading + i))) {
                strides[leading + i] = static_cast<index_t>(in.stride(i));
            } else if (in.extent(i) != 1) {
                throw std::invalid_argument(
                    "Incompatible extents for broadcasting.");
            }
        }
    }

    return layout_broadcast::mapping<shape_t>{shape_t{shape}, strides};
}

// A custom strided mapping can start at a nonzero offset. Fold it into the
// handle once, using the accessor's offset policy as submdspan does.
template <mdspan_c View, extents_c Shape>
[[nodiscard]] constexpr auto broadcast_handle(const View &in,
                                              const Shape &shape) {
    using index_t = typename View::index_type;
    using offset_t = typename View::accessor_type::offset_policy;
    using handle_t = typename offset_t::data_handle_type;

    // An empty view has no valid all-zero coordinate.
    for (std::size_t i = 0; i < Shape::rank(); i++) {
        if (shape.extent(i) == 0) {
            if constexpr (std::same_as<handle_t,
                                       typename View::data_handle_type>) {
                return in.data_handle();
            } else if constexpr (std::is_default_constructible_v<handle_t>) {
                return handle_t{};
            } else {
                return in.accessor().offset(in.data_handle(), 0);
            }
        }
    }

    const auto origin = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return in.mapping()((static_cast<void>(I), index_t{})...);
    }(std::make_index_sequence<View::rank()>{});
    return in.accessor().offset(in.data_handle(), origin);
}

// Replace the mapping while preserving the location of the first element.
// A custom mapping's origin must be consumed through the accessor exactly
// once, including when its offset policy has a different handle type.
template <mdspan_c View, typename Mapping>
[[nodiscard]] constexpr auto remap_view(const View &view,
                                        const Mapping &mapping) {
    using source_t = typename View::layout_type;
    using layout_t = typename Mapping::layout_type;
    using shape_t = typename Mapping::extents_type;
    using element_t = typename View::element_type;
    using accessor_t = typename View::accessor_type;

    if constexpr (zero_origin_layout<source_t>) {
        return mdspan<element_t, shape_t, layout_t, accessor_t>{
            view.data_handle(), mapping, view.accessor()};
    } else {
        using offset_t = typename accessor_t::offset_policy;
        return mdspan<element_t, shape_t, layout_t, offset_t>{
            broadcast_handle(view, mapping.extents()), mapping,
            offset_t{view.accessor()}};
    }
}

} // namespace detail

[[nodiscard]] constexpr auto broadcast_to(detail::borrowed_input auto &&in,
                                          detail::view_shape auto &&shape) {
    const auto in_mds = detail::const_view(std::forward<decltype(in)>(in));
    const auto exts = to_extents(std::forward<decltype(shape)>(shape));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    constexpr std::size_t org_rank = in_mds_t::rank();
    constexpr std::size_t new_rank = exts_t::rank();

    static_assert(org_rank <= new_rank, "Incompatible ranks for broadcasting.");

    if constexpr (is_always_same_extents<typename in_mds_t::extents_type,
                                         exts_t>()) {
        return in_mds; // change to const mdspan

    } else {
        return detail::remap_view(in_mds,
                                  detail::broadcast_mapping(in_mds, exts));
    }
}

} // namespace mdtensor::core
