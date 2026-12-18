/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../base/base.hpp"

namespace mdtensor::core {
namespace detail {

// layout_stride stores both strides and offsets in the extents' index type.
// A small target shape can still refer to a view with a large row pitch.
template <mdspan_c View, typename Index, std::size_t... Dims>
[[nodiscard]] constexpr auto
broadcast_mapping(const View &in, const extents<Index, Dims...> &shape) {
    constexpr auto rank = sizeof...(Dims);
    constexpr auto leading = rank - View::rank();
    using index_t = std::conditional_t<
        View::rank() == 0, Index,
        std::common_type_t<typename View::index_type, Index>>;
    using shape_t = extents<index_t, Dims...>;

    // New leading axes and expanded singleton axes repeat the same element.
    std::array<index_t, rank> strides{};
    if constexpr (View::rank() > 0) {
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

    // The converting extents constructor in mdspan 0.6 is not constexpr.
    const auto target = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return shape_t{static_cast<index_t>(shape.extent(I))...};
    }(std::make_index_sequence<rank>{});
    return stdex::layout_stride::mapping<shape_t>{target, strides};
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

} // namespace detail

[[nodiscard]] constexpr auto broadcast_to(auto &&in, auto &&shape) {
    const auto in_mds = to_const_mdspan(std::forward<decltype(in)>(in));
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
        const auto mapping = detail::broadcast_mapping(in_mds, exts);
        using out_exts_t = typename decltype(mapping)::extents_type;
        using layout_t = typename in_mds_t::layout_type;
        using accessor_t = typename in_mds_t::accessor_type;
        using element_t = typename in_mds_t::element_type;

        if constexpr (std::same_as<layout_t, stdex::layout_right> ||
                      std::same_as<layout_t, stdex::layout_left> ||
                      std::same_as<layout_t, stdex::layout_stride>) {
            using result_t =
                mdspan<element_t, out_exts_t, stdex::layout_stride, accessor_t>;
            return result_t{in_mds.data_handle(), mapping, in_mds.accessor()};
        } else {
            using offset_t = typename accessor_t::offset_policy;
            using result_t =
                mdspan<element_t, out_exts_t, stdex::layout_stride, offset_t>;
            return result_t{detail::broadcast_handle(in_mds, exts), mapping,
                            offset_t{in_mds.accessor()}};
        }
    }
}

} // namespace mdtensor::core
