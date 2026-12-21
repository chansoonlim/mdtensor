/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <array>

#include "bcast_extents.hpp"
#include "bcast_to.hpp"

namespace mdtensor::core {

template <std::size_t... uranks, extents_c... ios_t>
[[nodiscard]] consteval bool
always_cannot_get_broadcast_extents(std::index_sequence<uranks...>,
                                    std::type_identity<ios_t>...) noexcept {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");

    if constexpr (((std::remove_cvref_t<ios_t>::rank() < uranks) || ...)) {
        return true;

    } else {
        return always_cannot_broadcast_extents<slice_extents_from_left_t<
            std::remove_cvref_t<ios_t>::rank() - uranks, ios_t>...>();
    }
}

template <std::size_t... uranks, extents_c... ios_t>
[[nodiscard]] constexpr auto
get_broadcast_extents(std::index_sequence<uranks...>, ios_t &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");
    static_assert(((std::remove_cvref_t<ios_t>::rank() >= uranks) && ...),
                  "Input rank must be greater than or equal to urank.");

    return broadcast_extents(
        slice_extents_from_left<std::remove_cvref_t<ios_t>::rank() - uranks>(
            std::forward<ios_t>(ios))...);
}

template <std::size_t... uranks, mdspan_c... ios_t>
[[nodiscard]] constexpr auto
get_broadcast_extents(std::index_sequence<uranks...>, ios_t &&...ios) {
    return get_broadcast_extents(std::index_sequence<uranks...>{},
                                 ios.extents()...);
}

template <std::size_t... uranks, bool... bcast, typename... ios_t>
[[nodiscard]] consteval bool
always_cannot_broadcast(std::index_sequence<uranks...>,
                        std::integer_sequence<bool, bcast...>,
                        std::type_identity<ios_t>...) noexcept {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");

    static_assert(sizeof...(bcast) == sizeof...(ios_t),
                  "Number of bcast flags must match number of inputs.");

    return always_cannot_get_broadcast_extents(
        std::index_sequence<uranks...>{},
        std::type_identity<typename std::remove_cvref_t<decltype(to_mdspan(
            std::declval<ios_t>()))>::extents_type>{}...);
}

namespace detail {

// Merge trailing dimensions without constructing a mapping or reading any
// elements. A missing axis is a singleton, and 0 can broadcast with 1.
// Unknown lengths in a static check are validated again with actual shapes.
template <bool Static = false, bool... Input, extents_c... E>
[[nodiscard]] constexpr bool
compatible_shapes(std::integer_sequence<bool, Input...>, const E &...shapes) {
    constexpr auto rank = std::max({E::rank()...});
    if constexpr (((!Input && E::rank() != rank) || ...))
        return false;
    std::array<std::size_t, rank> merged{};
    std::array<bool, rank> fixed{};
    const auto merge = [&]<bool Read, class Shape>(const Shape &shape) {
        for (std::size_t i = 0; i < Shape::rank(); ++i) {
            const auto n = Static ? Shape::static_extent(i)
                                  : static_cast<std::size_t>(shape.extent(i));
            // Only readable lanes can expand from a singleton.
            if ((Static && n == dyn) || (Read && n == 1))
                continue;
            const auto axis = rank - Shape::rank() + i;
            if (fixed[axis] && merged[axis] != n)
                return false;
            merged[axis] = n;
            fixed[axis] = true;
        }
        return true;
    };
    return (merge.template operator()<Input>(shapes) && ...);
}

} // namespace detail

// ADL can expose this overload directly. Every returned view must also
// be safe to retain after the call, including writable output lanes.
template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr auto broadcast(std::index_sequence<uranks...>,
                                       std::integer_sequence<bool, bcast...>,
                                       detail::borrowed_source auto &&...ios)
    requires((!bcast || !alias_output_c<decltype(ios)>) && ...)
{
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(bcast) == sizeof...(ios));

    // calculate mdspans for inputs and outputs
    const auto ios_mds =
        std::make_tuple(to_mdspan(std::forward<decltype(ios)>(ios))...);

    // calculate broadcasted extents
    constexpr auto ur = std::array{uranks...};

    const auto bexts = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return get_broadcast_extents(std::index_sequence<ur[Is]...>{},
                                     std::get<Is>(ios_mds)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
    using bexts_t = std::remove_cvref_t<decltype(bexts)>;

    // calculate broadcasted mdspans
    constexpr auto bc = std::array{bcast...};

    return std::make_tuple(
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto get_broadcasted = [&]<std::size_t I>() {
                if constexpr (!bc[I]) {
                    // A writable view cannot expand to the batch shape.
                    // Its trailing kernel dimensions do not participate.
                    const auto &out = std::get<I>(ios_mds);
                    constexpr auto rank =
                        std::remove_cvref_t<decltype(out)>::rank() - ur[I];
                    assert_same_extents(
                        bexts, slice_extents_from_left<rank>(out.extents()));
                    return out;

                } else if constexpr (bexts_t::rank() == 0) {
                    // change to const mdspan without broadcasting
                    return detail::const_view(std::get<I>(ios_mds));

                } else {
                    // broadcast to const mdspan
                    return broadcast_to(
                        std::get<I>(ios_mds),
                        compose_extents(bexts,
                                        slice_extents_from_right<ur[I]>(
                                            std::get<I>(ios_mds).extents())));
                }
            };

            return std::make_tuple(
                get_broadcasted.template operator()<Is>()...);
        }(std::make_index_sequence<sizeof...(ios)>{}),
        bexts);
}

template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr bool
can_broadcast(std::index_sequence<uranks...>,
              std::integer_sequence<bool, bcast...>, auto &&...ios) {
    if constexpr (((decltype(to_mdspan(ios))::rank() < uranks) || ...)) {
        return false;
    } else {
        return detail::compatible_shapes(
            std::integer_sequence<bool, bcast...>{},
            slice_extents_from_left<decltype(to_mdspan(ios))::rank() - uranks>(
                to_mdspan(ios).extents())...);
    }
}

} // namespace mdtensor::core
