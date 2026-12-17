/**
 * @file
 * @brief Extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "type/type.hpp"

namespace mdtensor::core {

[[nodiscard]] constexpr auto to_extents(auto &&shape) {
    using base_t = std::remove_cvref_t<decltype(shape)>;

    if constexpr (extents_c<base_t>) {
        // If the input is already an extents, just return it as-is
        return std::forward<decltype(shape)>(shape);

    } else if constexpr (core::integral_c<base_t>) {
        if (shape < base_t{0}) {
            throw std::invalid_argument("shape must be non-negative");
        }

        using index_t = std::make_unsigned_t<base_t>;

        return dextents<index_t, 1>{static_cast<index_t>(shape)};
    }
}

template <extents_c in_t>
[[nodiscard]] constexpr std::size_t extents_size(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;

    if constexpr (base_t::rank() == 0) {
        // NOTE: mdspan with rank 0 can capture a single element.
        return 1;

    } else if constexpr (base_t::rank_dynamic() == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return (base_t::static_extent(Is) * ...);
        }(std::make_index_sequence<base_t::rank()>{});

    } else {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return (static_cast<std::size_t>(in.extent(Is)) * ...);
        }(std::make_index_sequence<base_t::rank()>{});
    }
}

template <extents_c in_t>
[[nodiscard]] consteval bool is_always_same_extents() noexcept {
    return true;
}

template <extents_c in1_t, extents_c in2_t, extents_c... ins_t>
[[nodiscard]] consteval bool is_always_same_extents() noexcept {
    using base1_t = std::remove_cvref_t<in1_t>;
    using base2_t = std::remove_cvref_t<in2_t>;

    if constexpr (base1_t::rank() != base2_t::rank()) {
        return false;

    } else if constexpr (base1_t::rank_dynamic() != 0 ||
                         base2_t::rank_dynamic() != 0) {
        return false;

    } else if constexpr ([&]<std::size_t... Is>(std::index_sequence<Is...>) {
                             return ((base1_t::static_extent(Is) !=
                                      base2_t::static_extent(Is)) ||
                                     ...);
                         }(std::make_index_sequence<base1_t::rank()>{})) {
        return false;
    }

    if constexpr (sizeof...(ins_t) != 0) {
        return is_always_same_extents<in2_t, ins_t...>();

    } else {
        return true;
    }
}

template <extents_c in_t>
[[nodiscard]] consteval bool is_always_different_extents() noexcept {
    return false;
}

template <extents_c in1_t, extents_c in2_t, extents_c... ins_t>
[[nodiscard]] consteval bool is_always_different_extents() noexcept {
    using base1_t = std::remove_cvref_t<in1_t>;
    using base2_t = std::remove_cvref_t<in2_t>;

    if constexpr (base1_t::rank() != base2_t::rank()) {
        return true;

    } else if constexpr ([]<std::size_t... Is>(std::index_sequence<Is...>) {
                             return ((base1_t::static_extent(Is) !=
                                          base2_t::static_extent(Is) &&
                                      base1_t::static_extent(Is) != dyn &&
                                      base2_t::static_extent(Is) != dyn) ||
                                     ...);
                         }(std::make_index_sequence<base1_t::rank()>{})) {
        return true;
    }

    return (is_always_different_extents<in1_t, ins_t>() || ...) ||
           is_always_different_extents<in2_t, ins_t...>();
}

template <extents_c in_t>
[[nodiscard]] constexpr bool is_same_extents(in_t &&) noexcept {
    return true;
}

template <extents_c in1_t, extents_c in2_t, extents_c... ins_t>
[[nodiscard]] constexpr bool is_same_extents(in1_t &&in1, in2_t &&in2,
                                             ins_t &&...ins) noexcept {
    // NOTE: direct comparison of extents cannot catch rank difference.

    using base1_t = std::remove_cvref_t<in1_t>;
    using base2_t = std::remove_cvref_t<in2_t>;

    if constexpr (is_always_different_extents<base1_t, base2_t>()) {
        return false;
    }

    using index_t = std::common_type_t<typename base1_t::index_type,
                                       typename base2_t::index_type>;

    for (std::size_t i = 0; i < base1_t::rank(); i++) {
        if (static_cast<index_t>(in1.extent(i)) !=
            static_cast<index_t>(in2.extent(i))) {
            return false;
        }
    }

    if constexpr (sizeof...(ins_t) != 0) {
        return is_same_extents(in2, ins...);

    } else {
        return true;
    }
}

template <extents_c... ins_t>
    requires(sizeof...(ins_t) > 0)
constexpr void assert_same_extents(ins_t &&...ins) noexcept(
    is_always_same_extents<ins_t...>()) {

    static_assert(!is_always_different_extents<ins_t...>());

    if constexpr (!is_always_same_extents<ins_t...>()) {
        if (!is_same_extents(std::forward<ins_t>(ins)...)) {
            throw std::invalid_argument("Extents must match.");
        }
    }
}

namespace detail {

template <std::size_t offset, std::size_t rank, extents_c in_t>
struct slice_extents_type {
    using base_t = std::remove_cvref_t<in_t>;
    using index_t = typename base_t::index_type;

    static_assert(base_t::rank() >= offset + rank,
                  "Incompatible offset and rank for slicing.");

    template <std::size_t... Is>
    static auto make(std::index_sequence<Is...>)
        -> extents<index_t, base_t::static_extent(offset + Is)...>;

    using type = decltype(make(std::make_index_sequence<rank>{}));
};

} // namespace detail

template <std::size_t offset, std::size_t rank, extents_c in_t>
using slice_extents_type_t =
    typename detail::slice_extents_type<offset, rank, in_t>::type;

template <std::size_t rank, extents_c in_t>
using slice_extents_from_left_t = slice_extents_type_t<0, rank, in_t>;

template <std::size_t rank, extents_c in_t>
using slice_extents_from_right_t =
    slice_extents_type_t<std::remove_cvref_t<in_t>::rank() - rank, rank, in_t>;

template <std::size_t offset, std::size_t rank, extents_c in_t>
[[nodiscard]] constexpr auto slice_extents(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;
    using index_t = typename base_t::index_type;

    static_assert(base_t::rank() >= offset + rank,
                  "Incompatible offset and rank for slicing.");

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return extents<index_t, base_t::static_extent(offset + Is)...>{
            in.extent(offset + Is)...};
    }(std::make_index_sequence<rank>{});
}

template <std::size_t rank, extents_c in_t>
[[nodiscard]] constexpr auto slice_extents_from_left(in_t &&in) noexcept {
    return slice_extents<0, rank>(std::forward<in_t>(in));
}

template <std::size_t rank, extents_c in_t>
[[nodiscard]] constexpr auto slice_extents_from_right(in_t &&in) noexcept {
    return slice_extents<std::remove_cvref_t<in_t>::rank() - rank, rank>(
        std::forward<in_t>(in));
}

template <extents_c in1_t, extents_c in2_t, extents_c... ins_t>
[[nodiscard]] constexpr auto compose_extents(in1_t &&in1, in2_t &&in2,
                                             ins_t &&...ins) noexcept {
    using base1_t = std::remove_cvref_t<in1_t>;
    using base2_t = std::remove_cvref_t<in2_t>;
    using index_t = std::common_type_t<typename base1_t::index_type,
                                       typename base2_t::index_type>;

    const auto cexts =
        [&]<std::size_t... Is, std::size_t... Js>(std::index_sequence<Is...>,
                                                  std::index_sequence<Js...>) {
            return extents<index_t, base1_t::static_extent(Is)...,
                           base2_t::static_extent(Js)...>{
                static_cast<index_t>(in1.extent(Is))...,
                static_cast<index_t>(in2.extent(Js))...};
        }(std::make_index_sequence<base1_t::rank()>{},
          std::make_index_sequence<base2_t::rank()>{});

    if constexpr (sizeof...(ins_t) == 0) {
        return cexts;

    } else {
        return compose_extents(cexts, std::forward<ins_t>(ins)...);
    }
}

namespace {

template <extents_c in_t>
[[nodiscard]] constexpr auto expand_extents_dims_impl_(in_t &&in,
                                                       std::index_sequence<>) {
    return std::forward<in_t>(in);
}

template <extents_c in_t, std::size_t axis, std::size_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims_impl_(in_t &&in, std::index_sequence<axis, axes...>) {
    // NOTE: this function requires ordered axes and does not check duplicates.

    using base_t = std::remove_cvref_t<in_t>;

    return expand_extents_dims_impl_(
        compose_extents(slice_extents_from_left<axis>(std::forward<in_t>(in)),
                        extents<uint8_t, 1>{},
                        slice_extents_from_right<base_t::rank() - axis>(
                            std::forward<in_t>(in))),
        std::index_sequence<axes...>{});
}

} // namespace

template <std::integral index_t>
[[nodiscard]] constexpr index_t bounding_index(index_t index,
                                               const std::size_t &bound) {
    if constexpr (std::is_signed_v<index_t>) {
        if (index < index_t{0}) {
            index = static_cast<index_t>(bound + 1 -
                                         static_cast<std::size_t>(-index));
        }
    }

    if (index < index_t{0} || bound < static_cast<std::size_t>(index)) {
        throw std::out_of_range(
            "Index is out of bounds: " + std::to_string(index) +
            " is not in [0, " + std::to_string(bound) + ").");
    }

    return index;
}

template <std::integral in_t, in_t... ins, typename compare_t>
[[nodiscard]] consteval auto
get_sorted_array(std::integer_sequence<in_t, ins...>,
                 compare_t compare) noexcept {
    auto arr = std::array{ins...};
    std::sort(arr.begin(), arr.end(), compare);
    return arr;
}

template <std::size_t rank, std::integral axes_t, axes_t... axes,
          typename compare_t>
[[nodiscard]] consteval auto
get_sorted_axes(std::integer_sequence<axes_t, axes...>,
                compare_t compare) noexcept {
    constexpr auto arr =
        get_sorted_array(std::index_sequence<static_cast<std::size_t>(
                             bounding_index<axes_t>(axes, rank - 1))...>{},
                         compare);

    if constexpr (1 < arr.size()) {
        static_assert(
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return ((arr[Is] != arr[Is + 1]) && ...);
            }(std::make_index_sequence<arr.size() - 1>{}),
            "Duplicate axes are not allowed.");
    }

    return arr;
}

template <extents_c in_t, std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims(in_t &&in, std::integer_sequence<axes_t, axes...>) {
    using base_t = std::remove_cvref_t<in_t>;

    constexpr auto axes_sorted =
        get_sorted_axes<base_t::rank() + sizeof...(axes)>(
            std::integer_sequence<axes_t, axes...>{}, std::less<std::size_t>{});

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return expand_extents_dims_impl_(
            std::forward<in_t>(in), std::index_sequence<axes_sorted[Is]...>{});
    }(std::make_index_sequence<axes_sorted.size()>{});
}

} // namespace mdtensor::core
