/**
 * @file
 * @brief Extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "comparison.hpp"
#include "type/type.hpp"

namespace mdtensor::core {

[[nodiscard]] constexpr auto to_extents(const extents_c auto &shape) noexcept {
    return shape;
}

template <std::integral value_t>
    requires(!bool_c<value_t>)
[[nodiscard]] constexpr auto to_extents(const value_t &shape) {
    if constexpr (std::is_signed_v<value_t>) {
        if (shape < 0) {
            throw std::invalid_argument("shape must be non-negative");
        }
    }

    using index_t = std::make_unsigned_t<value_t>;

    return dextents<index_t, 1>{static_cast<index_t>(shape)};
}

template <class T>
concept shape_c = requires(const T &shape) { core::to_extents(shape); };

// A derived shape can combine individually small axes into a much larger
// dense result. Keep its static dimensions, widening only the index type.
template <std::size_t Rank, typename... Indices>
using derived_index_t = std::conditional_t<
    (Rank > 1 && std::numeric_limits<std::common_type_t<Indices...>>::digits <
                     std::numeric_limits<std::size_t>::digits),
    std::size_t, std::common_type_t<Indices...>>;

template <extents_c in_t>
[[nodiscard]] constexpr std::size_t extents_size(const in_t &in) {
    return detail::checked_size<std::size_t>(in);
}

template <extents_c first_t, extents_c... rest_t>
[[nodiscard]] consteval bool is_always_different_extents() noexcept {
    using base_t = std::remove_cvref_t<first_t>;

    if constexpr (((base_t::rank() != std::remove_cvref_t<rest_t>::rank()) ||
                   ...)) {
        return true;

    } else {
        for (std::size_t i = 0; i < base_t::rank(); i++) {
            std::size_t known = dyn;

            for (auto n : {base_t::static_extent(i),
                           std::remove_cvref_t<rest_t>::static_extent(i)...}) {
                if (n == dyn) {
                    continue;

                } else if (known != dyn && known != n) {
                    return true;
                }

                known = n;
            }
        }

        return false;
    }
}

template <extents_c... ins_t>
    requires(sizeof...(ins_t) > 0)
[[nodiscard]] consteval bool is_always_same_extents() noexcept {
    constexpr bool all_static =
        ((std::remove_cvref_t<ins_t>::rank_dynamic() == 0) && ...);

    return sizeof...(ins_t) == 1 ||
           (all_static && !is_always_different_extents<ins_t...>());
}

template <extents_c first_t, extents_c... rest_t>
[[nodiscard]] constexpr bool is_same_extents(const first_t &first,
                                             const rest_t &...rest) noexcept {
    if constexpr (((first_t::rank() != rest_t::rank()) || ...)) {
        return false;

    } else {
        for (std::size_t i = 0; i < first_t::rank(); i++) {
            if (!(cmp_equal(first.extent(i), rest.extent(i)) && ...)) {
                return false;
            }
        }

        return true;
    }
}

template <extents_c... ins_t>
    requires(sizeof...(ins_t) > 0)
constexpr void assert_same_extents(const ins_t &...ins) noexcept(
    is_always_same_extents<ins_t...>()) {
    static_assert(!is_always_different_extents<ins_t...>());

    if constexpr (!is_always_same_extents<ins_t...>()) {
        if (!is_same_extents(ins...)) {
            throw std::invalid_argument("Extents must match.");
        }
    }
}

template <std::size_t offset, std::size_t rank, extents_c in_t>
    requires(offset <= in_t::rank() && rank <= in_t::rank() - offset)
[[nodiscard]] constexpr auto slice_extents(const in_t &in) noexcept {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return extents<typename in_t::index_type,
                       in_t::static_extent(offset + Is)...>{
            in.extent(offset + Is)...};
    }(std::make_index_sequence<rank>{});
}

template <std::size_t rank, extents_c in_t>
    requires(rank <= in_t::rank())
[[nodiscard]] constexpr auto slice_extents_from_left(const in_t &in) noexcept {
    return slice_extents<0, rank>(in);
}

template <std::size_t rank, extents_c in_t>
    requires(rank <= in_t::rank())
[[nodiscard]] constexpr auto slice_extents_from_right(const in_t &in) noexcept {
    return slice_extents<in_t::rank() - rank, rank>(in);
}

template <std::size_t offset, std::size_t rank, extents_c in_t>
using slice_extents_type_t =
    decltype(slice_extents<offset, rank>(std::declval<in_t>()));

template <std::size_t rank, extents_c in_t>
using slice_extents_from_left_t =
    decltype(slice_extents_from_left<rank>(std::declval<in_t>()));

template <std::size_t rank, extents_c in_t>
using slice_extents_from_right_t =
    decltype(slice_extents_from_right<rank>(std::declval<in_t>()));

template <extents_c in1_t, extents_c in2_t, extents_c... rest_t>
[[nodiscard]] constexpr auto compose_extents(const in1_t &in1, const in2_t &in2,
                                             const rest_t &...rest) noexcept {
    using index_t =
        derived_index_t<in1_t::rank() + in2_t::rank(),
                        typename in1_t::index_type, typename in2_t::index_type>;

    const auto cexts =
        [&]<std::size_t... Is, std::size_t... Js>(std::index_sequence<Is...>,
                                                  std::index_sequence<Js...>) {
            return extents<index_t, in1_t::static_extent(Is)...,
                           in2_t::static_extent(Js)...>{
                static_cast<index_t>(in1.extent(Is))...,
                static_cast<index_t>(in2.extent(Js))...};
        }(std::make_index_sequence<in1_t::rank()>{},
          std::make_index_sequence<in2_t::rank()>{});

    if constexpr (sizeof...(rest_t) == 0) {
        return cexts;

    } else {
        return compose_extents(cexts, rest...);
    }
}

namespace detail {

template <extents_c in_t>
[[nodiscard]] constexpr auto
expand_extents_dims_impl(const in_t &in, std::index_sequence<>) noexcept {
    return in;
}

template <extents_c in_t, std::size_t axis, std::size_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims_impl(const in_t &in,
                         std::index_sequence<axis, axes...>) noexcept {
    using unit_t = extents<typename in_t::index_type, 1>;

    const auto expanded =
        compose_extents(slice_extents_from_left<axis>(in), unit_t{},
                        slice_extents_from_right<in_t::rank() - axis>(in));

    return expand_extents_dims_impl(expanded, std::index_sequence<axes...>{});
}

template <std::integral index_t>
[[nodiscard]] constexpr std::size_t normalize_index(const index_t &index,
                                                    const std::size_t &bound) {
    if (index >= 0 && cmp_less_equal(index, bound)) {
        return static_cast<std::size_t>(index);
    }

    if constexpr (std::is_signed_v<index_t>) {
        if (index < 0) {
            const auto distance = -(index + 1);

            if (cmp_less_equal(distance, bound)) {
                return bound - static_cast<std::size_t>(distance);
            }
        }
    }

    throw std::out_of_range("Index " + std::to_string(index) +
                            " is out of range for inclusive bound " +
                            std::to_string(bound) + ".");
}

} // namespace detail

template <std::integral index_t>
[[nodiscard]] constexpr index_t bounding_index(const index_t &index,
                                               const std::size_t &bound) {
    const auto normalized = detail::normalize_index(index, bound);

    if (cmp_greater(normalized, std::numeric_limits<index_t>::max())) {
        throw std::out_of_range("Normalized index does not fit in index_t.");
    }

    return static_cast<index_t>(normalized);
}

template <std::integral value_t, value_t... values, typename compare_t>
[[nodiscard]] consteval auto
get_sorted_array(std::integer_sequence<value_t, values...>,
                 compare_t compare) noexcept {
    auto arr = std::array<value_t, sizeof...(values)>{values...};
    std::sort(arr.begin(), arr.end(), compare);
    return arr;
}

template <std::size_t rank, std::integral value_t, value_t... axes,
          typename compare_t>
[[nodiscard]] consteval auto
get_sorted_axes(std::integer_sequence<value_t, axes...>,
                compare_t compare) noexcept {
    static_assert(rank > 0 || sizeof...(axes) == 0);

    constexpr auto normalized =
        std::index_sequence<detail::normalize_index(axes, rank - 1)...>{};

    constexpr auto ordered = get_sorted_array(normalized, std::less<>{});

    static_assert(std::adjacent_find(ordered.begin(), ordered.end()) ==
                      ordered.end(),
                  "Duplicate axes are not allowed.");

    if constexpr (std::same_as<compare_t, std::less<>>) {
        return ordered;

    } else {
        return get_sorted_array(normalized, compare);
    }
}

template <extents_c in_t, std::integral value_t, value_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims(const in_t &in,
                    std::integer_sequence<value_t, axes...> dims) noexcept {
    constexpr auto sorted =
        get_sorted_axes<in_t::rank() + sizeof...(axes)>(dims, std::less<>{});

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return detail::expand_extents_dims_impl(
            in, std::index_sequence<sorted[Is]...>{});
    }(std::make_index_sequence<sizeof...(axes)>{});
}

} // namespace mdtensor::core
