/**
 * @file
 * @brief Transpose utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../core/core.hpp"

namespace mdtensor {

namespace detail {

// Validate even identity permutations of scalars and vectors.
template <typename Input, std::integral I, I... axes>
consteval bool transpose_axes(std::integer_sequence<I, axes...>) {
    constexpr auto rank =
        decltype(core::to_mdspan(std::declval<Input>()))::rank();
    if constexpr (sizeof...(axes) == 0) {
        return true;
    } else if constexpr (sizeof...(axes) != rank) {
        return false;
    } else {
        std::array<bool, rank> seen{};
        for (const auto axis : std::array<I, rank>{axes...}) {
            if (core::cmp_less(axis, -static_cast<std::ptrdiff_t>(rank)) ||
                core::cmp_greater_equal(axis, rank)) {
                return false;
            }
            const auto i = core::detail::normalize_index(axis, rank - 1);
            if (seen[i]) {
                return false;
            }
            seen[i] = true;
        }
        return true;
    }
}

} // namespace detail

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto transpose(core::detail::borrowed_source auto &&in,
                                       std::integer_sequence<axes_t, axes...>)
    requires(detail::transpose_axes<decltype(in)>(
        std::integer_sequence<axes_t, axes...>{}))
{
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = decltype(in_mds);
    constexpr std::size_t rank = in_mds_t::rank();

    if constexpr (rank < 2) {
        return in_mds;
    } else {
        if (!in_mds.is_strided()) {
            throw std::invalid_argument("transpose requires a strided view.");
        }

        constexpr auto axes_arr = [] {
            if constexpr (sizeof...(axes) == 0) {
                std::array<std::size_t, rank> reversed{};
                for (std::size_t i = 0; i < rank; ++i) {
                    reversed[i] = rank - 1 - i;
                }
                return reversed;
            } else {
                return std::array{
                    core::detail::normalize_index(axes, rank - 1)...};
            }
        }();

        const auto new_extents =
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return core::extents<typename in_mds_t::index_type,
                                     in_mds_t::static_extent(axes_arr[Is])...>{
                    in_mds.extent(axes_arr[Is])...};
            }(std::make_index_sequence<axes_arr.size()>{});

        const auto new_strides =
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::array<typename in_mds_t::index_type, rank>{
                    in_mds.stride(axes_arr[Is])...};
            }(std::make_index_sequence<axes_arr.size()>{});

        return core::detail::remap_strides<axes_arr>(in_mds, new_extents,
                                                      new_strides);
    }
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto transpose(core::detail::borrowed_source auto &&in)
    requires(detail::transpose_axes<decltype(in)>(
        std::integer_sequence<std::int64_t, axes...>{}))
{
    return transpose(std::forward<decltype(in)>(in),
                     std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor
