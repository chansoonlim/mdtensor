/**
 * @file
 * @brief Kokkos type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <type_traits>
#include <vector>

#include "bool_buffer.hpp"

// TODO: Remove when C++23 std::mdspan supports
#ifndef _MDSPAN_SINGLE_HEADER_INCLUDE_GUARD_ // for godbolt test
#include <experimental/mdarray>
#include <experimental/mdspan>
#endif

namespace mdtensor {

// TODO: move to other header
#if defined(__GNUC__) && !defined(__llvm__) && !defined(__INTEL_COMPILER)
#define REAL_GCC __GNUC__ // probably
#endif

// TODO: modify under define
#if defined(_OPENMP) && defined(REAL_GCC)
#define MDTENSOR_USE_OPENMP
#endif

namespace core {

namespace stdex = std::experimental;

constexpr auto dynamic_extent = stdex::dynamic_extent;
constexpr auto dyn = dynamic_extent;
constexpr auto full_extent = stdex::full_extent;

template <typename IndexType, std::size_t... Extents>
using extents = stdex::extents<IndexType, Extents...>;

template <typename IndexType, std::size_t Rank>
using dextents = stdex::dextents<IndexType, Rank>;

// NOTE: dims will be included in C++23
// (https://en.cppreference.com/w/cpp/container/mdspan/extents)
template <std::size_t Rank, class IndexType = std::size_t>
using dims = dextents<IndexType, Rank>;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = stdex::layout_right,
          typename AccessorPolicy = stdex::default_accessor<ElementType>>
using mdspan =
    stdex::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = stdex::layout_right,
          typename Container =
              std::conditional_t<std::is_same_v<ElementType, bool>, bool_buffer,
                                 std::vector<ElementType>>>
class mdarray
    : public stdex::mdarray<ElementType, Extents, LayoutPolicy, Container> {
  public:
    using base_type =
        stdex::mdarray<ElementType, Extents, LayoutPolicy, Container>;

    using container_type = typename base_type::container_type;
    using extents_type = typename base_type::extents_type;

    using base_type::operator=;

  public:
    constexpr mdarray() = default;
    constexpr mdarray(const mdarray &) = default;
    constexpr mdarray(mdarray &&) = default;

    constexpr mdarray &operator=(const mdarray &) = default;
    constexpr mdarray &operator=(mdarray &&) = default;

  public:
    template <typename... Args>
        requires(sizeof...(Args) > 0 &&
                 !(sizeof...(Args) == 1 &&
                   (std::is_same_v<std::remove_cvref_t<Args>, mdarray> ||
                    ...)) &&
                 std::is_constructible_v<base_type, Args &&...>)
    constexpr explicit mdarray(Args &&...args) noexcept(
        std::is_nothrow_constructible_v<base_type, Args &&...>)
        : base_type(std::forward<Args>(args)...) {}

    template <typename... Args>
        requires(std::is_constructible_v<base_type, const container_type &,
                                         Args &&...>)
    constexpr explicit mdarray(
        const container_type &values,
        Args &&...args) noexcept(std::
                                     is_nothrow_constructible_v<
                                         base_type, const container_type &,
                                         Args &&...>)
        : base_type(values, std::forward<Args>(args)...) {}

    template <typename... Args>
        requires(
            std::is_constructible_v<base_type, container_type &&, Args &&...>)
    constexpr explicit mdarray(
        container_type &&values,
        Args &&...args) noexcept(std::is_nothrow_constructible_v<base_type,
                                                                 container_type
                                                                     &&,
                                                                 Args &&...>)
        : base_type(std::move(values), std::forward<Args>(args)...) {}
};

} // namespace core
} // namespace mdtensor
