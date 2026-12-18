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
#include <utility>
#include <vector>

#include "bool_buffer.hpp"

// The Kokkos single header may already provide mdarray and mdspan.
#ifndef MDARRAY_HPP_
#include <mdspan/mdarray.hpp>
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

namespace stdex = ::MDSPAN_IMPL_STANDARD_NAMESPACE;
namespace stdex_proposed = stdex::MDSPAN_IMPL_PROPOSED_NAMESPACE;

constexpr auto dynamic_extent = stdex::dynamic_extent;
constexpr auto dyn = dynamic_extent;
constexpr auto full_extent = stdex::full_extent;

template <typename IndexType, std::size_t... Extents>
using extents = stdex::extents<IndexType, Extents...>;

template <typename IndexType, std::size_t Rank>
using dextents = stdex::dextents<IndexType, Rank>;

template <std::size_t Rank, class IndexType = std::size_t>
using dims = stdex::dims<Rank, IndexType>;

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
class mdarray : public stdex_proposed::mdarray<ElementType, Extents,
                                               LayoutPolicy, Container> {
  public:
    using base_type =
        stdex_proposed::mdarray<ElementType, Extents, LayoutPolicy, Container>;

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

    // Keep mdtensor's values-first syntax. mdspan 5.3 takes the shape
    // before the container and no longer accepts trailing dimensions.
    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&,
                                         const container_type &, Alloc &&...>)
    constexpr explicit mdarray(const container_type &values, Shape &&shape,
                               Alloc &&...alloc)
        : base_type(std::forward<Shape>(shape), values,
                    std::forward<Alloc>(alloc)...) {}

    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&, container_type &&,
                                         Alloc &&...>)
    constexpr explicit mdarray(container_type &&values, Shape &&shape,
                               Alloc &&...alloc)
        : base_type(std::forward<Shape>(shape), std::move(values),
                    std::forward<Alloc>(alloc)...) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type,
                                    const container_type &>)
    constexpr explicit mdarray(const container_type &values, Sizes... sizes)
        : base_type(extents_type(sizes...), values) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type, container_type &&>)
    constexpr explicit mdarray(container_type &&values, Sizes... sizes)
        : base_type(extents_type(sizes...), std::move(values)) {}
};

} // namespace core
} // namespace mdtensor
