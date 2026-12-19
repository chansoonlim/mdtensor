/**
 * @file
 * @brief Kokkos type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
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

namespace detail {

// Validate before constructing a dense Kokkos mapping. Its span size is
// computed in index_type, which may be narrower than size_t.
template <typename Index, typename E>
[[nodiscard]] constexpr std::size_t checked_size(const E &shape) {
    constexpr auto limit = static_cast<std::uintmax_t>(
        std::numeric_limits<Index>::max());
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    constexpr auto bound = limit < max_size ? limit : max_size;
    std::size_t size = 1;
    for (std::size_t i = E::rank(); i > 0; --i) {
        const auto n = shape.extent(i - 1);
        if constexpr (std::is_signed_v<typename E::index_type>) {
            if (n < 0) {
                throw std::invalid_argument("Negative extent.");
            }
        }
        if (size && static_cast<std::uintmax_t>(n) > bound / size) {
            throw std::length_error("Tensor size exceeds the index range.");
        }
        size *= static_cast<std::size_t>(n);
    }
    return size;
}

} // namespace detail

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

  private:
    using index_t = typename extents_type::index_type;
    static_assert(extents_type::rank_dynamic() != 0 ||
                      detail::checked_size<std::size_t>(extents_type{}) <=
                          static_cast<std::uintmax_t>(
                              std::numeric_limits<index_t>::max()),
                  "Static tensor size exceeds the index range.");

    template <typename T>
    static constexpr decltype(auto) checked(T &&arg) {
        using arg_t = std::remove_cvref_t<T>;
        if constexpr (std::same_as<arg_t, extents_type>) {
            (void)detail::checked_size<index_t>(arg);
        } else if constexpr (std::same_as<arg_t, typename base_type::mapping_type>) {
            (void)detail::checked_size<index_t>(arg.extents());
        }
        return std::forward<T>(arg);
    }

    template <typename... Sizes>
    static constexpr extents_type dimensions(Sizes... sizes) {
        if constexpr ((std::is_integral_v<Sizes> && ...)) {
            if (((sizes < 0) || ...)) {
                throw std::invalid_argument("Negative extent.");
            }
            constexpr auto max = std::numeric_limits<index_t>::max();
            if (((static_cast<std::uintmax_t>(sizes) >
                  static_cast<std::uintmax_t>(max)) || ...)) {
                throw std::length_error("Extent exceeds the index range.");
            }
        }
        return checked(extents_type(sizes...));
    }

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
                 !(std::is_integral_v<std::remove_cvref_t<Args>> && ...) &&
                 std::is_constructible_v<base_type, Args &&...>)
    constexpr explicit mdarray(Args &&...args)
        : base_type(checked(std::forward<Args>(args))...) {}

    template <std::integral... Sizes>
        requires(sizeof...(Sizes) > 0 &&
                 std::is_constructible_v<base_type, Sizes...> &&
                 std::is_constructible_v<extents_type, Sizes...> &&
                 std::is_constructible_v<base_type, extents_type>)
    constexpr explicit mdarray(Sizes... sizes)
        : base_type(dimensions(sizes...)) {}

    // Keep mdtensor's values-first syntax. mdspan 5.3 takes the shape
    // before the container and no longer accepts trailing dimensions.
    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&,
                                         const container_type &, Alloc &&...>)
    constexpr explicit mdarray(const container_type &values, Shape &&shape,
                               Alloc &&...alloc)
        : base_type(checked(std::forward<Shape>(shape)), values,
                    std::forward<Alloc>(alloc)...) {}

    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&, container_type &&,
                                         Alloc &&...>)
    constexpr explicit mdarray(container_type &&values, Shape &&shape,
                               Alloc &&...alloc)
        : base_type(checked(std::forward<Shape>(shape)), std::move(values),
                    std::forward<Alloc>(alloc)...) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type,
                                    const container_type &>)
    constexpr explicit mdarray(const container_type &values, Sizes... sizes)
        : base_type(dimensions(sizes...), values) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type, container_type &&>)
    constexpr explicit mdarray(container_type &&values, Sizes... sizes)
        : base_type(dimensions(sizes...), std::move(values)) {}
};

} // namespace core
} // namespace mdtensor
