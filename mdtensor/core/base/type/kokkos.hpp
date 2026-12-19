/**
 * @file
 * @brief Kokkos type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../checked_cast.hpp"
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

// Validate the partial products that become strides, even for an empty
// matrix. A left layout builds prefix products, a right layout suffixes.
template <typename Layout>
inline constexpr bool left_order_v = std::same_as<Layout, stdex::layout_left>;

template <std::size_t P>
inline constexpr bool left_order_v<stdex::layout_left_padded<P>> = true;

template <typename Index, typename Layout = stdex::layout_right, typename E>
[[nodiscard]] constexpr std::size_t checked_size(const E &shape) {
    constexpr auto limit = static_cast<std::uintmax_t>(
        std::numeric_limits<Index>::max());
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    constexpr auto bound = limit < max_size ? limit : max_size;
    std::size_t size = 1;
    if constexpr (std::same_as<Layout, stdex::layout_stride>) {
        // An explicit mapping has no implied dense strides.
        for (std::size_t i = 0; i < E::rank(); ++i) {
            if (shape.extent(i) == 0) {
                size = 0;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < E::rank(); ++i) {
        const auto axis = left_order_v<Layout> ? i : E::rank() - 1 - i;
        const auto n = shape.extent(axis);
        if constexpr (std::is_signed_v<typename E::index_type>) {
            if (n < 0) {
                throw std::invalid_argument("Negative extent.");
            }
        }
        // A zero-length axis does not waive the range of the other axes.
        if (static_cast<std::uintmax_t>(n) > (size ? bound / size : bound)) {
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

  private:
    using index_t = typename extents_type::index_type;
    static_assert(
        extents_type::rank_dynamic() != 0 ||
            detail::checked_size<std::size_t, LayoutPolicy>(extents_type{}) <=
                static_cast<std::uintmax_t>(std::numeric_limits<index_t>::max()),
        "Static tensor size exceeds the index range.");

    // Let the ordinary copy operations handle std::ref and std::cref of
    // this exact type. The forwarding overloads expect a shape or mapping.
    template <typename T>
    static constexpr bool same_owner =
        std::same_as<std::remove_cvref_t<std::unwrap_ref_decay_t<T>>, mdarray>;

    // Unary + unwraps integral_constant without first narrowing to index_t.
    template <typename Size>
    static constexpr index_t dimension(Size size) {
        const auto n = +size;
        if constexpr (std::is_signed_v<decltype(n)>) {
            if (n < 0) {
                throw std::invalid_argument("Negative extent.");
            }
        }
        if constexpr (std::is_floating_point_v<decltype(n)>) {
            if (!integer_castable<index_t>(n)) {
                throw std::length_error("Extent exceeds the index range.");
            }
            if (static_cast<index_t>(n) != n) {
                throw std::invalid_argument("Fractional extent.");
            }
        } else if (static_cast<std::uintmax_t>(n) >
                   static_cast<std::uintmax_t>(
                       std::numeric_limits<index_t>::max())) {
            throw std::length_error("Extent exceeds the index range.");
        }
        return static_cast<index_t>(n);
    }

    template <typename... Sizes>
    static constexpr extents_type dimensions(Sizes... sizes) {
        const std::array<index_t, sizeof...(Sizes)> axes{dimension(sizes)...};
        if constexpr (sizeof...(Sizes) == extents_type::rank()) {
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const auto fixed = extents_type::static_extent(i);
                if (fixed != dyn && fixed != static_cast<std::size_t>(axes[i])) {
                    throw std::invalid_argument("Static extent mismatch.");
                }
            }
        }
        return extents_type(axes);
    }

    template <typename Shape>
    static constexpr extents_type shape_of(const Shape &shape) {
        if constexpr (std::same_as<Shape, extents_type>) {
            return shape;
        } else if constexpr (requires { shape.extent(0); }) {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return dimensions(shape.extent(I)...);
            }(std::make_index_sequence<extents_type::rank()>{});
        } else if constexpr (requires { shape[0]; }) {
            // An implicitly convertible std::array/span holds dynamic axes.
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return dimensions(shape[I]...);
            }(std::make_index_sequence<extents_type::rank_dynamic()>{});
        } else {
            return shape;
        }
    }

    template <typename T>
    static constexpr bool too_small(const T &arg, std::size_t required) {
        if constexpr (std::same_as<T, container_type> ||
                      (std::is_convertible_v<const T &, container_type> &&
                       requires { arg.size(); })) {
            return arg.size() < required;
        }
        return false; // Allocator argument.
    }

    // Padded mappings can require more storage than the logical product.
    template <typename Shape>
    static constexpr std::size_t required_storage(const Shape &shape) {
        if constexpr (requires { shape.required_span_size(); }) {
            (void)detail::checked_size<index_t, LayoutPolicy>(
                shape_of(shape.extents()));
            if constexpr (std::same_as<LayoutPolicy, stdex::layout_stride> &&
                          extents_type::rank() > 0 &&
                          !std::same_as<Shape, typename base_type::mapping_type>) {
                // Span size cannot expose narrowing on singleton or empty
                // axes. Validate the original strides before conversion.
                for (std::size_t i = 0; i < extents_type::rank(); ++i) {
                    const auto stride = shape.stride(i);
                    if (stride <= 0) {
                        throw std::invalid_argument("Nonpositive stride.");
                    }
                    if (static_cast<std::uintmax_t>(stride) >
                        static_cast<std::uintmax_t>(
                            std::numeric_limits<index_t>::max())) {
                        throw std::length_error(
                            "Stride exceeds the index range.");
                    }
                }
            }
            return dimension(shape.required_span_size());
        } else {
            const auto exts = shape_of(shape);
            const auto count = detail::checked_size<index_t, LayoutPolicy>(exts);
            if constexpr (std::same_as<LayoutPolicy, stdex::layout_right> ||
                          std::same_as<LayoutPolicy, stdex::layout_left>) {
                return count;
            } else {
                using mapping_t = typename base_type::mapping_type;
                return dimension(mapping_t(exts).required_span_size());
            }
        }
    }

    // Validate before Kokkos can allocate or take ownership of the buffer.
    template <typename Shape, typename... Args>
    static constexpr decltype(auto) checked(Shape &&shape, const Args &...args) {
        if constexpr (requires { shape.mapping(); shape.container(); }) {
            checked(shape.mapping(), shape.container());
        } else {
            [[maybe_unused]] const auto required = required_storage(shape);
            if ((too_small(args, required) || ...)) {
                throw std::length_error("Insufficient tensor storage.");
            }
            if constexpr (requires { std::tuple_size<container_type>::value; }) {
                if (required > std::tuple_size_v<container_type>) {
                    throw std::length_error("Insufficient static storage.");
                }
            }
        }
        return std::forward<Shape>(shape);
    }

  public:
    constexpr mdarray() = default;
    constexpr mdarray(const mdarray &) = default;
    constexpr mdarray(mdarray &&) = default;

    constexpr mdarray &operator=(const mdarray &) = default;
    constexpr mdarray &operator=(mdarray &&) = default;

    // An inherited base assignment can implicitly convert the source mapping
    // before validation. Check the original axes and span before any move.
    template <typename Other>
        requires(!same_owner<Other> && std::is_assignable_v<base_type &, Other &&>)
    constexpr mdarray &operator=(Other &&src) {
        if constexpr (std::is_rvalue_reference_v<Other &&> && requires {
                          src.mapping();
                          { src.container() } -> std::same_as<container_type &>;
                      }) {
            // Kokkos's converting constructor takes const&, even for rvalues.
            checked(src.mapping(), src.container());
            const typename base_type::mapping_type map(src.mapping());
            base_type::operator=(base_type(map, std::move(src.container())));
        } else {
            // Includes assignment from an extents or mapping object.
            base_type::operator=(checked(std::forward<Other>(src)));
        }
        return *this;
    }

    // Storage may include padding or a caller-supplied spare tail. Its length
    // need not even fit index_t, whereas the logical size was checked above.
    [[nodiscard]] constexpr index_t size() const noexcept {
        std::size_t count = 1;
        for (std::size_t i = 0; i < extents_type::rank(); ++i) {
            count *= static_cast<std::size_t>(this->extent(i));
        }
        return static_cast<index_t>(count);
    }

    template <typename Shape, typename... Args>
        requires(!(sizeof...(Args) == 0 && same_owner<Shape>) &&
                 !(std::is_convertible_v<Shape, index_t> &&
                   (std::is_convertible_v<Args, index_t> && ...)) &&
                 std::is_constructible_v<base_type, Shape &&, Args &&...>)
    constexpr explicit mdarray(Shape &&shape, Args &&...args)
        : base_type(checked(std::forward<Shape>(shape), args...),
                    std::forward<Args>(args)...) {}

    template <typename... Sizes>
        requires(sizeof...(Sizes) > 0 &&
                 (std::is_convertible_v<Sizes, index_t> && ...) &&
                 std::is_constructible_v<base_type, Sizes...> &&
                 std::is_constructible_v<extents_type, Sizes...> &&
                 std::is_constructible_v<base_type, extents_type>)
    constexpr explicit mdarray(Sizes... sizes)
        : mdarray(dimensions(sizes...)) {}

    // Keep mdtensor's values-first syntax. mdspan 5.3 takes the shape
    // before the container and no longer accepts trailing dimensions.
    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&,
                                         const container_type &, Alloc &&...>)
    constexpr explicit mdarray(const container_type &values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), values,
                  std::forward<Alloc>(alloc)...) {}

    template <typename Shape, typename... Alloc>
        requires(std::is_constructible_v<base_type, Shape &&, container_type &&,
                                         Alloc &&...>)
    constexpr explicit mdarray(container_type &&values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), std::move(values),
                  std::forward<Alloc>(alloc)...) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type,
                                    const container_type &>)
    constexpr explicit mdarray(const container_type &values, Sizes... sizes)
        : mdarray(dimensions(sizes...), values) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type, container_type &&>)
    constexpr explicit mdarray(container_type &&values, Sizes... sizes)
        : mdarray(dimensions(sizes...), std::move(values)) {}
};

} // namespace core
} // namespace mdtensor
