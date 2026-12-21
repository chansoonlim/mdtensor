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
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "../checked_cast.hpp"
#include "../floating.hpp"
#include "bool_buffer.hpp"

// mdtensor uses operator() in every language mode. Leave Kokkos's C++23
// multidimensional operator[] setting intact for code that uses both.
#ifndef MDSPAN_USE_PAREN_OPERATOR
#define MDSPAN_USE_PAREN_OPERATOR 1
#elif !MDSPAN_USE_PAREN_OPERATOR
#error                                                                         \
    "Define MDSPAN_USE_PAREN_OPERATOR=1 before including Kokkos mdspan in every translation unit"
#endif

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

template <typename Container>
inline constexpr std::size_t fixed_span_size = std::dynamic_extent;

template <typename T, std::size_t N>
inline constexpr std::size_t fixed_span_size<std::span<T, N>> = N;

// Validate the partial products that become strides, even for an empty
// matrix. A left layout builds prefix products, a right layout suffixes.
template <typename Layout>
inline constexpr bool left_order_v = std::same_as<Layout, stdex::layout_left>;

template <std::size_t P>
inline constexpr bool left_order_v<stdex::layout_left_padded<P>> = true;

template <typename Index, typename Layout = stdex::layout_right,
          bool CheckSpan = true, typename E>
[[nodiscard]] constexpr std::size_t checked_size(const E &shape) {
    constexpr auto limit =
        static_cast<std::uintmax_t>(std::numeric_limits<Index>::max());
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
    // layout_right builds strides in reverse, but Kokkos 5.3 computes
    // required_span_size in forward order. A trailing zero can hide
    // signed overflow in that calculation. Model the narrowing at each
    // step, e.g. uint16_t promotes to int and wraps on assignment.
    using promoted = decltype(+Index{});
    if constexpr (CheckSpan && std::same_as<Layout, stdex::layout_right> &&
                  E::rank() >= 3 && std::is_signed_v<promoted>) {
        if (size == 0) {
            promoted prefix = 1;
            for (std::size_t i = 0; i < E::rank() && shape.extent(i); ++i) {
                const auto n = static_cast<promoted>(shape.extent(i));
                if (prefix > std::numeric_limits<promoted>::max() / n ||
                    prefix < std::numeric_limits<promoted>::min() / n) {
                    throw std::length_error("Dense prefix exceeds range.");
                }
                prefix = static_cast<Index>(prefix * n);
            }
        }
    }
    return size;
}

// layout_stride adds partial spans in axis order until the first zero.
// Its promoted product and sum must both fit, even when the final span
// is zero. The accumulator itself narrows back to index_t on each step.
template <class E, class Strides>
constexpr void check_empty_span(const E &exts, const Strides &strides) {
    using index_t = typename E::index_type;
    using promoted = decltype(+index_t{});
    if constexpr (std::is_signed_v<promoted>) {
        index_t span = 1;
        for (std::size_t i = 0; i < E::rank() && exts.extent(i); ++i) {
            const auto last = exts.extent(i) - 1;
            const auto room =
                std::numeric_limits<promoted>::max() - (span > 0 ? span : 0);
            if (strides[i] && last > room / strides[i]) {
                throw std::length_error("Empty span exceeds index range.");
            }
            span = static_cast<index_t>(span + last * strides[i]);
        }
    }
}

// Dense and default layout_stride mappings can have zero pitches outside
// an empty axis. Keep the existing positive strides, which already form
// a chain ending at that axis. Append the missing pitches as a disjoint
// chain, restarting at one after each additional zero-length dimension.
template <class Layout, auto Axes = std::array<std::size_t, 0>{}, class E,
          class Strides>
constexpr void complete_empty_strides(const E &exts, Strides &strides) {
    using index_t = typename E::index_type;
    constexpr auto rank = E::rank();
    // Restore pitches in source order, even when a transpose moves two
    // large axes separated by an empty axis next to one another.
    constexpr auto destination = [] {
        std::array<std::size_t, E::rank()> dst{};
        for (std::size_t i = 0; i < E::rank(); ++i)
            dst[Axes.empty() ? i : Axes[i]] = i;
        return dst;
    }();
    auto prev = rank;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto axis = destination[left_order_v<Layout> ? i : rank - 1 - i];
        if (strides[axis] != 0)
            continue;
        if (prev == rank || exts.extent(prev) == 0) {
            strides[axis] = 1;
        } else {
            const auto width = exts.extent(prev);
            if (strides[prev] > std::numeric_limits<index_t>::max() / width) {
                throw std::length_error("Empty stride exceeds index range.");
            }
            strides[axis] = strides[prev] * width;
        }
        prev = axis;
    }
    check_empty_span(exts, strides);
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
                static_cast<std::uintmax_t>(
                    std::numeric_limits<index_t>::max()),
        "Static tensor size exceeds the index range.");

    // Let the ordinary copy operations handle std::ref and std::cref of
    // this exact type. The forwarding overloads expect a shape or mapping.
    template <typename T>
    static constexpr bool same_owner =
        std::same_as<std::remove_cvref_t<std::unwrap_ref_decay_t<T>>, mdarray>;

    // Unary + unwraps integral_constant without first narrowing to index_t.
    template <typename Size> static constexpr index_t dimension(Size size) {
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
            // A nonzero subnormal is fractional even when DAZ makes it
            // compare equal to zero. Keep both signs of actual zero valid.
            if (detail::subnormal(n) || static_cast<index_t>(n) != n) {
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
                if (fixed != dyn &&
                    fixed != static_cast<std::size_t>(axes[i])) {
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

    // Check the actual container. The source of a conversion can have a
    // different length (e.g. a null-terminated array) or no size at all.
    template <typename T>
    static constexpr bool too_small(const T &arg, std::size_t required) {
        if constexpr (std::same_as<T, container_type>) {
            return arg.size() < required;
        }
        return false;
    }

    using mapping_t = typename base_type::mapping_type;
    static constexpr bool dense =
        std::same_as<LayoutPolicy, stdex::layout_right> ||
        std::same_as<LayoutPolicy, stdex::layout_left>;
    static constexpr bool padded = requires { mapping_t::padding_value; };

    // Kokkos needs both the full padded product and every stride to fit,
    // even if the last row's unused padding is absent from the buffer.
    template <typename Shape>
    static constexpr std::size_t padded_storage(const extents_type &exts,
                                                const Shape &shape) {
        constexpr auto rank = extents_type::rank();
        constexpr bool left = detail::left_order_v<LayoutPolicy>;
        constexpr auto limit =
            static_cast<std::size_t>(std::numeric_limits<index_t>::max());
        constexpr auto padding = mapping_t::padding_value;
        constexpr auto inner = left ? 0 : rank - 1;
        const auto width = static_cast<std::size_t>(exts.extent(inner));
        auto pitch = width;
        if constexpr (padding == dyn) {
            if constexpr (requires { shape.stride(0); }) {
                pitch = dimension(shape.stride(left ? 1 : rank - 2));
            }
        } else if constexpr (padding == 0) {
            pitch = 0;
        } else if (const auto rem = width % padding) {
            if (padding - rem > limit - width) {
                throw std::length_error(
                    "Padded stride exceeds the index range.");
            }
            pitch += padding - rem;
        }
        if (pitch < width) {
            throw std::invalid_argument(
                "Padded stride is shorter than its axis.");
        }

        if constexpr (requires { shape.stride(0); }) {
            if (shape.stride(inner) != 1) {
                throw std::invalid_argument("Incompatible padded strides.");
            }
        }
        auto product = pitch;
        for (std::size_t i = 1; i < rank; ++i) {
            const auto axis = left ? i : rank - 1 - i;
            if constexpr (requires { shape.stride(0); }) {
                if (static_cast<std::size_t>(dimension(shape.stride(axis))) !=
                    product) {
                    throw std::invalid_argument("Incompatible padded strides.");
                }
            }
            const auto n = static_cast<std::size_t>(exts.extent(axis));
            if (n && product > limit / n) {
                throw std::length_error("Padded size exceeds the index range.");
            }
            product *= n;
        }
        if (product == 0) {
            if constexpr (!left) {
                // mdspan 5.3 computes the span in forward order. A zero
                // can hide an overflow in a prefix or a suffix.
                auto prefix = pitch;
                for (std::size_t i = 0; i < inner; ++i) {
                    const auto n = static_cast<std::size_t>(exts.extent(i));
                    if (n && prefix > limit / n) {
                        throw std::length_error("Padded prefix exceeds range.");
                    }
                    prefix *= n;
                }
                if (!width) {
                    (void)detail::checked_size<index_t, stdex::layout_left>(
                        exts);
                }
            }
            return 0;
        }
        // mdspan 5.3 adds width before subtracting pitch. Protect the
        // signed intermediate even when the final span would fit.
        using promoted = decltype(+index_t{});
        if constexpr (std::is_signed_v<promoted>) {
            if (product > std::numeric_limits<promoted>::max() - width) {
                throw std::length_error(
                    "Padded span calculation exceeds range.");
            }
        }
        return product - pitch + width;
    }

    template <typename M>
    static constexpr bool convert_stride =
        std::same_as<LayoutPolicy, stdex::layout_stride> &&
        extents_type::rank() > 0 &&
        !std::same_as<std::remove_cvref_t<M>, mapping_t> &&
        requires(const M &m) {
            m.required_span_size();
            m.stride(0);
        };

    template <typename A>
    static constexpr bool owner = requires(const A &a) {
        a.container();
        a.mapping();
    };

    // A temporary owner cannot keep a span alive. Moving an existing
    // span is fine because the lifetime of its elements is independent.
    static constexpr bool borrowed_storage =
        std::ranges::enable_borrowed_range<container_type>;

    template <typename Source>
    static constexpr bool safe_storage =
        !borrowed_storage || std::is_lvalue_reference_v<Source> ||
        std::is_reference_v<std::unwrap_ref_decay_t<Source>> ||
        std::ranges::enable_borrowed_range<std::remove_cvref_t<Source>>;

    template <typename Alloc>
    static constexpr bool allocator_arg =
        std::uses_allocator_v<container_type, const Alloc &>;

    // Perform implicit storage conversions once, before checking the
    // mapping. Keep the original value category for ordinary containers.
    template <typename T> static constexpr decltype(auto) storage_arg(T &&arg) {
        using source_t = std::remove_cvref_t<T>;
        using unwrapped_t = std::unwrap_reference_t<source_t>;
        if constexpr (std::same_as<source_t, container_type> ||
                      allocator_arg<T> ||
                      !std::is_convertible_v<T &&, container_type>) {
            return std::forward<T>(arg);
        } else if constexpr (std::same_as<std::remove_cvref_t<unwrapped_t>,
                                          container_type>) {
            return arg.get();
        } else {
            container_type storage = std::forward<T>(arg);
            return storage;
        }
    }

    // A deleted forwarding overload cannot deduce a braced source. Check
    // the source inside the braces, before implicit conversion to a span
    // erases the difference between a live array and an owning temporary.
    struct borrowed_values {
        container_type storage;

        constexpr borrowed_values() = default;

        template <typename Source>
            requires(safe_storage<Source> &&
                     std::is_convertible_v<Source &&, container_type>)
        constexpr borrowed_values(Source &&src)
            : storage(storage_arg(std::forward<Source>(src))) {}

        // Retain implicit {first, count} and {first, last} construction.
        static void accept(container_type);

        template <typename It, typename End>
            requires requires(It first, End last) { accept({first, last}); }
        constexpr borrowed_values(It first, End last) : storage(first, last) {}

        // Keep list narrowing checks at the call site for literal counts.
        template <typename It>
            requires requires(It first, std::size_t n) { accept({first, n}); }
        constexpr borrowed_values(It first, std::size_t n)
            : storage(first, n) {}
    };

    using values_arg =
        std::conditional_t<borrowed_storage, borrowed_values, container_type>;

    // These bindings matched the original values-first parameters exactly.
    // A mutable lvalue instead preferred the shape-first forwarding reference.
    template <typename T>
    static constexpr bool exact_borrowed_values =
        borrowed_storage && (std::same_as<T, const container_type &> ||
                             std::same_as<T, container_type>);

    static constexpr decltype(auto) unwrap_values(auto &&arg) {
        if constexpr (borrowed_storage) {
            return (std::forward<decltype(arg)>(arg).storage);
        } else {
            return std::forward<decltype(arg)>(arg);
        }
    }

    template <typename A>
    static constexpr bool can_transfer_storage =
        std::is_rvalue_reference_v<A &&> && requires(A &src) {
            src.mapping();
            { src.container() } -> std::same_as<container_type &>;
        };

    template <typename Shape>
    static constexpr std::size_t required_storage(const Shape &shape) {
        constexpr bool mapped = requires { shape.required_span_size(); };
        const auto exts = [&] {
            if constexpr (mapped) {
                return shape_of(shape.extents());
            } else {
                return shape_of(shape);
            }
        }();
        const auto count = detail::checked_size<index_t, LayoutPolicy>(exts);
        if constexpr (padded && extents_type::rank() > 1) {
            return padded_storage(exts, shape);
        } else if constexpr (dense || padded) {
            if constexpr (mapped && extents_type::rank() > 0 &&
                          !std::same_as<Shape, mapping_t>) {
                // A converting mdarray copies physical storage verbatim.
                // Require identical offsets before it can discard the strides.
                const mapping_t expected(exts);
                for (std::size_t i = 0; i < extents_type::rank(); ++i) {
                    if (dimension(shape.stride(i)) != expected.stride(i)) {
                        throw std::invalid_argument(
                            "Incompatible dense strides.");
                    }
                }
            }
            return count;
        } else if constexpr (mapped) {
            if constexpr (convert_stride<Shape>) {
                // A singleton or empty axis can hide stride narrowing.
                for (std::size_t i = 0; i < extents_type::rank(); ++i) {
                    if (dimension(shape.stride(i)) == 0 && count != 0) {
                        throw std::invalid_argument("Nonpositive stride.");
                    }
                }
                if (count == 0) {
                    return 0;
                }
            } else if constexpr (extents_type::rank() > 1 &&
                                 std::same_as<LayoutPolicy,
                                              stdex::layout_stride>) {
                if (count == 0)
                    detail::check_empty_span(exts, shape.strides());
            }
            return dimension(shape.required_span_size());
        } else {
            return dimension(mapping_t(exts).required_span_size());
        }
    }

    template <typename M>
    static constexpr mapping_t empty_mapping(const M &map) {
        constexpr auto rank = extents_type::rank();
        const auto exts = shape_of(map.extents());
        std::array<index_t, rank> strides{};
        for (std::size_t i = 0; i < rank; ++i)
            strides[i] = dimension(map.stride(i));
        detail::complete_empty_strides<typename M::layout_type>(exts, strides);
        return mapping_t(exts, strides);
    }

    // Validate before Kokkos can allocate or take ownership of the buffer.
    template <typename Shape, typename... Args>
    static constexpr decltype(auto) checked(Shape &&shape, Args &&...args) {
        [[maybe_unused]] const auto required = required_storage(shape);
        if ((too_small(args, required) || ...)) {
            throw std::length_error("Insufficient tensor storage.");
        }
        if constexpr (requires { std::tuple_size<container_type>::value; }) {
            if (required > std::tuple_size_v<container_type>) {
                throw std::length_error("Insufficient static storage.");
            }
        }
        if constexpr (convert_stride<Shape>) {
            return required == 0 ? empty_mapping(shape) : mapping_t(shape);
        } else {
            return std::forward<Shape>(shape);
        }
    }

    struct normalized_args {};

    template <typename Shape, typename... Args>
    constexpr mdarray(normalized_args, Shape &&shape, Args &&...args)
        : base_type(checked(std::forward<Shape>(shape), args...),
                    std::forward<Args>(args)...) {}

    // Validate the source before an explicit fixed-span conversion and
    // the result before passing it to Kokkos. Keep ordinary copies direct.
    template <typename Source, typename... Args>
    static constexpr decltype(auto) converted_storage(const Source &source,
                                                      const Args &...args) {
        const auto &src = source.container();
        if constexpr (sizeof...(Args) == 0 &&
                      std::same_as<typename Source::container_type,
                                   container_type>) {
            return (src);
        } else {
            constexpr auto n = detail::fixed_span_size<container_type>;
            if constexpr (n != std::dynamic_extent) {
                if (src.size() != n) {
                    throw std::length_error("Incompatible fixed span size.");
                }
            }
            container_type storage(src, args...);
            if (storage.size() < required_storage(source.mapping())) {
                throw std::length_error("Insufficient converted storage.");
            }
            return storage;
        }
    }

    static constexpr auto checked_default() {
        if constexpr (std::same_as<LayoutPolicy, stdex::layout_stride>) {
            // Only default construction synthesizes row-major strides.
            // Check the suffix products before Kokkos stores them in index_t.
            (void)detail::checked_size<index_t, stdex::layout_right, false>(
                extents_type{});
            return checked(mapping_t{});
        } else {
            return checked(extents_type{});
        }
    }

    // Preserve the original default constructor (including noexcept) when
    // the implied shape passes the same checks as explicit construction.
    static constexpr bool valid_default = [] {
        if constexpr (dense || padded ||
                      std::same_as<LayoutPolicy, stdex::layout_stride>) {
            return requires {
                typename std::bool_constant<(checked_default(), true)>;
            };
        }
        return true;
    }();

    template <class A, class Element, class Pointer>
    static constexpr bool usable_accessor =
        requires(const mapping_t &map, const A &a) {
            requires std::same_as<typename A::element_type, Element>;
            typename A::reference;
            typename A::data_handle_type;
            typename A::offset_policy;
            mdspan<Element, Extents, LayoutPolicy, A>(std::declval<Pointer>(),
                                                      map, a);
        };

  public:
    constexpr mdarray()
        requires(valid_default)
    = default;
    constexpr mdarray()
        requires(!valid_default)
        : mdarray(checked_default()) {}
    constexpr mdarray(const mdarray &) = default;
    constexpr mdarray(mdarray &&) = default;

    constexpr mdarray &operator=(const mdarray &) = default;
    constexpr mdarray &operator=(mdarray &&) = default;

    // Kokkos permits a temporary owner to convert to a view. Cover both
    // member calls and conversions to compatible extents or layouts.
    // A deleted const && overload blocks the const & fallback on rvalues.
    template <class T, class E, class L, class A>
        requires std::is_convertible_v<typename base_type::mdspan_type,
                                       mdspan<T, E, L, A>>
    constexpr operator mdspan<T, E, L, A>() & {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires std::is_convertible_v<typename base_type::const_mdspan_type,
                                       mdspan<T, E, L, A>>
    constexpr operator mdspan<T, E, L, A>() const & {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires(borrowed_storage &&
                 std::is_convertible_v<typename base_type::mdspan_type,
                                       mdspan<T, E, L, A>>)
    constexpr operator mdspan<T, E, L, A>() && {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires(!borrowed_storage)
    operator mdspan<T, E, L, A>() const && = delete;

    template <class A = stdex::default_accessor<ElementType>>
        requires usable_accessor<A, ElementType, typename base_type::pointer>
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) & {
        return mdspan<ElementType, Extents, LayoutPolicy, A>(
            this->data(), this->mapping(), a);
    }

    template <class A = stdex::default_accessor<const ElementType>>
        requires usable_accessor<A, const ElementType,
                                 typename base_type::const_pointer>
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) const & {
        return mdspan<const ElementType, Extents, LayoutPolicy, A>(
            this->data(), this->mapping(), a);
    }

    template <class A = stdex::default_accessor<ElementType>>
        requires(borrowed_storage &&
                 usable_accessor<A, ElementType, typename base_type::pointer>)
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) && {
        return this->to_mdspan(a);
    }

    template <class A = stdex::default_accessor<const ElementType>>
        requires(!borrowed_storage)
    void to_mdspan(const A & = {}) const && = delete;

    // ADL must see the same lifetime rules as the member functions. In
    // particular, a const lvalue reference by itself also binds temporaries.
    [[nodiscard]] friend constexpr auto to_mdspan(mdarray &a) {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_mdspan(const mdarray &a) {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_mdspan(mdarray &&a)
        requires(borrowed_storage)
    {
        return a.to_mdspan();
    }
    friend void to_mdspan(const mdarray &&)
        requires(!borrowed_storage)
    = delete;

    [[nodiscard]] friend constexpr auto to_const_mdspan(const mdarray &a) {
        return a.to_mdspan();
    }
    friend void to_const_mdspan(const mdarray &&)
        requires(!borrowed_storage)
    = delete;

    [[nodiscard]] friend constexpr auto to_output_mdspan(mdarray &a)
        requires(!std::is_const_v<ElementType>)
    {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_output_mdspan(mdarray &&a)
        requires(borrowed_storage && !std::is_const_v<ElementType>)
    {
        return a.to_mdspan();
    }

    // An inherited base assignment can implicitly convert the source mapping
    // before validation. Check the original axes and span before any move.
    template <typename Other>
        requires(!same_owner<Other> &&
                 std::is_assignable_v<base_type &, Other &&> &&
                 (!owner<Other> || can_transfer_storage<Other> ||
                  std::is_constructible_v<mdarray, Other &&>))
    constexpr mdarray &operator=(Other &&src) {
        if constexpr (can_transfer_storage<Other>) {
            // Kokkos's converting constructor takes const&, even for rvalues.
            const mapping_t map(checked(src.mapping(), src.container()));
            base_type::operator=(base_type(map, std::move(src.container())));
        } else if constexpr (owner<Other>) {
            base_type::operator=(mdarray(src));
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

    // List initialization sequences mapping validation before storage
    // conversion. The original mapping can have zero strides on empty axes.
    template <typename Shape, typename... Args>
        requires(owner<Shape> && !(sizeof...(Args) == 0 && same_owner<Shape>) &&
                 (std::is_lvalue_reference_v<Shape> ||
                  safe_storage<
                      typename std::remove_cvref_t<Shape>::container_type>) &&
                 (allocator_arg<Args> && ...) &&
                 std::is_constructible_v<base_type, Shape &&, Args && ...> &&
                 requires(const std::remove_reference_t<Shape> &s,
                          const Args &...args) {
                     container_type(s.container(), args...);
                 })
    constexpr explicit mdarray(Shape &&shape, Args &&...args)
        : base_type{mapping_t(checked(shape.mapping(), shape.container())),
                    converted_storage(shape, args...)} {}

    template <typename Shape, typename... Args>
        requires(
            !owner<Shape> && (safe_storage<Args> && ...) &&
            // A fixed span can also encode extents. Don't let the
            // borrowed_values conversion reverse the arguments. Keep
            // shape first if both are exact (including delegation).
            !(exact_borrowed_values<Shape> && sizeof...(Args) == 1 &&
              (!exact_borrowed_values<Args> && ...) &&
              std::is_constructible_v<base_type, Args && ..., Shape &&>) &&
            (sizeof...(Args) != 2 ||
             allocator_arg<std::tuple_element_t<1, std::tuple<Args...>>>) &&
            !(sizeof...(Args) == 0 && same_owner<Shape>) &&
            !(std::is_convertible_v<Shape, index_t> &&
              (std::is_convertible_v<Args, index_t> && ...)) &&
            std::is_constructible_v<base_type, Shape &&, Args && ...>)
    constexpr explicit mdarray(Shape &&shape, Args &&...args)
        : mdarray(normalized_args{}, std::forward<Shape>(shape),
                  storage_arg(std::forward<Args>(args))...) {}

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
        requires((allocator_arg<Alloc> && ...) &&
                 std::is_constructible_v<base_type, Shape &&,
                                         const container_type &, Alloc && ...>)
    constexpr explicit mdarray(const values_arg &values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), unwrap_values(values),
                  std::forward<Alloc>(alloc)...) {}

    template <typename Shape, typename... Alloc>
        requires((allocator_arg<Alloc> && ...) &&
                 std::is_constructible_v<base_type, Shape &&, container_type &&,
                                         Alloc && ...>)
    constexpr explicit mdarray(values_arg &&values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), unwrap_values(std::move(values)),
                  std::forward<Alloc>(alloc)...) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type,
                                    const container_type &>)
    constexpr explicit mdarray(const values_arg &values, Sizes... sizes)
        : mdarray(dimensions(sizes...), unwrap_values(values)) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type, container_type &&>)
    constexpr explicit mdarray(values_arg &&values, Sizes... sizes)
        : mdarray(dimensions(sizes...), unwrap_values(std::move(values))) {}
};

} // namespace core
} // namespace mdtensor
