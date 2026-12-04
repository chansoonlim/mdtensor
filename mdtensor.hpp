namespace std::experimental {
    using namespace std; // NOTE: fix submdspan including error
}
#ifndef MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_
#define MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/mdtensor.hpp
/**
 * @file
 * @brief Top-level public API header for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/core.hpp
/**
 * @file
 * @brief Core utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/base.hpp
/**
 * @file
 * @brief Base utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/type.hpp
/**
 * @file
 * @brief Type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


// TODO: include std headers at each file instead of this header
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/concept.hpp
/**
 * @file
 * @brief Concepts
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <concepts>
#include <cstdint>
#include <optional>
#include <type_traits>

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/kokkos.hpp
/**
 * @file
 * @brief Kokkos type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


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
          typename Container = std::vector<ElementType>>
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
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/kokkos.hpp

namespace mdtensor::core {

///////////////////////////////////////////////////////////////////////
///////// arithmetic concepts /////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

template <typename T>
concept bool_c = std::is_same_v<std::remove_cvref_t<T>, bool>;

template <typename T>
concept integral_c = std::is_integral_v<std::remove_cvref_t<T>>;

template <typename T>
concept floating_point_c = std::is_floating_point_v<std::remove_cvref_t<T>>;

template <typename T>
concept arithmetic = std::is_arithmetic_v<T>;

template <typename T>
concept arithmetic_c = arithmetic<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// nullopt_t concept ///////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_nullopt_impl : std::false_type {};

template <> struct is_nullopt_impl<std::nullopt_t> : std::true_type {};

template <typename T> struct is_nullopt_t : is_nullopt_impl<T> {};

template <typename T> constexpr bool is_nullopt_t_v = is_nullopt_t<T>::value;

} // namespace detail

template <typename T>
concept nullopt_t_c = detail::is_nullopt_t_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// integer_sequence concept ////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_integer_sequence_impl : std::false_type {};

template <typename T, T... Ints>
struct is_integer_sequence_impl<std::integer_sequence<T, Ints...>>
    : std::true_type {};

template <typename T>
struct is_integer_sequence : is_integer_sequence_impl<T> {};

template <typename T>
constexpr bool is_integer_sequence_v = is_integer_sequence<T>::value;

} // namespace detail

template <typename T>
concept integer_sequence_c =
    detail::is_integer_sequence_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// extents concept /////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_extents_impl : std::false_type {};

template <typename IndexType, std::size_t... Extents>
struct is_extents_impl<extents<IndexType, Extents...>> : std::true_type {};

// NOTE: stdex::detail::__is_extents is not used for godbolt test compatibility
template <typename T> struct is_extents : is_extents_impl<T> {};

template <typename T> constexpr bool is_extents_v = is_extents<T>::value;

} // namespace detail

template <typename T>
concept extents_c = detail::is_extents_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// mdspan concept //////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_mdspan_impl : std::false_type {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename AccessorType>
struct is_mdspan_impl<
    mdspan<ElementType, ExtentsType, LayoutType, AccessorType>>
    : std::true_type {};

template <typename T> struct is_mdspan : is_mdspan_impl<T> {};

template <typename T> constexpr bool is_mdspan_v = is_mdspan<T>::value;

} // namespace detail

template <typename T>
concept mdspan_c = detail::is_mdspan_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// mdarray concept //////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_mdarray_impl : std::false_type {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename ContainerType>
struct is_mdarray_impl<
    mdarray<ElementType, ExtentsType, LayoutType, ContainerType>>
    : std::true_type {};

template <typename T> struct is_mdarray : is_mdarray_impl<T> {};

template <typename T> constexpr bool is_mdarray_v = is_mdarray<T>::value;

} // namespace detail

template <typename T>
concept mdarray_c = detail::is_mdarray_v<std::remove_cvref_t<T>>;

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/concept.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/promote_type.hpp
/**
 * @file
 * @brief Numpy-like type promotion for arithmetic types
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <type_traits>

namespace mdtensor::core {
namespace detail {

template <typename T> constexpr bool is_bool_v = std::is_same_v<T, bool>;

template <typename T>
constexpr bool is_non_bool_integral_v = std::is_integral_v<T> && !is_bool_v<T>;

template <typename T>
constexpr bool is_non_bool_unsigned_integral_v =
    is_non_bool_integral_v<T> && std::is_unsigned_v<T>;

template <typename T>
constexpr bool is_non_bool_signed_integral_v =
    is_non_bool_integral_v<T> && std::is_signed_v<T>;

template <std::size_t size> struct signed_by_size;

template <> struct signed_by_size<1> {
    using type = std::int8_t;
};

template <> struct signed_by_size<2> {
    using type = std::int16_t;
};

template <> struct signed_by_size<4> {
    using type = std::int32_t;
};

template <> struct signed_by_size<8> {
    using type = std::int64_t;
};

template <typename... Ts> struct promote_type_impl;

template <typename T>
    requires(std::is_arithmetic_v<T>)
struct promote_type_impl<T> {
    using type = T;
};

template <typename B1, typename B2>
    requires(is_bool_v<B1> && is_bool_v<B2>)
struct promote_type_impl<B1, B2> {
    // bool + bool -> bool
    using type = bool;
};

template <typename B, typename I>
    requires(is_bool_v<B> && is_non_bool_integral_v<I>)
struct promote_type_impl<B, I> {
    // any integral + bool -> long double
    using type = I;
};

template <typename I, typename B>
    requires(is_non_bool_integral_v<I> && is_bool_v<B>)
struct promote_type_impl<I, B> : promote_type_impl<B, I> {};

template <typename I1, typename I2>
    requires(is_non_bool_integral_v<I1> && is_non_bool_integral_v<I2> &&
             std::is_signed_v<I1> == std::is_signed_v<I2>)
struct promote_type_impl<I1, I2> {
    using type = std::common_type_t<I1, I2>;
};

template <typename S, typename U>
    requires(is_non_bool_signed_integral_v<S> &&
             is_non_bool_unsigned_integral_v<U> && sizeof(U) <= 4)
struct promote_type_impl<S, U> {
    // when one signed and one unsigned type are provided,
    // use a signed type with size at least twice the size of the unsigned type
    using type =
        std::conditional_t<(sizeof(S) >= sizeof(U) * 2), S,
                           typename signed_by_size<sizeof(U) * 2>::type>;
};

template <typename S, typename U>
    requires(is_non_bool_signed_integral_v<S> &&
             is_non_bool_unsigned_integral_v<U> && sizeof(U) > 4)
struct promote_type_impl<S, U> {
    // promote to double when unsigned is 32-bit and signed is less than 64-bit
    using type = double;
};

template <typename U, typename S>
    requires(is_non_bool_unsigned_integral_v<U> &&
             is_non_bool_signed_integral_v<S>)
struct promote_type_impl<U, S> : promote_type_impl<S, U> {};

template <typename I, typename F>
    requires(std::is_integral_v<I> && std::is_floating_point_v<F>)
struct promote_type_impl<I, F> {
    // bool/int8/uint8/int16/uint16 + float       -> float
    // int32/uint32/int64/uint64    + float       -> double
    // any integral                 + double      -> double
    // any integral                 + long double -> long double
    static constexpr bool promote_float_to_double =
        std::is_same_v<F, float> &&
        (std::numeric_limits<I>::digits > std::numeric_limits<float>::digits);

  public:
    using type = std::conditional_t<promote_float_to_double, double, F>;
};

template <typename F, typename I>
    requires(std::is_floating_point_v<F> && std::is_integral_v<I>)
struct promote_type_impl<F, I> : promote_type_impl<I, F> {};

template <typename F1, typename F2>
    requires(std::is_floating_point_v<F1> && std::is_floating_point_v<F2>)
struct promote_type_impl<F1, F2> {
    using type = std::common_type_t<F1, F2>;
};

template <typename T1, typename T2, typename... Ts>
    requires(sizeof...(Ts) > 0 && std::is_arithmetic_v<T1> &&
             std::is_arithmetic_v<T2> && (std::is_arithmetic_v<Ts> && ...))
struct promote_type_impl<T1, T2, Ts...> {
    using type =
        typename promote_type_impl<typename promote_type_impl<T1, T2>::type,
                                   Ts...>::type;
};

} // namespace detail

// NOTE: promote_type_t follows numpy's type promotion rules
template <typename... Ts>
    requires(sizeof...(Ts) > 0 &&
             (std::is_arithmetic_v<std::remove_cvref_t<Ts>> && ...))
using promote_type_t =
    typename detail::promote_type_impl<std::remove_cvref_t<Ts>...>::type;

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/promote_type.hpp

namespace mdtensor::core {

enum class Backend {
    AUTO,   // Automatically select backend based on input types and sizes
    NATIVE, // Native mdtensor implementation
    SIMD,   // SIMD parallelization

#ifdef MDTENSOR_USE_EIGEN
    EIGEN, // Eigen backend
#endif

#ifdef MDTENSOR_USE_OPENMP
    OPENMP, // CPU multi-processing with OpenMP
#endif
};

enum class CopyMode {
    TRUE,  // CopyMode the input tensor to a new tensor
    FALSE, // Do not copy the input tensor; return a view of the input tensor
    AUTO,  // Automatically determine whether to copy or not based on input
};

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/type/type.hpp

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/extents.hpp
/**
 * @file
 * @brief Extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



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

    } else if constexpr ([&]<std::size_t... Is>(std::index_sequence<Is...>) {
                             return ((base1_t::static_extent(Is) !=
                                          base2_t::static_extent(Is) &&
                                      base1_t::static_extent(Is) != dyn &&
                                      base2_t::static_extent(Is) != dyn) ||
                                     ...);
                         }(std::make_index_sequence<base1_t::rank()>{})) {
        return true;
    }

    if constexpr (sizeof...(ins_t) != 0) {
        return is_always_same_extents<in2_t, ins_t...>();

    } else {
        return false;
    }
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
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/extents.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/mdspan.hpp
/**
 * @file
 * @brief Mdspan utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

[[nodiscard]] constexpr auto to_mdspan(auto &&io) {
    if constexpr (mdspan_c<decltype(io)>) {
        // If the input is already an mdspan, just return it as-is
        return std::forward<decltype(io)>(io);

    } else if constexpr (requires { io.to_mdspan(); }) {
        // If the input has a to_mdspan() member function, call it
        return io.to_mdspan();

    } else {
        // If the input is not an mdspan,
        // create a new mdspan that points to the input data
        using element_t = std::remove_reference_t<decltype(io)>;
        using extents_t = extents<std::uint8_t>;

        return mdspan<element_t, extents_t>{std::addressof(io), extents_t{}};
    }
}

[[nodiscard]] constexpr auto to_const_mdspan(auto &&in) {
    if constexpr (mdspan_c<decltype(in)>) {
        if constexpr (std::is_const_v<typename std::remove_reference_t<
                          decltype(in)>::element_type>) {
            // If the input is already a const mdspan, just return it as-is
            return std::forward<decltype(in)>(in);

        } else {
            // If the input is a non-const mdspan,
            // create a new const mdspan with the same data handle and mapping
            using in_t = std::remove_cvref_t<decltype(in)>;

            return mdspan<
                const typename in_t::value_type, typename in_t::extents_type,
                typename in_t::layout_type,
                stdex::default_accessor<const typename in_t::value_type>>(
                in.data_handle(), in.mapping(), {});
        }

    } else {
        // If the input is not an mdspan,
        // create a new const mdspan with the same data handle and mapping
        auto mds = to_mdspan(std::forward<decltype(in)>(in));

        using mds_t = std::remove_cvref_t<decltype(mds)>;

        return mdspan<
            const typename mds_t::value_type, typename mds_t::extents_type,
            typename mds_t::layout_type,
            stdex::default_accessor<const typename mds_t::value_type>>(
            mds.data_handle(), mds.mapping(), {});
    }
}

[[nodiscard]] constexpr auto to_output_mdspan(auto &&out) {
    if constexpr (mdspan_c<decltype(out)>) {
        static_assert(
            !std::is_const_v<
                typename std::remove_reference_t<decltype(out)>::element_type>,
            "Output mdspan must not be const");

        // If the output is already an mdspan, just return it as-is
        return std::forward<decltype(out)>(out);

    } else {
        static_assert(std::is_lvalue_reference_v<decltype(out)>,
                      "Output owners and scalars must be passed as lvalues.");

        return to_mdspan(std::forward<decltype(out)>(out));
    }
}

template <mdspan_c io_t>
[[nodiscard]] constexpr decltype(auto) unwrap_scalar(io_t &&io) {
    using base_t = std::remove_cvref_t<io_t>;

    if constexpr (base_t::rank() == 0) {
        return std::forward<io_t>(io)();

    } else {
        return std::forward<io_t>(io);
    }
}

template <mdspan_c in_t>
[[nodiscard]] consteval bool is_always_c_contiguous() noexcept {
    return std::same_as<typename std::remove_cvref_t<in_t>::layout_type,
                        stdex::layout_right>;
}

template <mdspan_c in_t>
[[nodiscard]] constexpr bool is_c_contiguous(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;

    if constexpr (base_t::rank() == 0) {
        return true;

    } else {
        // Empty tensors have no observable element ordering.
        if (extents_size(in.extents()) == 0) {
            return true;
        }

        if (!in.is_unique() || !in.is_exhaustive() || !in.is_strided()) {
            return false;
        }

        std::size_t expected_stride = 1;

        for (std::size_t i = base_t::rank(); i-- > 0;) {
            const std::size_t extent = static_cast<std::size_t>(in.extent(i));

            if (extent > 1 &&
                static_cast<std::size_t>(in.stride(i)) != expected_stride) {
                return false;
            }

            expected_stride *= extent;
        }

        return true;
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/mdspan.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/submdspan.hpp
/**
 * @file
 * @brief Submdspan utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <std::size_t start, std::size_t end>
using slice =
    stdex::strided_slice<std::integral_constant<std::size_t, start>,
                         std::integral_constant<std::size_t, end - start>,
                         std::integral_constant<std::size_t, 1>>;

[[nodiscard]] constexpr auto submdspan(auto &&io, auto &&...slices) {
    return stdex::submdspan(to_mdspan(std::forward<decltype(io)>(io)),
                            std::forward<decltype(slices)>(slices)...);
}

template <std::size_t lspace = 0, std::size_t rspace = 0>
[[nodiscard]] constexpr auto submdspan_with_space(auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    return [&]<std::size_t... Is, std::size_t... Js>(
               std::index_sequence<Is...>, std::index_sequence<Js...>) {
        return submdspan(io_mds, ((void)Is, full_extent)...,
                         std::forward<decltype(slices)>(slices)...,
                         ((void)Js, full_extent)...);
    }(std::make_index_sequence<lspace>{}, std::make_index_sequence<rspace>{});
}

template <std::size_t lspace = 0>
[[nodiscard]] constexpr auto submdspan_from_left(auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    constexpr std::size_t rspace =
        decltype(io_mds)::rank() - (lspace + sizeof...(slices));

    return submdspan_with_space<lspace, rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

template <std::size_t rspace = 0>
[[nodiscard]] constexpr auto submdspan_from_right(auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    constexpr std::size_t lspace =
        decltype(io_mds)::rank() - (rspace + sizeof...(slices));

    return submdspan_with_space<lspace, rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/submdspan.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/tensor.hpp
/**
 * @file
 * @brief Make tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

using bool_value_t = std::int8_t;

// TODO: develop tensor to wrapping class and support operations, iostream, etc.
template <typename value_t, extents_c extent_t>
using tensor = std::conditional_t<
    extent_t::rank() == 0, value_t,
    std::conditional_t<
        extent_t::rank_dynamic() == 0,
        core::mdarray<value_t, extent_t, stdex::layout_right,
                      std::array<value_t, core::extents_size(extent_t{})>>,
        std::conditional_t<
            std::is_same_v<value_t, bool>,
            core::mdarray<bool_value_t, extent_t, stdex::layout_right,
                          std::vector<bool_value_t>>,
            core::mdarray<value_t, extent_t, stdex::layout_right,
                          std::vector<value_t>>>>>;

template <typename value_t = double, extents_c exts_t>
[[nodiscard]] constexpr auto make_tensor(exts_t &&exts) {
    using base_t = std::remove_cvref_t<decltype(exts)>;

    if constexpr (base_t::rank() == 0) {
        return tensor<value_t, base_t>{};

    } else {
        return tensor<value_t, base_t>{std::forward<exts_t>(exts)};
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/tensor.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/base/base.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/broadcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast_extents.hpp
/**
 * @file
 * @brief Broadcast extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

template <std::size_t I, std::size_t brank, extents_c in_t>
[[nodiscard]] consteval std::size_t aligned_static_extent() noexcept {
    using base_t = std::remove_cvref_t<in_t>;

    constexpr std::size_t rank = base_t::rank();

    static_assert(I < brank, "Index I must be less than broadcast rank brank.");
    static_assert(rank <= brank,
                  "Input rank must be less than or equal to broadcast rank.");

    if constexpr (I < brank - rank) {
        return 1;

    } else {
        return base_t::static_extent(I - (brank - rank));
    }
}

template <std::size_t... Extents>
[[nodiscard]] consteval bool always_cannot_broadcast_static_extent() noexcept {
    static_assert(sizeof...(Extents) > 0,
                  "At least one extent must be provided for broadcasting.");

    if constexpr (((Extents == 1 || Extents == dyn) && ...)) {
        return false;

    } else {
        // select the broadcast extent candidate that is not 1 or dyn
        constexpr std::size_t bext_cand =
            std::max({((Extents != 1 && Extents != dyn) ? Extents : 0)...});

        return (!(Extents == bext_cand || Extents == 1 || Extents == dyn) ||
                ...);
    }
}

template <std::size_t... Extents>
[[nodiscard]] consteval std::size_t broadcast_static_extent() noexcept {
    static_assert(!always_cannot_broadcast_static_extent<Extents...>(),
                  "Incompatible static extents for broadcasting.");

    if constexpr (((Extents == 1 || Extents == dyn) && ...)) {
        // return dyn if any extent is dyn, else return 1
        return std::max({Extents...});

    } else {
        // select the broadcast extent candidate that is not 1 or dyn
        constexpr std::size_t bext =
            std::max({((Extents != 1 && Extents != dyn) ? Extents : 0)...});

        return bext;
    }
}

template <std::size_t I, std::size_t brank, extents_c in_t>
[[nodiscard]] constexpr auto aligned_extent(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;
    using index_t = typename base_t::index_type;

    constexpr std::size_t rank = base_t::rank();

    static_assert(I < brank, "Index I must be less than broadcast rank brank.");
    static_assert(rank <= brank,
                  "Input rank must be less than or equal to broadcast rank.");

    if constexpr (I < brank - rank) {
        return index_t{1};

    } else {
        return in.extent(I - (brank - rank));
    }
}

template <typename index_t, std::convertible_to<index_t>... exts_t>
[[nodiscard]] constexpr index_t broadcast_extent(exts_t &&...exts) {
    static_assert(sizeof...(exts) > 0,
                  "At least one extent must be provided for broadcasting.");

    index_t bext = 1;

    for (const index_t &ext : {static_cast<index_t>(exts)...}) {
        if (ext == 1) {
            continue;

        } else if (bext == 1) {
            bext = ext;

        } else if (ext != bext) {
            throw std::invalid_argument(
                "Incompatible extents for broadcasting.");
        }
    }

    return bext;
}

} // namespace detail

template <extents_c... ins_t>
[[nodiscard]] consteval bool always_cannot_broadcast_extents() noexcept {
    if constexpr (sizeof...(ins_t) == 0) {
        return false;

    } else if constexpr (((std::remove_cvref_t<ins_t>::rank() == 0) && ...)) {
        return false;

    } else {
        constexpr std::size_t brank =
            std::max({std::remove_cvref_t<ins_t>::rank()...});

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto check_at = [&]<std::size_t I>() {
                return detail::always_cannot_broadcast_static_extent<
                    detail::aligned_static_extent<I, brank, ins_t>()...>();
            };

            return (check_at.template operator()<Is>() || ...);
        }(std::make_index_sequence<brank>{});
    }
}

template <extents_c... ins_t>
[[nodiscard]] constexpr auto broadcast_extents(ins_t &&...ins) {
    static_assert(sizeof...(ins) > 0,
                  "At least one extents must be provided for broadcasting.");

    using index_t =
        std::common_type_t<typename std::remove_cvref_t<ins_t>::index_type...>;

    constexpr std::size_t brank =
        std::max({std::remove_cvref_t<ins_t>::rank()...});

    if constexpr (brank == 0) {
        return extents<index_t>{};

    } else {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto static_extent_at = [&]<std::size_t I>() {
                return detail::broadcast_static_extent<
                    detail::aligned_static_extent<I, brank, ins_t>()...>();
            };

            const auto extent_at = [&]<std::size_t I>() {
                return detail::broadcast_extent<index_t>(
                    detail::aligned_extent<I, brank>(
                        std::forward<ins_t>(ins))...);
            };

            return extents<index_t,
                           static_extent_at.template operator()<Is>()...> {
                extent_at.template operator()<Is>()...
            };
        }(std::make_index_sequence<brank>{});
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast_extents.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast_to.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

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

    } else if constexpr (org_rank == 0) {
        using index_t = typename exts_t::index_type;

        auto new_strides = std::array<index_t, new_rank>{};

        for (std::size_t i = 0; i < new_rank; i++) {
            new_strides[i] = 0;
        }

        return mdspan<typename in_mds_t::element_type, exts_t,
                      stdex::layout_stride, typename in_mds_t::accessor_type>{
            in_mds.data_handle(),
            stdex::layout_stride::mapping{exts, new_strides}};

    } else {
        using index_t = typename exts_t::index_type;
        using cindex_t =
            std::common_type_t<typename in_mds_t::index_type, index_t>;

        // ni = new_rank - org_rank + oi
        const auto get_ni = [](std::size_t i) {
            return new_rank - org_rank + i;
        };

        // assertion
        static_assert(
            [&] {
                for (std::size_t i = 0; i < org_rank; i++) {
                    const auto src = in_mds_t::static_extent(i);
                    const auto dst = exts_t::static_extent(get_ni(i));

                    if (src != dyn && dst != dyn && src != dst && src != 1) {
                        return false;
                    }
                }
                return true;
            }(),
            "Incompatible extents for broadcasting.");

        for (std::size_t i = 0; i < org_rank; i++) {
            if (static_cast<cindex_t>(in_mds.extent(i)) !=
                    static_cast<cindex_t>(exts.extent(get_ni(i))) &&
                static_cast<cindex_t>(in_mds.extent(i)) != cindex_t{1}) {
                throw std::invalid_argument(
                    "Incompatible extents for broadcasting.");
            }
        }

        // calculation
        auto new_strides = std::array<index_t, new_rank>{};

        for (std::size_t i = 0; i < new_rank - org_rank; i++) {
            new_strides[i] = 0;
        }

        for (std::size_t i = 0; i < org_rank; i++) {
            if (static_cast<cindex_t>(in_mds.extent(i)) ==
                static_cast<cindex_t>(exts.extent(get_ni(i)))) {
                new_strides[get_ni(i)] = static_cast<index_t>(in_mds.stride(i));

            } else {
                new_strides[get_ni(i)] = 0;
            }
        }

        return mdspan<typename in_mds_t::element_type, exts_t,
                      stdex::layout_stride, typename in_mds_t::accessor_type>{
            in_mds.data_handle(),
            stdex::layout_stride::mapping{exts, new_strides}};
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast_to.hpp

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

template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr auto broadcast(std::index_sequence<uranks...>,
                                       std::integer_sequence<bool, bcast...>,
                                       auto &&...ios) {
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
                    // change to mdspan without broadcasting
                    return std::get<I>(ios_mds);

                } else if constexpr (bexts_t::rank() == 0) {
                    // change to const mdspan without broadcasting
                    return to_const_mdspan(std::get<I>(ios_mds));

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
    try {
        static_cast<void>(broadcast(std::index_sequence<uranks...>{},
                                    std::integer_sequence<bool, bcast...>{},
                                    std::forward<decltype(ios)>(ios)...));
        return true;

    } catch (const std::exception &e) {
        return false;
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/bcast.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/broadcast/broadcast.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/manipulation.hpp
/**
 * @file
 * @brief Manipulation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/expand_dims.hpp
/**
 * @file
 * @brief Expand dimensions utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/reshape.hpp
/**
 * @file
 * @brief Reshape utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/tensor.hpp
/**
 * @file
 * @brief Tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/make_broadcasted_tensor.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/calc_type.hpp
/**
 * @file
 * @brief Calculation type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/common_value_type.hpp
/**
 * @file
 * @brief Numpy-like common type promotion for md-like types (mdspan, mdarray,
 * etc.)
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

//////////////////////////////////////////////////////////////////////
///////// unwrap_all /////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename T> struct unwrap_all;

template <typename T> struct unwrap_all_impl {
    using type = T;
};

template <typename T>
struct unwrap_all_impl<std::optional<T>> : unwrap_all<T> {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename AccessorType>
struct unwrap_all_impl<
    mdspan<ElementType, ExtentsType, LayoutType, AccessorType>>
    : unwrap_all<typename mdspan<ElementType, ExtentsType, LayoutType,
                                 AccessorType>::value_type> {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename ContainerType>
struct unwrap_all_impl<
    mdarray<ElementType, ExtentsType, LayoutType, ContainerType>>
    : unwrap_all<typename mdarray<ElementType, ExtentsType, LayoutType,
                                  ContainerType>::value_type> {};

template <typename T>
struct unwrap_all : unwrap_all_impl<std::remove_cvref_t<T>> {};

//////////////////////////////////////////////////////////////////////
/////////////// value_type_filter ////////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename... Ts> struct value_type_filter {};

template <> struct value_type_filter<> {
    using type = std::tuple<>;
};

template <typename T, typename... Ts> struct value_type_filter<T, Ts...> {
  private:
    using arg_t = typename unwrap_all<T>::type;
    using tail_t = typename value_type_filter<Ts...>::type;

  public:
    using type = std::conditional_t<nullopt_t_c<arg_t>, tail_t,
                                    decltype(std::tuple_cat(
                                        std::declval<std::tuple<arg_t>>(),
                                        std::declval<tail_t>()))>;
};

//////////////////////////////////////////////////////////////////////
/////////////// get_value_from_filter ////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename Tuple> struct get_value_from_filter {};

template <typename... Ts> struct get_value_from_filter<std::tuple<Ts...>> {
    using type = core::promote_type_t<std::remove_cvref_t<Ts>...>;
};

} // namespace detail

//////////////////////////////////////////////////////////////////////
/////////////// common_value_type_t //////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename... Ts>
using common_value_type_t = typename detail::get_value_from_filter<
    typename detail::value_type_filter<Ts...>::type>::type;

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/common_value_type.hpp

namespace mdtensor::core {
namespace detail {

template <typename dtype, typename... Ts> struct calc_type_impl;

template <typename dtype, typename... Ts>
    requires(!std::is_void_v<std::remove_cvref_t<dtype>>)
struct calc_type_impl<dtype, Ts...> {
    using type = std::remove_cvref_t<dtype>;
};

template <typename... Ts>
    requires(sizeof...(Ts) > 0)
struct calc_type_impl<void, Ts...> {
    using type = core::common_value_type_t<Ts...>;
};

} // namespace detail

template <typename dtype, typename... Ts>
using calc_type_t = detail::calc_type_impl<dtype, Ts...>::type;

template <typename dtype, typename... Ts>
using signed_calc_type_t =
    promote_type_t<calc_type_t<dtype, Ts...>, std::int8_t>;

template <typename dtype, typename... Ts>
using floating_calc_type_t = promote_type_t<calc_type_t<dtype, Ts...>, float>;

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/calc_type.hpp

namespace mdtensor::core {

template <std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_broadcasted_extents(std::index_sequence<uranks...>,
                         uout_exts_t &&uout_exts, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);

    if constexpr (ins_num == 0) {
        return std::forward<uout_exts_t>(uout_exts);

    } else {
        // calculate broadcasted extents
        const auto bexts = get_broadcast_extents(
            std::index_sequence<uranks...>{},
            to_const_mdspan(std::forward<decltype(ins)>(ins))...);

        return compose_extents(bexts, std::forward<uout_exts_t>(uout_exts));
    }
}

template <typename dtype = void, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_broadcasted_tensor(std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                        auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);

    if constexpr (ins_num == 0) {
        return make_tensor<dtype>(std::forward<uout_exts_t>(uout_exts));

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts =
            make_broadcasted_extents(std::index_sequence<uranks...>{},
                                     std::forward<uout_exts_t>(uout_exts),
                                     std::forward<decltype(ins)>(ins)...);

        return make_tensor<value_t>(out_exts);
    }
}

template <typename dtype = void, extents_c uout_exts_t>
[[nodiscard]] constexpr auto make_broadcasted_tensor(uout_exts_t &&uout_exts,
                                                     auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_broadcasted_tensor<dtype>(
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, std::size_t... uranks>
[[nodiscard]] constexpr auto
make_broadcasted_tensors(std::index_sequence<uranks...>, auto &&uout_exts_tuple,
                         auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);
    constexpr std::size_t outs_num =
        std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

    if constexpr (ins_num == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<dtype>(std::get<Is>(uout_exts_tuple))...};
        }(std::make_index_sequence<outs_num>{});

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        // calculate broadcasted extents
        const auto bexts = get_broadcast_extents(
            std::index_sequence<uranks...>{},
            to_const_mdspan(std::forward<decltype(ins)>(ins))...);

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{make_tensor<value_t>(
                compose_extents(bexts, std::get<Is>(uout_exts_tuple)))...};
        }(std::make_index_sequence<outs_num>{});
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto make_broadcasted_tensors(auto &&uout_exts_tuple,
                                                      auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_broadcasted_tensors<dtype>(
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/make_broadcasted_tensor.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/make_reduced_tensor.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/ufunc.hpp
/**
 * @file
 * @brief Ufunc utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/batch.hpp
/**
 * @file
 * @brief Batch utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

template <std::size_t brank, bool has_escape, mdspan_c io_t, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_impl_native(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    if constexpr (brank == 0) {
        if constexpr (has_escape) {
            return ufunc(unwrap_scalar(std::forward<io_t>(io)),
                         unwrap_scalar(std::forward<ios_t>(ios))...);

        } else {
            ufunc(unwrap_scalar(std::forward<io_t>(io)),
                  unwrap_scalar(std::forward<ios_t>(ios))...);
            return;
        }

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

        if constexpr (has_escape) {
            for (index_t i = 0; i < io.extent(0); i++) {
                if (!batch_impl_native<brank - 1, has_escape>(
                        std::forward<decltype(ufunc)>(ufunc),
                        submdspan_from_left(std::forward<io_t>(io), i),
                        submdspan_from_left(std::forward<ios_t>(ios), i)...)) {
                    return false;
                }
            }
            return true;

        } else {
            for (index_t i = 0; i < io.extent(0); i++) {
                batch_impl_native<brank - 1, has_escape>(
                    std::forward<decltype(ufunc)>(ufunc),
                    submdspan_from_left(std::forward<io_t>(io), i),
                    submdspan_from_left(std::forward<ios_t>(ios), i)...);
            }
            return;
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

template <std::size_t brank, mdspan_c io_t, mdspan_c... ios_t>
constexpr void batch_impl_openmp(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    // NOTE: OpenMP does not support return value from parallel region.
    // NOTE: Parallelize only the outermost batch axis.

    if constexpr (brank == 0) {
        ufunc(unwrap_scalar(std::forward<io_t>(io)),
              unwrap_scalar(std::forward<ios_t>(ios))...);

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

#pragma omp parallel for
        for (index_t i = 0; i < io.extent(0); i++) {
            batch_impl_native<brank - 1, false>(
                std::forward<decltype(ufunc)>(ufunc),
                submdspan_from_left(std::forward<io_t>(io), i),
                submdspan_from_left(std::forward<ios_t>(ios), i)...);
        }
    }
}

#endif

template <Backend backend, std::size_t brank, bool has_escape = false>
[[nodiscard]] constexpr decltype(auto) batch_impl(auto &&ufunc, auto &&...ios) {
#ifdef MDTENSOR_USE_OPENMP
    // TODO: assert when backend is not specified in each funciton call
    // assert(backend != Backend::AUTO);
    constexpr auto backend_real = [&]() {
        if constexpr (backend == Backend::AUTO) {
            return Backend::NATIVE; // temporary approach.

        } else {
            return backend;
        }
    }();
#endif

    if constexpr (
#ifdef MDTENSOR_USE_OPENMP
        backend_real == Backend::OPENMP
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_OPENMP
        static_assert(!has_escape,
                      "OpenMP backend does not support return value.");
        batch_impl_openmp<brank>(
            std::forward<decltype(ufunc)>(ufunc),
            to_mdspan(std::forward<decltype(ios)>(ios))...);
        return;
#endif

    } else {
        return batch_impl_native<brank, has_escape>(
            std::forward<decltype(ufunc)>(ufunc),
            to_mdspan(std::forward<decltype(ios)>(ios))...);
    }
}

} // namespace detail

template <Backend backend = Backend::NATIVE, std::size_t... uranks,
          bool... bcast>
constexpr void batch(auto &&ufunc, std::index_sequence<uranks...>,
                     std::integer_sequence<bool, bcast...>, auto &&...ios) {
    const auto broadcasted = broadcast(std::index_sequence<uranks...>{},
                                       std::integer_sequence<bool, bcast...>{},
                                       std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    using bexts_t = std::remove_cvref_t<decltype(std::get<1>(broadcasted))>;

    // batch
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        detail::batch_impl<backend, bexts_t::rank(), false>(
            std::forward<decltype(ufunc)>(ufunc), std::get<Is>(ios_bcast)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <Backend backend = Backend::NATIVE, bool... bcast>
constexpr void batch(auto &&ufunc, std::integer_sequence<bool, bcast...>,
                     auto &&...ios) {
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        batch<backend>(std::forward<decltype(ufunc)>(ufunc),
                       std::index_sequence<((void)Is, 0)...>{},
                       std::integer_sequence<bool, bcast...>{},
                       std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <Backend backend = Backend::NATIVE>
constexpr void batch(auto &&ufunc, auto &&...ios) {
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        batch<backend>(std::forward<decltype(ufunc)>(ufunc),
                       std::index_sequence<((void)Is, 0)...>{},
                       std::integer_sequence<bool, ((void)Is, false)...>{},
                       std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::index_sequence<uranks...>,
            std::integer_sequence<bool, bcast...>, auto &&...ios) {
    const auto broadcasted = broadcast(std::index_sequence<uranks...>{},
                                       std::integer_sequence<bool, bcast...>{},
                                       std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    using bexts_t = std::remove_cvref_t<decltype(std::get<1>(broadcasted))>;

    // batch
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return detail::batch_impl<Backend::NATIVE, bexts_t::rank(), true>(
            std::forward<decltype(ufunc)>(ufunc), std::get<Is>(ios_bcast)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <bool... bcast>
[[nodiscard]] constexpr bool batch_while(auto &&ufunc,
                                         std::integer_sequence<bool, bcast...>,
                                         auto &&...ios) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return batch_while(std::forward<decltype(ufunc)>(ufunc),
                           std::index_sequence<((void)Is, 0)...>{},
                           std::integer_sequence<bool, bcast...>{},
                           std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

[[nodiscard]] constexpr bool batch_while(auto &&ufunc, auto &&...ios) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return batch_while(std::forward<decltype(ufunc)>(ufunc),
                           std::index_sequence<((void)Is, 0)...>{},
                           std::integer_sequence<bool, ((void)Is, false)...>{},
                           std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/batch.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/reduce.hpp
/**
 * @file
 * @brief Reduce utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

template <bool is_input, std::size_t axis, bool keepdims, mdspan_c io_t,
          typename index_t>
[[nodiscard]] constexpr auto reduce_input(io_t &&io, index_t i) {
    if constexpr (is_input) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), i);

    } else if constexpr (keepdims) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), 0);

    } else {
        return std::forward<io_t>(io);
    }
}

template <bool keepdims, bool has_escape, extents_c bext_t, bool... is_input,
          mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&, std::index_sequence<>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    if constexpr (has_escape) {
        return func(unwrap_scalar(std::forward<ios_t>(ios))...);

    } else {
        func(unwrap_scalar(std::forward<ios_t>(ios))...);
        return;
    }
}

template <bool keepdims, bool has_escape, extents_c bext_t, std::size_t axis,
          std::size_t... axes, bool... is_input, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&bext, std::index_sequence<axis, axes...>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios_t));
    static_assert(((axis > axes) && ...), "Axes must be in descending order.");

    using index_t = typename std::remove_cvref_t<bext_t>::index_type;

    if constexpr (has_escape) {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            if (!batch_reduced<keepdims, has_escape>(
                    std::forward<decltype(func)>(func),
                    std::forward<decltype(bext)>(bext),
                    std::index_sequence<axes...>{},
                    std::integer_sequence<bool, is_input...>{},
                    reduce_input<is_input, axis, keepdims>(
                        std::forward<ios_t>(ios), i)...)) {
                return false;
            }
        }
        return true;

    } else {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            batch_reduced<keepdims, has_escape>(
                std::forward<decltype(func)>(func),
                std::forward<decltype(bext)>(bext),
                std::index_sequence<axes...>{},
                std::integer_sequence<bool, is_input...>{},
                reduce_input<is_input, axis, keepdims>(std::forward<ios_t>(ios),
                                                       i)...);
        }
        return;
    }
}

template <std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr auto
broadcast_only_input(std::index_sequence<uranks...>,
                     std::integer_sequence<bool, is_input...>, auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(is_input) == sizeof...(ios));

    // make helpers
    constexpr auto bin = std::array{is_input...};
    const auto ios_org =
        std::tuple{to_mdspan(std::forward<decltype(ios)>(ios))...};
    constexpr auto ios_num = std::tuple_size_v<decltype(ios_org)>;
    constexpr auto ios_uranks = std::array{uranks...};

    // separate inputs
    const auto ins_tuple = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        const auto get_input = [&]<std::size_t I>() {
            if constexpr (bin[I]) {
                return std::forward_as_tuple(std::get<I>(ios_org));

            } else {
                return std::forward_as_tuple();
            }
        };

        return std::tuple_cat(get_input.template operator()<Is>()...);
    }(std::make_index_sequence<sizeof...(ios)>{});

    constexpr auto ins_num = std::tuple_size_v<decltype(ins_tuple)>;

    static_assert(ins_num > 0, "At least one input must be provided.");

    constexpr auto ins_uranks = [&]() {
        auto ins_uranks = std::array<std::size_t, ins_num>{};
        std::size_t ins_idx = 0;
        for (std::size_t i = 0; i < ios_num; i++) {
            if (bin[i]) {
                ins_uranks[ins_idx++] = ios_uranks[i];
            }
        }
        return ins_uranks;
    }();

    // broadcast inputs only
    const auto broadcasted =
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return broadcast(std::index_sequence<ins_uranks[Is]...>{},
                             std::integer_sequence<bool, (void(Is), true)...>{},
                             std::get<Is>(ins_tuple)...);
        }(std::make_index_sequence<ins_num>{});
    const auto &ins_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);

    // return broadcasted inputs and outputs in same order as original inputs
    return std::make_tuple(
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto get_io = [&]<std::size_t I>() {
                constexpr std::size_t J =
                    [&]<std::size_t... Js>(std::index_sequence<Js...>) {
                        return (std::size_t{0} + ... +
                                static_cast<std::size_t>(bin[Js]));
                    }(std::make_index_sequence<I>{});

                if constexpr (bin[I]) {
                    // pass broadcasted input
                    return std::get<J>(ins_bcast);

                } else {
                    // pass through outputs
                    return std::get<I>(ios_org);
                }
            };

            return std::make_tuple(get_io.template operator()<Is>()...);
        }(std::make_index_sequence<sizeof...(ios)>{}),
        ins_bexts);
}

} // namespace detail

template <bool keepdims = false, bool has_escape = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...>,
       std::index_sequence<uranks...>, std::integer_sequence<bool, is_input...>,
       auto &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios));

    const auto broadcasted =
        detail::broadcast_only_input(std::index_sequence<uranks...>{},
                                     std::integer_sequence<bool, is_input...>{},
                                     std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);
    using ins_bexts_t = std::remove_cvref_t<decltype(ins_bexts)>;

    // get sorted array
    constexpr auto axes_sorted = [&]() {
        if constexpr (ins_bexts_t::rank() == 0) {
            return std::array<std::size_t, 0>{};

        } else if constexpr (sizeof...(axes) == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::array{(ins_bexts_t::rank() - 1 - Is)...};
            }(std::make_index_sequence<ins_bexts_t::rank()>{});

        } else {
            return get_sorted_axes<ins_bexts_t::rank()>(
                std::integer_sequence<axes_t, axes...>{},
                std::greater<std::size_t>{});
        }
    }();

    // batch
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            return detail::batch_reduced<keepdims, has_escape>(
                std::forward<decltype(func)>(func), ins_bexts,
                std::index_sequence<axes_sorted[Js]...>{},
                std::integer_sequence<bool, is_input...>{},
                std::get<Is>(ios_bcast)...);
        }(std::make_index_sequence<axes_sorted.size()>{});
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <bool keepdims = false, bool has_escape = false, std::integral axes_t,
          axes_t... axes, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...>,
       std::integer_sequence<bool, is_input...>, auto &&...ios) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return reduce<keepdims, has_escape>(
            std::forward<decltype(func)>(func),
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<((void)Is, 0)...>{},
            std::integer_sequence<bool, is_input...>{},
            std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

[[nodiscard]] constexpr bool initialize_ufunc(auto &&init, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return false;
        }
    }

    if (init) {
        // already initialized
        return false;
    }

    init = true;
    return true;
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/reduce.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/ufunc/ufunc.hpp

namespace mdtensor::core {
namespace detail {

template <typename value_t, std::size_t size>
[[nodiscard]] constexpr bool contains(const std::array<value_t, size> &array,
                                      const value_t &value) noexcept {
    for (const auto element : array) {
        if (element == value) {
            return true;
        }
    }

    return false;
}

} // namespace detail

template <bool keepdims = false, std::integral axes_t, axes_t... axes,
          std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_extents(std::integer_sequence<axes_t, axes...>,
                     std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                     auto &&...ins) {
    static_assert(sizeof...(ins) > 0, "At least one input must be provided.");
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    // calculate input broadcasted extents
    const auto ins_bexts = get_broadcast_extents(
        std::index_sequence<uranks...>{},
        to_const_mdspan(std::forward<decltype(ins)>(ins))...);

    using ins_bexts_t = decltype(ins_bexts);

    // get sorted array
    constexpr auto axes_sorted = [&]() {
        if constexpr (ins_bexts_t::rank() == 0) {
            return std::array<std::size_t, 0>{};

        } else if constexpr (sizeof...(axes) == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::array{(ins_bexts_t::rank() - 1 - Is)...};
            }(std::make_index_sequence<ins_bexts_t::rank()>{});

        } else {
            return get_sorted_axes<ins_bexts_t::rank()>(
                std::integer_sequence<axes_t, axes...>{},
                std::greater<std::size_t>{});
        }
    }();

    // generate out_bexts
    constexpr auto not_axes_size = ins_bexts_t::rank() - axes_sorted.size();

    const auto out_bexts = [&]() {
        using index_t = typename ins_bexts_t::index_type;

        if constexpr (keepdims) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return extents<index_t,
                               (detail::contains(axes_sorted, Is)
                                    ? std::size_t{1}
                                    : ins_bexts_t::static_extent(Is))...>{
                    (detail::contains(axes_sorted, Is)
                         ? index_t{1}
                         : static_cast<index_t>(ins_bexts.extent(Is)))...};
            }(std::make_index_sequence<ins_bexts_t::rank()>{});

        } else {
            // generate unselected axes sequence
            constexpr auto not_axes_arr = [&]() {
                auto not_axes_arr = std::array<std::size_t, not_axes_size>{};

                std::size_t not_axes_idx = 0;
                for (std::size_t i = 0; i < ins_bexts_t::rank(); i++) {
                    if (!detail::contains(axes_sorted, i)) {
                        not_axes_arr[not_axes_idx++] = i;
                    }
                }

                return not_axes_arr;
            }();

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return extents<index_t,
                               ins_bexts_t::static_extent(not_axes_arr[Is])...>{
                    ins_bexts.extent(not_axes_arr[Is])...};
            }(std::make_index_sequence<not_axes_arr.size()>{});
        }
    }();

    return compose_extents(out_bexts, std::forward<uout_exts_t>(uout_exts));
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_tensor(std::integer_sequence<axes_t, axes...>,
                    std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                    auto &&...ins) {
    using value_t = calc_type_t<dtype, decltype(ins)...>;

    const auto out_exts = make_reduced_extents<keepdims>(
        std::integer_sequence<axes_t, axes...>{},
        std::index_sequence<uranks...>{}, std::forward<uout_exts_t>(uout_exts),
        std::forward<decltype(ins)>(ins)...);

    return make_tensor<value_t>(out_exts);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_tensor(std::integer_sequence<axes_t, axes...>,
                    uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_reduced_tensor<dtype, keepdims>(
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks>
[[nodiscard]] constexpr auto
make_reduced_tensors(std::integer_sequence<axes_t, axes...>,
                     std::index_sequence<uranks...>, auto &&uout_exts_tuple,
                     auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);
    constexpr std::size_t outs_num =
        std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

    if constexpr (ins_num == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<dtype>(std::get<Is>(uout_exts_tuple))...};
        }(std::make_index_sequence<outs_num>{});

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<value_t>(make_reduced_extents<keepdims>(
                    std::integer_sequence<axes_t, axes...>{},
                    std::index_sequence<uranks...>{},
                    std::get<Is>(uout_exts_tuple),
                    std::forward<decltype(ins)>(ins)...))...};
        }(std::make_index_sequence<outs_num>{});
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes>
[[nodiscard]] constexpr auto
make_reduced_tensors(std::integer_sequence<axes_t, axes...>,
                     auto &&uout_exts_tuple, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_reduced_tensors<dtype, keepdims>(
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/make_reduced_tensor.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_broadcasted_output.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_output.hpp
/**
 * @file
 * @brief Make tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <typename value_t, extents_c exts_t>
[[nodiscard]] constexpr auto resolve_output(auto &&out, exts_t &&exts) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_tensor<value_t>(std::forward<exts_t>(exts));

    } else {
        const auto out_mds = to_output_mdspan(std::forward<decltype(out)>(out));

        using out_value_t = typename decltype(out_mds)::value_type;

        static_assert(
            std::same_as<core::promote_type_t<value_t, out_value_t>, //
                         out_value_t>,
            "Resolved output must not be less precise than desired.");

        static_assert(
            !is_always_different_extents<decltype(out_mds.extents()), exts_t>(),
            "Resolved output extents must match the provided extents.");

        if (!is_same_extents(out_mds.extents(), std::forward<exts_t>(exts))) {
            throw std::invalid_argument(
                "Resolved output extents must match the provided extents.");
        }

        return out_mds;
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto resolve_output_like(auto &&out, auto &&in) {
    const auto in_mds = to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                   in_mds.extents());
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_output.hpp

namespace mdtensor::core {

template <typename dtype = void, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_broadcasted_output(auto &&out, std::index_sequence<uranks...>,
                           uout_exts_t &&uout_exts, auto &&...ins) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_broadcasted_tensor<dtype>(
            std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts =
            make_broadcasted_extents(std::index_sequence<uranks...>{},
                                     std::forward<uout_exts_t>(uout_exts),
                                     std::forward<decltype(ins)>(ins)...);

        return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                       out_exts);
    }
}

template <typename dtype = void, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_broadcasted_output(auto &&out, uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_broadcasted_output<dtype>(
            std::forward<decltype(out)>(out),
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, std::size_t... uranks>
[[nodiscard]] constexpr auto
resolve_broadcasted_outputs(auto &&out_tuple, std::index_sequence<uranks...>,
                            auto &&uout_exts_tuple, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    if constexpr (core::nullopt_t_c<decltype(out_tuple)>) {
        return make_broadcasted_tensors<dtype>(
            std::index_sequence<uranks...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);

    } else {
        constexpr std::size_t ins_num = sizeof...(uranks);
        constexpr std::size_t outs_num =
            std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

        if constexpr (ins_num == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<dtype>(
                    std::get<Is>(out_tuple), std::get<Is>(uout_exts_tuple))...};
            }(std::make_index_sequence<outs_num>{});

        } else {
            using value_t = calc_type_t<dtype, decltype(ins)...>;

            // calculate broadcasted extents
            const auto bexts = get_broadcast_extents(
                std::index_sequence<uranks...>{},
                to_const_mdspan(std::forward<decltype(ins)>(ins))...);

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<value_t>(
                    std::get<Is>(out_tuple),
                    compose_extents(bexts, std::get<Is>(uout_exts_tuple)))...};
            }(std::make_index_sequence<outs_num>{});
        }
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto resolve_broadcasted_outputs(auto &&out_tuple,
                                                         auto &&uout_exts_tuple,
                                                         auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_broadcasted_outputs<dtype>(
            std::forward<decltype(out_tuple)>(out_tuple),
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_tuple>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_broadcasted_output.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_reduced_output.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_reduced_output(auto &&out, std::integer_sequence<axes_t, axes...>,
                       std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                       auto &&...ins) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_reduced_tensor<dtype, keepdims>(
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts = make_reduced_extents<keepdims>(
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

        return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                       out_exts);
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_reduced_output(auto &&out, std::integer_sequence<axes_t, axes...>,
                       uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_reduced_output<dtype, keepdims>(
            std::forward<decltype(out)>(out),
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks>
[[nodiscard]] constexpr auto resolve_reduced_outputs(
    auto &&out_tuple, std::integer_sequence<axes_t, axes...>,
    std::index_sequence<uranks...>, auto &&uout_exts_tuple, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    if constexpr (core::nullopt_t_c<decltype(out_tuple)>) {
        return make_reduced_tensors<dtype, keepdims>(
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<uranks...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);

    } else {
        constexpr std::size_t ins_num = sizeof...(uranks);
        constexpr std::size_t outs_num =
            std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

        if constexpr (ins_num == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<dtype>(
                    std::get<Is>(out_tuple), std::get<Is>(uout_exts_tuple))...};
            }(std::make_index_sequence<outs_num>{});

        } else {
            using value_t = calc_type_t<dtype, decltype(ins)...>;

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<value_t>(
                    std::get<Is>(out_tuple),
                    make_reduced_extents<keepdims>(
                        std::integer_sequence<axes_t, axes...>{},
                        std::index_sequence<uranks...>{},
                        std::get<Is>(uout_exts_tuple),
                        std::forward<decltype(ins)>(ins)...))...};
            }(std::make_index_sequence<outs_num>{});
        }
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes>
[[nodiscard]] constexpr auto
resolve_reduced_outputs(auto &&out_tuple,
                        std::integer_sequence<axes_t, axes...>,
                        auto &&uout_exts_tuple, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_reduced_outputs<dtype, keepdims>(
            std::forward<decltype(out_tuple)>(out_tuple),
            std::integer_sequence<axes_t, axes...>{},
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/resolve_reduced_output.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/tensor/tensor.hpp

namespace mdtensor::core {
namespace detail {

template <extents_c exts_t>
[[nodiscard]] constexpr auto make_reshape_view(auto &&in, exts_t &&exts) {
    const auto in_mds = to_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using new_exts_t = std::remove_cvref_t<exts_t>;

    using out_mds_t =
        mdspan<typename in_mds_t::element_type, new_exts_t, stdex::layout_right,
               typename in_mds_t::accessor_type>;

    if constexpr (is_always_same_extents<typename in_mds_t::extents_type,
                                         new_exts_t>()) {
        return in_mds;

    } else {
        return out_mds_t{
            in_mds.data_handle(),
            typename out_mds_t::mapping_type{std::forward<exts_t>(exts)},
            in_mds.accessor()};
    }
}

template <extents_c exts_t>
[[nodiscard]] constexpr auto make_reshape_copy(auto &&in, exts_t &&exts) {
    const auto in_mds = to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using value_t = typename in_mds_t::value_type;

    auto out = make_tensor<value_t>(std::forward<exts_t>(exts));

    batch([&](auto &&in, auto &&out) { out = in; }, in_mds,
          make_reshape_view(out, in_mds.extents()));

    return out;
}

} // namespace detail

template <CopyMode copy = CopyMode::AUTO>
[[nodiscard]] constexpr auto reshape(auto &&in, auto &&shape) {
    const auto in_mds = to_mdspan(std::forward<decltype(in)>(in));
    const auto exts = to_extents(std::forward<decltype(shape)>(shape));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using in_exts_t = typename in_mds_t::extents_type;
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    if constexpr (in_exts_t::rank_dynamic() == 0 &&
                  exts_t::rank_dynamic() == 0) {
        static_assert(extents_size(in_exts_t{}) == extents_size(exts_t{}),
                      "Reshape error: input and output extents "
                      "must have the same size.");

    } else if (extents_size(in_mds.extents()) != extents_size(exts)) {
        throw std::invalid_argument("Reshape error: input and output "
                                    "extents must have the same size.");
    }

    constexpr bool can_borrow =
        std::is_lvalue_reference_v<decltype(in)> || mdspan_c<decltype(in)>;

    if constexpr (copy == CopyMode::AUTO) {
        if constexpr (can_borrow && is_always_c_contiguous<in_mds_t>()) {
            return reshape<CopyMode::FALSE>(in_mds, exts);

        } else {
            return reshape<CopyMode::TRUE>(in_mds, exts);
        }

    } else if constexpr (copy == CopyMode::TRUE) {
        return detail::make_reshape_copy(in_mds, exts);

    } else if constexpr (copy == CopyMode::FALSE) {
        static_assert(can_borrow, "Reshape error: zero-copy reshape cannot "
                                  "bind to a temporary owning tensor.");

        if (!is_c_contiguous(in_mds)) {
            throw std::invalid_argument("Reshape error: zero-copy reshape "
                                        "requires a C-contiguous input.");
        }

        if constexpr (is_always_same_extents<in_exts_t, exts_t>()) {
            return std::forward<decltype(in)>(in);

        } else {
            return detail::make_reshape_view(in_mds, exts);
        }
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/reshape.hpp

namespace mdtensor::core {

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_dims(auto &&in, std::integer_sequence<axes_t, axes...>) {
    const auto in_mds = to_mdspan(std::forward<decltype(in)>(in));

    return reshape<CopyMode::FALSE>(
        in_mds, expand_extents_dims(in_mds.extents(),
                                    std::integer_sequence<axes_t, axes...>{}));
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto expand_dims(auto &&in) {
    return expand_dims(std::forward<decltype(in)>(in),
                       std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/expand_dims.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/manipulation/manipulation.hpp

namespace mdtensor {

constexpr auto dyn = core::dyn;

template <typename T>
concept extents_c = core::extents_c<T>;

template <typename T>
concept mdspan_c = core::mdspan_c<T>;

template <typename T>
concept mdarray_c = core::mdarray_c<T>;

template <std::size_t start, std::size_t end>
using slice = core::slice<start, end>;

template <typename IndexType, std::size_t... Extents>
using extents = core::extents<IndexType, Extents...>;

template <typename IndexType, std::size_t Rank>
using dextents = core::dextents<IndexType, Rank>;

template <std::size_t Rank, class IndexType = std::size_t>
using dims = core::dims<Rank, IndexType>;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = core::stdex::layout_right,
          typename AccessorPolicy = core::stdex::default_accessor<ElementType>>
using mdspan = core::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>;

constexpr auto full_extent = core::full_extent;

template <typename value_t, extents_c extent_t>
using tensor = core::tensor<value_t, extent_t>;

using Backend = core::Backend;

template <extents_c... ins_t>
[[nodiscard]] constexpr bool is_always_same_extents() noexcept {
    return core::is_always_same_extents<ins_t...>();
}

template <extents_c... ins_t>
[[nodiscard]] constexpr bool is_same_extents(ins_t &&...ins) noexcept {
    return core::is_same_extents(std::forward<ins_t>(ins)...);
}

[[nodiscard]] constexpr auto to_mdspan(auto &&io) {
    return core::to_mdspan(std::forward<decltype(io)>(io));
}

[[nodiscard]] constexpr auto to_const_mdspan(auto &&in) {
    return core::to_const_mdspan(std::forward<decltype(in)>(in));
}

[[nodiscard]] constexpr auto to_output_mdspan(auto &&out) {
    return core::to_output_mdspan(std::forward<decltype(out)>(out));
}

[[nodiscard]] constexpr auto submdspan(auto &&io, auto &&...slices) {
    return core::submdspan(std::forward<decltype(io)>(io),
                           std::forward<decltype(slices)>(slices)...);
}

template <std::size_t lspace = 0, std::size_t rspace = 0>
[[nodiscard]] constexpr auto submdspan_with_space(auto &&io, auto &&...slices) {
    return core::submdspan_with_space<lspace, rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

template <std::size_t lspace = 0>
[[nodiscard]] constexpr auto submdspan_from_left(auto &&io, auto &&...slices) {
    return core::submdspan_from_left<lspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

template <std::size_t rspace = 0>
[[nodiscard]] constexpr auto submdspan_from_right(auto &&io, auto &&...slices) {
    return core::submdspan_from_right<rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/core.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/creation.hpp
/**
 * @file
 * @brief Creation module header aggregation for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/arange.hpp
/**
 * @file
 * @brief Range generation utilities for mdtensor (arange).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/empty.hpp
/**
 * @file
 * @brief Empty tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename value_t = double>
[[nodiscard]] constexpr auto empty(auto &&shape) {
    return core::make_tensor<value_t>(
        core::to_extents(std::forward<decltype(shape)>(shape)));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/empty.hpp

namespace mdtensor {

template <typename dtype = void, core::extents_c exts_t,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(exts_t &&exts, start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    static_assert(std::remove_cvref_t<exts_t>::rank() == 1,
                  "arange only supports rank-1 extents");

    using calc_t = core::calc_type_t<dtype, start_t, step_t>;

    auto out_md = core::resolve_output<calc_t>(
        std::forward<decltype(out)>(out), std::forward<decltype(exts)>(exts));

    const calc_t actual_step =
        static_cast<calc_t>(start + step) - static_cast<calc_t>(start);

    out_md(0) = start;

    using index_t = decltype(out_md)::index_type;
    for (index_t i = 1; i < out_md.extent(0); i++) {
        out_md(i) = out_md(i - 1) + actual_step;
    }

    return out_md;
}

template <typename dtype = void, core::arithmetic_c start_t,
          core::arithmetic_c stop_t, core::arithmetic_c step_t = int,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(start_t &&start, stop_t &&stop,
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {

    const std::int64_t num = std::ceil((stop - start) / step);

    if (num < 0) {
        throw std::invalid_argument(
            "calculated number of elements is negative");
    }

    return arange<dtype>(core::dims<1>{static_cast<std::size_t>(num)},
                         std::forward<start_t>(start),
                         std::forward<step_t>(step), std::forward<out_t>(out));
}

template <typename dtype = void, core::arithmetic_c stop_t>
[[nodiscard]] constexpr auto arange(stop_t &&stop) {
    using start_t = typename std::remove_cvref_t<stop_t>;

    return arange<dtype>(start_t{0}, std::forward<stop_t>(stop), start_t{1});
}

template <std::size_t num, typename dtype = void,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    return arange<dtype>(core::extents<std::size_t, num>{},
                         std::forward<start_t>(start),
                         std::forward<step_t>(step), std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/arange.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/copy.hpp
/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/empty_like.hpp
/**
 * @file
 * @brief Empty-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void>
[[nodiscard]] constexpr auto empty_like(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return empty<value_t>(in_mds.extents());
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/empty_like.hpp

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copy_ufunc(auto &&in, auto &&out) {
    if constexpr (std::is_void_v<dtype>) {
        out = in;

    } else {
        out = static_cast<dtype>(in);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO>
[[nodiscard]] constexpr auto copy(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out = empty_like<calc_t>(in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::copy_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, false>{}, in_mds, out);

    return out;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/copy.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/eye.hpp
/**
 * @file
 * @brief Identity matrix (eye) creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void eye_ufunc(auto &&out, const int &k) {
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(out_mds)::index_type;

    for (index_t i = 0; i < out_mds.extent(0); i++) {
        for (index_t j = 0; j < out_mds.extent(1); j++) {
            out_mds(i, j) = (i + k == j) ? 1 : 0;
        }
    }
}

} // namespace ufunc

template <core::arithmetic value_t = std::int8_t,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto eye(auto &&shape, const int &k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    using shape_t = std::remove_cvref_t<decltype(shape)>;

    if constexpr (core::extents_c<shape_t>) {
        const auto exts =
            core::to_extents(std::forward<decltype(shape)>(shape));

        static_assert(decltype(exts)::rank() >= 2, "eye requires rank >= 2");

        auto out_md =
            core::resolve_output<value_t>(std::forward<decltype(out)>(out),
                                          std::forward<decltype(exts)>(exts));

        core::batch<backend>(
            [&](auto &&...elems) {
                ufunc::eye_ufunc(std::forward<decltype(elems)>(elems)..., k);
            },
            std::index_sequence<2>{}, std::integer_sequence<bool, false>{},
            out_md);

        return out_md;

    } else if constexpr (core::integral_c<shape_t>) {
        if (shape < shape_t{0}) {
            throw std::invalid_argument("exts must be non-negative");
        }

        using index_t = std::make_unsigned_t<shape_t>;

        return eye<value_t, backend>(
            core::dextents<index_t, 2>{static_cast<index_t>(shape),
                                       static_cast<index_t>(shape)},
            k);
    }
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto eye(const int &k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return eye<value_t, backend>(core::extents<std::size_t, N, N>{}, k,
                                 std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/eye.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/full.hpp
/**
 * @file
 * @brief Full creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void full_ufunc(auto &&out, auto &&val) { out = val; }

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full(auto &&shape, auto &&val,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto val_mds =
        core::to_const_mdspan(std::forward<decltype(val)>(val));

    using value_t = core::calc_type_t<dtype, decltype(val_mds)>;

    auto out_md = core::resolve_output<value_t>(
        std::forward<decltype(out)>(out),
        core::to_extents(std::forward<decltype(shape)>(shape)));

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::full_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true>{}, out_md, val_mds);

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/full.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/full_like.hpp
/**
 * @file
 * @brief Full-like creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full_like(auto &&in, auto &&val,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return full<value_t, backend>(in_mds.extents(),
                                  std::forward<decltype(val)>(val),
                                  std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/full_like.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/linspace.hpp
/**
 * @file
 * @brief Linspace utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/copyto.hpp
/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copyto_ufunc(auto &&dst, auto &&src, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (std::is_void_v<dtype>) {
        dst = src;

    } else {
        dst = static_cast<dtype>(src);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename where_t = std::nullopt_t>
constexpr void copyto(auto &&dst, auto &&src,
                      where_t &&where = where_t{std::nullopt}) {
    const auto dst_mds = core::to_mdspan(std::forward<decltype(dst)>(dst));
    const auto src_mds =
        core::to_const_mdspan(std::forward<decltype(src)>(src));

    using calc_t =
        core::calc_type_t<dtype, decltype(dst_mds), decltype(src_mds)>;

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::copyto_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true, true>{}, dst_mds, src_mds,
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/copyto.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/add.hpp
/**
 * @file
 * @brief Element-wise addition utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void add_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = in1 + in2;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::add_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/add.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/multiply.hpp
/**
 * @file
 * @brief Element-wise multiplication utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void multiply_ufunc(auto &&in1, auto &&in2, auto &&out,
                              auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = in1 * in2;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto multiply(auto &&in1, auto &&in2,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::multiply_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/multiply.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/subtract.hpp
/**
 * @file
 * @brief Element-wise subtraction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void subtract_ufunc(auto &&in1, auto &&in2, auto &&out,
                              auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = in1 - in2;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto subtract(auto &&in1, auto &&in2,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::subtract_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/subtract.hpp

namespace mdtensor {
namespace detail {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO>
constexpr void linspace_impl(auto &&start, auto &&stop, auto &&out,
                             const bool endpoint = true) {
    const auto start_mds =
        core::to_const_mdspan(std::forward<decltype(start)>(start));
    const auto stop_mds =
        core::to_const_mdspan(std::forward<decltype(stop)>(stop));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(out_mds)::index_type;

    const index_t num = out_mds.extent(0);

    if (num == 0) {
        return;

    } else if (num == 1) {
        if (!endpoint) {
            copyto<void, backend>(core::submdspan_from_left(out_mds, 0),
                                  start_mds);

        } else {
            copyto<void, backend>(core::submdspan_from_left(out_mds, 0),
                                  stop_mds);
        }

    } else {
        using calc_t = core::floating_calc_type_t<dtype, decltype(start_mds),
                                                  decltype(stop_mds)>;

        const calc_t scale =
            calc_t{1} / static_cast<calc_t>(endpoint ? num - 1 : num);

        const auto actual_step = multiply<calc_t, backend>(
            subtract<calc_t, backend>(stop_mds, start_mds), scale);

        copyto<void, backend>(core::submdspan_from_left(out_mds, 0), start_mds);

        for (index_t i = 1; i < num; i++) {
            static_cast<void>(add<calc_t, backend>(
                core::submdspan_from_left(out_mds, i - 1), actual_step,
                core::submdspan_from_left(out_mds, i)));
        }

        if (endpoint) {
            // Ensure that the last element is exactly equal to the stop value
            copyto<void, backend>(core::submdspan_from_left(out_mds, num - 1),
                                  stop_mds);
        }
    }
}

} // namespace detail

template <std::int64_t axis = 0, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(auto &&shape, auto &&start, auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    // TODO: modify batch and use linspace_impl.
    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    static_assert(exts_t::rank() == 1,
                  "The extents for linspace must be a 1D tensor.");

    const auto [bcasts, bexts] = core::broadcast(
        std::index_sequence<0, 0>{}, std::integer_sequence<bool, true, true>{},
        std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop));
    const auto start_bcast = std::get<0>(bcasts);
    const auto stop_bcast = std::get<1>(bcasts);

    constexpr std::size_t baxis = static_cast<std::size_t>(
        core::bounding_index(axis, decltype(bexts)::rank()));
    constexpr std::size_t out_urank = decltype(bexts)::rank() + 1 - baxis;

    using calc_t = core::floating_calc_type_t<dtype, decltype(start_bcast),
                                              decltype(stop_bcast)>;

    auto out_md = core::resolve_output<calc_t>(
        std::forward<decltype(out)>(out),
        core::compose_extents(
            core::slice_extents_from_left<baxis>(bexts), exts,
            core::slice_extents_from_right<out_urank - 1>(bexts)));

    core::batch<backend>(
        [&](auto &&...elems) {
            detail::linspace_impl<calc_t, core::Backend::NATIVE>(
                std::forward<decltype(elems)>(elems)..., endpoint);
        },
        std::index_sequence<out_urank - 1, out_urank - 1, out_urank>{},
        std::integer_sequence<bool, true, true, false>{}, start_bcast,
        stop_bcast, out_md);

    return out_md;
}

template <std::size_t num, std::int64_t axis = 0, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(auto &&start, auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return linspace<axis, dtype, backend>(
        core::extents<std::size_t, num>{}, std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint,
        std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/linspace.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/nans.hpp
/**
 * @file
 * @brief NaNs tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::floating_point_c value_t = double,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return full<value_t, backend>(std::forward<decltype(shape)>(shape),
                                  std::numeric_limits<value_t>::quiet_NaN(),
                                  std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/nans.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/nans_like.hpp
/**
 * @file
 * @brief NaNs-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans_like(auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    return full_like<value_t, backend>(
        std::forward<decltype(in)>(in),
        std::numeric_limits<value_t>::quiet_NaN(),
        std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/nans_like.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/ones.hpp
/**
 * @file
 * @brief Ones tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::arithmetic value_t = double,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones(auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return full<value_t, backend>(std::forward<decltype(shape)>(shape),
                                  value_t{1}, std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/ones.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/ones_like.hpp
/**
 * @file
 * @brief Ones-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones_like(auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return full_like<value_t, backend>(std::forward<decltype(in)>(in),
                                       value_t{1},
                                       std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/ones_like.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/zeros.hpp
/**
 * @file
 * @brief Zeros tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::arithmetic value_t = double,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros(auto &&shape,
                                   out_t &&out = out_t{std::nullopt}) {
    return full<value_t, backend>(std::forward<decltype(shape)>(shape),
                                  value_t{0}, std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/zeros.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/zeros_like.hpp
/**
 * @file
 * @brief Zeros-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros_like(auto &&in,
                                        out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return full_like<value_t, backend>(std::forward<decltype(in)>(in),
                                       value_t{0},
                                       std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/zeros_like.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/creation/creation.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/linalg.hpp
/**
 * @file
 * @brief Linear algebra module includes for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/cholesky.hpp
/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sqrt.hpp
/**
 * @file
 * @brief Element-wise square root utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isinf.hpp
/**
 * @file
 * @brief Element-wise isinf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isneginf.hpp
/**
 * @file
 * @brief Element-wise isneginf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void isneginf_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using in_t = std::remove_cvref_t<decltype(in)>;

    if (std::is_constant_evaluated()) {
        // NOTE: std::isinf is not required to be constexpr in C++20.
        if constexpr (std::numeric_limits<in_t>::has_infinity &&
                      requires(const in_t &value) {
                          {
                              value == -std::numeric_limits<in_t>::infinity()
                          } -> std::convertible_to<bool>;
                      }) {
            out =
                static_cast<bool>(in == -std::numeric_limits<in_t>::infinity());

        } else {
            out = false;
        }

    } else if constexpr (requires {
                             { std::isinf(in) } -> std::convertible_to<bool>;
                         }) {
        out = std::isinf(in) && in < 0;

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isneginf(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isneginf_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isneginf.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isposinf.hpp
/**
 * @file
 * @brief Element-wise isposinf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void isposinf_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using in_t = std::remove_cvref_t<decltype(in)>;

    if (std::is_constant_evaluated()) {
        // NOTE: std::isinf is not required to be constexpr in C++20.
        if constexpr (std::numeric_limits<in_t>::has_infinity &&
                      requires(const in_t &value) {
                          {
                              value == std::numeric_limits<in_t>::infinity()
                          } -> std::convertible_to<bool>;
                      }) {
            out =
                static_cast<bool>(in == std::numeric_limits<in_t>::infinity());

        } else {
            out = false;
        }

    } else if constexpr (requires {
                             { std::isinf(in) } -> std::convertible_to<bool>;
                         }) {
        out = std::isinf(in) && in > 0;

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isposinf(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isposinf_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isposinf.hpp

namespace mdtensor {
namespace ufunc {

constexpr void isinf_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (isposinf(in) || isneginf(in));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isinf(auto &&in, out_t &&out = out_t{std::nullopt},
                                   where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isinf_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isinf.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isnan.hpp
/**
 * @file
 * @brief Element-wise isnan check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void isnan_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if (std::is_constant_evaluated()) {
        // NOTE: std::isnan is not required to be constexpr in C++20.
        out = in != in;

    } else if constexpr (requires {
                             { std::isnan(in) } -> std::convertible_to<bool>;
                         }) {
        out = std::isnan(in);

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isnan(auto &&in, out_t &&out = out_t{std::nullopt},
                                   where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isnan_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isnan.hpp

namespace mdtensor {
namespace ufunc {
namespace detail {

template <std::floating_point T>
using sqrt_work_type_t = std::conditional_t<
    (std::numeric_limits<T>::digits < std::numeric_limits<double>::digits),
    double,
    std::conditional_t<(std::numeric_limits<T>::digits <
                        std::numeric_limits<long double>::digits),
                       long double, T>>;

template <std::floating_point T>
[[nodiscard]]
constexpr T sqrt_constexpr_impl(T x) noexcept {
    using limits = std::numeric_limits<T>;

    static_assert(limits::radix == 2);
    static_assert(limits::has_infinity && limits::has_quiet_NaN);

    if (x != x || x == T{0} || x == limits::infinity()) {
        return x;
    }

    if (x < T{0}) {
        return limits::quiet_NaN();
    }

    T scale = T{1};

    while (x >= T{0x1p64}) {
        x *= T{0x1p-64};
        scale *= T{0x1p32};
    }

    while (x < T{0x1p-64}) {
        x *= T{0x1p64};
        scale *= T{0x1p-32};
    }

    while (x >= T{4}) {
        x *= T{0.25};
        scale *= T{2};
    }

    while (x < T{1}) {
        x *= T{4};
        scale *= T{0.5};
    }

    T current = T{2};

    for (std::size_t n = 0; n < limits::digits; n++) {
        const T next = (current + x / current) * T{0.5};

        if (next >= current) {
            break;
        }

        current = next;
    }

    return current * scale;
}

template <std::floating_point T>
[[nodiscard]]
constexpr T sqrt_constexpr(T x) noexcept {
    using work_t = sqrt_work_type_t<T>;

    return static_cast<T>(sqrt_constexpr_impl(static_cast<work_t>(x)));
}

} // namespace detail

template <typename dtype = void>
constexpr void sqrt_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;

    const calc_t x = static_cast<calc_t>(in);

    if constexpr (core::bool_c<decltype(in)>) {
        // sqrt(false) == 0, sqrt(true) == 1.
        out = x;

    } else if (std::is_constant_evaluated()) {
        // NOTE: std::sqrt is not required to be constexpr in C++20.
        out = detail::sqrt_constexpr(x);

    } else {
        out = std::sqrt(x);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(auto &&in, out_t &&out = out_t{std::nullopt},
                                  where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::sqrt_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sqrt.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/fill.hpp
/**
 * @file
 * @brief Fill utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void fill_ufunc(auto &&out, auto &&val) { out = val; }

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO>
constexpr void fill(auto &&out, auto &&val) {
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    core::batch<backend>(
        [&](auto &&...elems) {
            ufunc::fill_ufunc(std::forward<decltype(elems)>(elems)...,
                              std::forward<decltype(val)>(val));
        },
        out_mds);
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/fill.hpp

namespace mdtensor::linalg {
namespace ufunc {

[[nodiscard]] constexpr bool cholesky_upper_ufunc(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(in_mds)::index_type;
    using value_t = typename decltype(out_mds)::value_type;

    const index_t n = in_mds.extent(0);

    // create zero matrix for output
    fill(out_mds, 0);

    // perform the upper Cholesky decomposition
    for (index_t i = 0; i < n; i++) {
        for (index_t j = i; j < n; j++) {
            value_t sum = 0;

            for (index_t k = 0; k < i; k++) {
                sum += out_mds(k, i) * out_mds(k, j);
            }

            if (i == j) {
                const auto diag = in_mds(i, i) - sum;

                if (diag <= 0) {
                    return false;
                }

                out_mds(i, i) = sqrt(diag);

            } else {
                if (out_mds(i, i) <= 0) {
                    return false;
                }

                out_mds(i, j) = (in_mds(i, j) - sum) / out_mds(i, i);
            }
        }
    }

    return true;
}

[[nodiscard]] constexpr bool cholesky_lower_ufunc(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(in_mds)::index_type;
    using value_t = typename decltype(out_mds)::value_type;

    const index_t n = in_mds.extent(0);

    // create zero matrix for output
    fill(out_mds, 0);

    // perform the cholesky decomposition
    for (index_t i = 0; i < n; i++) {
        for (index_t j = 0; j <= i; j++) {
            value_t sum = 0;

            for (index_t k = 0; k < j; k++) {
                sum += out_mds(i, k) * out_mds(j, k);
            }

            if (i == j) {
                const auto diag = in_mds(i, i) - sum;

                if (diag <= 0) {
                    return false;
                }

                out_mds(i, j) = sqrt(diag);

            } else {
                if (out_mds(j, j) <= 0) {
                    return false;
                }

                out_mds(i, j) = (in_mds(i, j) - sum) / out_mds(j, j);
            }
        }
    }

    return true;
}

template <bool upper>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    if constexpr (upper) {
        return cholesky_upper_ufunc(std::forward<decltype(in)>(in),
                                    std::forward<decltype(out)>(out));

    } else {
        return cholesky_lower_ufunc(std::forward<decltype(in)>(in),
                                    std::forward<decltype(out)>(out));
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        core::batch<backend>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::cholesky_ufunc<upper_v>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            valid);
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{out_md, valid};
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/cholesky.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/inv.hpp
/**
 * @file
 * @brief Matrix inverse utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/absolute.hpp
/**
 * @file
 * @brief Element-wise absolute value utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void absolute_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (!std::is_signed_v<std::remove_cvref_t<decltype(in)>>) {
        out = in;

    } else if (std::is_constant_evaluated()) {
        // NOTE: std::abs is not required to be constexpr in C++20.
        out = in < 0 ? -in : in;

    } else {
        out = std::abs(in);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto absolute(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::absolute_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/absolute.hpp

#ifdef MDTENSOR_USE_EIGEN
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen.hpp
/**
 * @file
 * @brief Eigen interop utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_extent.hpp
/**
 * @file
 * @brief Eigen extent interop utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <Eigen/Dense>


namespace mdtensor::core::eigen {

template <std::size_t Extent>
[[nodiscard]] consteval int to_eigen_static_extent() {
    static_assert(
        Extent == core::dyn ||
            Extent <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
        "Static extent value exceeds maximum int value for Eigen mapping.");

    if constexpr (Extent == core::dyn) {
        return Eigen::Dynamic;

    } else {
        return static_cast<int>(Extent);
    }
}

template <core::integral_c ext_t>
[[nodiscard]] constexpr Eigen::Index to_eigen_extent(ext_t &&ext) {
    if constexpr (std::signed_integral<ext_t>) {
        if (ext < 0) {
            throw std::invalid_argument(
                "Negative extent value is invalid for Eigen mapping.");
        }
    }

    if (!std::in_range<Eigen::Index>(ext)) {
        throw std::invalid_argument(
            "Extent value exceeds maximum int value for Eigen mapping.");
    }

    return static_cast<Eigen::Index>(ext);
}

} // namespace mdtensor::core::eigen
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_extent.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_matrix.hpp
/**
 * @file
 * @brief Eigen matrix interop utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core::eigen {
namespace detail {

template <typename T> consteval bool is_eigen_matrix_mappable_impl() {
    using mds_t = decltype(to_mdspan(std::declval<T>()));

    using element_t = typename mds_t::element_type;
    using layout_t = typename mds_t::layout_type;
    using accessor_t = typename mds_t::accessor_type;

    constexpr bool supported_layout =
        std::same_as<layout_t, core::stdex::layout_right> ||
        std::same_as<layout_t, core::stdex::layout_left>;

    constexpr bool supported_accessor =
        std::same_as<accessor_t, core::stdex::default_accessor<element_t>>;

    return mds_t::rank() == 2 && supported_layout && supported_accessor &&
           mds_t::is_always_unique() && mds_t::is_always_exhaustive() &&
           mds_t::is_always_strided();
}

template <typename T>
struct is_eigen_matrix_mappable
    : std::bool_constant<is_eigen_matrix_mappable_impl<T>()> {};

template <typename T>
inline constexpr bool is_eigen_matrix_mappable_v =
    is_eigen_matrix_mappable<T>::value;

template <typename Layout, int Rows, int Cols>
consteval int get_storage_option() {
    if constexpr (Rows == 1 && Cols != 1) {
        return Eigen::RowMajor;

    } else if constexpr (Cols == 1 && Rows != 1) {
        return Eigen::ColMajor;

    } else if constexpr (std::same_as<Layout, core::stdex::layout_right>) {
        return Eigen::RowMajor;

    } else {
        return Eigen::ColMajor;
    }
}

} // namespace detail

template <typename T>
concept eigen_matrix_mappable_c =
    detail::is_eigen_matrix_mappable_v<std::remove_cvref_t<T>>;

namespace detail {

template <typename in_t>
    requires eigen_matrix_mappable_c<in_t>
[[nodiscard]] auto make_eigen_matrix_view(in_t &&in) {
    const auto in_mds = core::to_mdspan(std::forward<in_t>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 2,
                  "Input tensor must be rank-2 for Eigen matrix mapping.");

    constexpr int static_rows =
        to_eigen_static_extent<in_mds_t::static_extent(0)>();
    constexpr int static_cols =
        to_eigen_static_extent<in_mds_t::static_extent(1)>();
    constexpr auto option =
        detail::get_storage_option<typename in_mds_t::layout_type, static_rows,
                                   static_cols>();

    const Eigen::Index rows = to_eigen_extent(in_mds.extent(0));
    const Eigen::Index cols = to_eigen_extent(in_mds.extent(1));

    using matrix_t = Eigen::Matrix<typename in_mds_t::value_type, static_rows,
                                   static_cols, option>;

    using map_t = Eigen::Map<
        std::conditional_t<std::is_const_v<typename in_mds_t::element_type>,
                           const matrix_t, matrix_t>,
        Eigen::Unaligned>;

    if constexpr (static_rows == Eigen::Dynamic ||
                  static_cols == Eigen::Dynamic) {
        return map_t{in_mds.data_handle(), rows, cols};

    } else {
        return map_t{in_mds.data_handle()};
    }
}

[[nodiscard]] auto make_eigen_matrix_copy(auto &&in) {
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 2,
                  "Input tensor must be rank-2 for Eigen matrix copy.");

    constexpr int static_rows =
        to_eigen_static_extent<in_mds_t::static_extent(0)>();
    constexpr int static_cols =
        to_eigen_static_extent<in_mds_t::static_extent(1)>();
    constexpr auto option =
        detail::get_storage_option<typename in_mds_t::layout_type, static_rows,
                                   static_cols>();

    using matrix_t = Eigen::Matrix<typename in_mds_t::value_type, static_rows,
                                   static_cols, option>;

    matrix_t out{};

    if constexpr (static_rows == Eigen::Dynamic ||
                  static_cols == Eigen::Dynamic) {
        out.resize(to_eigen_extent(in_mds.extent(0)),
                   to_eigen_extent(in_mds.extent(1)));
    }

    using index_t = typename in_mds_t::index_type;

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        for (index_t j = 0; j < in_mds.extent(1); j++) {
            out.coeffRef(i, j) = in_mds(i, j);
        }
    }

    return out;
}

} // namespace detail

template <CopyMode copy = CopyMode::AUTO>
[[nodiscard]] auto to_eigen_matrix(auto &&in) {
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 2,
                  "Input tensor must be rank-2 for Eigen matrix conversion.");

    constexpr bool can_borrow =
        std::is_lvalue_reference_v<decltype(in)> ||
        core::mdspan_c<std::remove_cvref_t<decltype(in)>>;

    constexpr bool can_map = eigen_matrix_mappable_c<decltype(in_mds)>;

    if constexpr (copy == CopyMode::AUTO) {
        if constexpr (can_borrow && can_map) {
            return detail::make_eigen_matrix_view(in_mds);

        } else {
            return detail::make_eigen_matrix_copy(in_mds);
        }

    } else if constexpr (copy == CopyMode::TRUE) {
        return detail::make_eigen_matrix_copy(in_mds);

    } else if constexpr (copy == CopyMode::FALSE) {
        static_assert(can_borrow,
                      "Eigen matrix conversion error: zero-copy mapping cannot "
                      "bind to a temporary owning tensor.");
        static_assert(
            can_map,
            "Eigen matrix conversion error: zero-copy mapping requires a "
            "rank-2, unique, strided mdspan with direct scalar storage.");

        return detail::make_eigen_matrix_view(in_mds);
    }
}

} // namespace mdtensor::core::eigen
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_matrix.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_vector.hpp
/**
 * @file
 * @brief Eigen vector interop utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core::eigen {
namespace detail {

template <typename T>
[[nodiscard]] consteval bool is_eigen_vector_mappable_impl() {
    using mds_t = decltype(to_mdspan(std::declval<T>()));

    using element_t = typename mds_t::element_type;
    using layout_t = typename mds_t::layout_type;
    using accessor_t = typename mds_t::accessor_type;

    constexpr bool supported_layout =
        std::same_as<layout_t, core::stdex::layout_right> ||
        std::same_as<layout_t, core::stdex::layout_left> ||
        std::same_as<layout_t, core::stdex::layout_stride>;

    constexpr bool supported_accessor =
        std::same_as<accessor_t, core::stdex::default_accessor<element_t>>;

    return mds_t::rank() == 1 && supported_layout && supported_accessor &&
           !std::is_volatile_v<element_t> && mds_t::is_always_unique() &&
           mds_t::is_always_strided() &&
           std::convertible_to<typename mds_t::data_handle_type, element_t *>;
}

template <typename T>
struct is_eigen_vector_mappable
    : std::bool_constant<is_eigen_vector_mappable_impl<T>()> {};

template <typename T>
inline constexpr bool is_eigen_vector_mappable_v =
    is_eigen_vector_mappable<T>::value;

} // namespace detail

template <typename T>
concept eigen_vector_mappable_c =
    detail::is_eigen_vector_mappable_v<std::remove_cvref_t<T>>;

namespace detail {

template <bool col = true, typename in_t>
    requires eigen_vector_mappable_c<in_t>
[[nodiscard]] auto make_eigen_vector_view(in_t &&in) {
    const auto in_mds = core::to_mdspan(std::forward<in_t>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 1,
                  "Input tensor must be rank-1 for Eigen vector mapping.");

    constexpr int static_size =
        to_eigen_static_extent<in_mds_t::static_extent(0)>();
    constexpr int static_rows = col ? static_size : 1;
    constexpr int static_cols = col ? 1 : static_size;
    constexpr auto option = col ? Eigen::ColMajor : Eigen::RowMajor;

    using vector_t = Eigen::Matrix<typename in_mds_t::value_type, static_rows,
                                   static_cols, option>;

    using stride_t = Eigen::InnerStride<Eigen::Dynamic>;

    using map_t = Eigen::Map<
        std::conditional_t<std::is_const_v<typename in_mds_t::element_type>,
                           const vector_t, vector_t>,
        Eigen::Unaligned, stride_t>;

    const stride_t stride{to_eigen_extent(in_mds.stride(0))};

    if constexpr (static_size == Eigen::Dynamic) {
        return map_t{in_mds.data_handle(), to_eigen_extent(in_mds.extent(0)),
                     stride};

    } else {
        return map_t{in_mds.data_handle(), stride};
    }
}

template <bool col = true>
[[nodiscard]] auto make_eigen_vector_copy(auto &&in) {
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 1,
                  "Input tensor must be rank-1 for Eigen vector copy.");

    constexpr int static_size =
        to_eigen_static_extent<in_mds_t::static_extent(0)>();
    constexpr int static_rows = col ? static_size : 1;
    constexpr int static_cols = col ? 1 : static_size;
    constexpr auto option = col ? Eigen::ColMajor : Eigen::RowMajor;

    using vector_t = Eigen::Matrix<typename in_mds_t::value_type, static_rows,
                                   static_cols, option>;

    auto out = [&]() {
        if constexpr (static_size == Eigen::Dynamic) {
            return vector_t{to_eigen_extent(in_mds.extent(0))};

        } else {
            return vector_t{};
        }
    }();

    using index_t = typename in_mds_t::index_type;

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        out.coeffRef(i) = in_mds(i);
    }

    return out;
}

} // namespace detail

template <bool col = true, CopyMode copy = CopyMode::AUTO>
[[nodiscard]] auto to_eigen_vector(auto &&in) {
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    static_assert(in_mds_t::rank() == 1,
                  "Input tensor must be rank-1 for Eigen vector conversion.");

    constexpr bool can_borrow =
        std::is_lvalue_reference_v<decltype(in)> ||
        core::mdspan_c<std::remove_cvref_t<decltype(in)>>;

    constexpr bool can_map = eigen_vector_mappable_c<decltype(in_mds)>;

    if constexpr (copy == CopyMode::AUTO) {
        if constexpr (can_borrow && can_map) {
            return detail::make_eigen_vector_view<col>(in_mds);

        } else {
            return detail::make_eigen_vector_copy<col>(in_mds);
        }

    } else if constexpr (copy == CopyMode::TRUE) {
        return detail::make_eigen_vector_copy<col>(in_mds);

    } else if constexpr (copy == CopyMode::FALSE) {
        static_assert(can_borrow,
                      "Eigen vector conversion error: zero-copy mapping cannot "
                      "bind to a temporary owning tensor.");
        static_assert(
            can_map,
            "Eigen vector conversion error: zero-copy mapping requires a "
            "rank-1, unique, strided mdspan with direct scalar storage.");

        return detail::make_eigen_vector_view<col>(in_mds);
    }
}

} // namespace mdtensor::core::eigen
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen_vector.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/core/external/eigen/eigen.hpp
#endif

namespace mdtensor::linalg {
namespace ufunc {

[[nodiscard]] constexpr bool inv_ufunc_native(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(in_mds)::index_type;

    auto in_copy = copy(in_mds);
    static_cast<void>(eye(out_mds.extents(), 0, out_mds));

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        index_t pivot_row = i;
        auto max_abs = absolute(in_copy(i, i));

        for (index_t row = i + 1; row < in_mds.extent(0); row++) {
            const auto candidate = absolute(in_copy(row, i));

            if (candidate > max_abs) {
                max_abs = candidate;
                pivot_row = row;
            }
        }

        if (max_abs == 0) {
            // Handle error: singular matrix (no inverse)
            return false;
        }

        if (pivot_row != i) {
            for (index_t j = 0; j < in_mds.extent(0); j++) {
                std::swap(in_copy(i, j), in_copy(pivot_row, j));
                std::swap(out_mds(i, j), out_mds(pivot_row, j));
            }
        }

        const auto pivot = in_copy(i, i);

        for (index_t j = 0; j < in_mds.extent(0); j++) {
            in_copy(i, j) /= pivot;
            out_mds(i, j) /= pivot;
        }

        for (index_t j = 0; j < in_mds.extent(0); j++) {
            if (i == j) {
                continue;
            }

            const auto factor = in_copy(j, i);

            if (factor == 0) {
                continue;
            }

            for (index_t k = 0; k < in_mds.extent(0); k++) {
                in_copy(j, k) -= factor * in_copy(i, k);
                out_mds(j, k) -= factor * out_mds(i, k);
            }
        }
    }

    return true;
}

#ifdef MDTENSOR_USE_EIGEN

[[nodiscard]] constexpr bool inv_ufunc_eigen(auto &&in, auto &&out) {
    const auto ein =
        core::eigen::to_eigen_matrix(std::forward<decltype(in)>(in));
    auto eout = core::eigen::to_eigen_matrix<core::CopyMode::FALSE>(
        std::forward<decltype(out)>(out));

    eout = ein.inverse();

    return true;
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto inv(auto &&in, out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    if constexpr (
#ifdef MDTENSOR_USE_EIGEN
        backend == core::Backend::EIGEN
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_EIGEN
        core::batch<core::Backend::NATIVE>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid =
                    ufunc::inv_ufunc_eigen(std::forward<decltype(in)>(in),
                                           std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            valid);
#endif

    } else {
        core::batch<backend>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid =
                    ufunc::inv_ufunc_native(std::forward<decltype(in)>(in),
                                            std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            valid);
    }

    return std::pair{out_md, valid};
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/inv.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/lu.hpp
/**
 * @file
 * @brief LU decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::linalg {
namespace ufunc {

constexpr void lu_p_indices_ufunc(auto &&in, auto &&p_indices, auto &&l,
                                  auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_indices_mds =
        core::to_output_mdspan(std::forward<decltype(p_indices)>(p_indices));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using p_indices_mds_t = decltype(p_indices_mds);

    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    assert(p_indices_mds.extent(0) == m);
    assert(l_mds.extent(0) == m);
    assert(l_mds.extent(1) == k);
    assert(u_mds.extent(0) == k);
    assert(u_mds.extent(1) == n);

    // initialize
    auto in_copy = copy(in_mds);
    auto row_order = empty<index_t>(core::extents<index_t, m_s>{m});
    for (index_t i = 0; i < m; i++) {
        row_order(i) = i;
    }

    // Compute LU decomposition with partial pivoting
    for (index_t i = 0; i < k; i++) {
        // find maximum element in the current column
        index_t pivot_row = i;
        auto max_abs = absolute(in_copy(i, i));

        for (index_t j = i + 1; j < m; j++) {
            const auto candidate = absolute(in_copy(j, i));
            if (candidate > max_abs) {
                max_abs = candidate;
                pivot_row = j;
            }
        }

        // swap row if necessary
        if (pivot_row != i) {
            for (index_t j = 0; j < n; j++) {
                std::swap(in_copy(i, j), in_copy(pivot_row, j));
            }
            std::swap(row_order(i), row_order(pivot_row));
        }

        // no multiplier can be formed
        if (max_abs == 0) {
            continue;
        }

        // compute the multipliers and update the U matrix
        for (index_t j = i + 1; j < m; j++) {
            in_copy(j, i) /= in_copy(i, i);

            const auto factor = in_copy(j, i);

            for (index_t k = i + 1; k < n; k++) {
                in_copy(j, k) -= factor * in_copy(i, k);
            }
        }
    }

    // Generate P
    for (index_t i = 0; i < m; i++) {
        p_indices_mds(row_order(i)) =
            static_cast<typename p_indices_mds_t::value_type>(i);
    }

    // Generate L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            if (i > j) {
                l_mds(i, j) = in_copy(i, j);

            } else if (i == j) {
                l_mds(i, j) = 1;

            } else {
                l_mds(i, j) = 0;
            }
        }
    }

    // Generate U
    for (index_t i = 0; i < k; i++) {
        for (index_t j = 0; j < n; j++) {
            if (i <= j) {
                u_mds(i, j) = in_copy(i, j);

            } else {
                u_mds(i, j) = 0;
            }
        }
    }
}

constexpr void lu_full_ufunc(auto &&in, auto &&p, auto &&l, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_mds = core::to_output_mdspan(std::forward<decltype(p)>(p));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using p_mds_t = decltype(p_mds);

    using index_t = typename p_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);

    auto p_indices = empty<index_t>(core::extents<index_t, m_s>{m});

    lu_p_indices_ufunc(in_mds, p_indices, l_mds, u_mds);

    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < m; j++) {
            p_mds(i, j) = (j == p_indices(i) ? 1 : 0);
        }
    }
}

constexpr void lu_permute_l_ufunc(auto &&in, auto &&pl, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto pl_mds = core::to_output_mdspan(std::forward<decltype(pl)>(pl));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using pl_mds_t = decltype(pl_mds);

    using index_t = typename in_mds_t::index_type;
    using value_t = typename pl_mds_t::value_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);
    constexpr std::size_t n_s = in_mds_t::static_extent(1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    auto p_indices = empty<index_t>(core::extents<index_t, m_s>{m});
    auto l = empty<value_t>(core::extents<index_t, m_s, k_s>{m, k});

    lu_p_indices_ufunc(in_mds, p_indices, l, u_mds);

    // Apply the permutation to L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            pl_mds(i, j) = l(p_indices(i), j);
        }
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto [p_indices_md, l_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        std::forward<decltype(out_tuple)>(out_tuple), std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s>{m},
                   core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::lu_p_indices_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds,
        p_indices_md, l_md, u_md);

    return std::tuple{p_indices_md, l_md, u_md};
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto [p_md, l_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        std::forward<decltype(out_tuple)>(out_tuple), std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s, m_s>{m, m},
                   core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::lu_full_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds, p_md,
        l_md, u_md);

    return std::tuple{p_md, l_md, u_md};
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto [pl_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        std::forward<decltype(out_tuple)>(out_tuple), std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::lu_permute_l_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2>{},
        std::integer_sequence<bool, true, false, false>{}, in_mds, pl_md, u_md);

    return std::tuple{pl_md, u_md};
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    static_assert(!(permute_l && p_indices),
                  "lu cannot return both permuted L and P indices.");

    if constexpr (permute_l) {
        return lu_permute_l<dtype, backend>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else if constexpr (p_indices) {
        return lu_p_indices<dtype, backend>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else {
        return lu_full<dtype, backend>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));
    }
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/lu.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/matmul.hpp
/**
 * @file
 * @brief Matrix-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/expand_dims.hpp
/**
 * @file
 * @brief Dimension expansion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_dims(auto &&in, std::integer_sequence<axes_t, axes...>) {
    return core::expand_dims(std::forward<decltype(in)>(in),
                             std::integer_sequence<axes_t, axes...>{});
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto expand_dims(auto &&in) {
    return core::expand_dims<axes...>(std::forward<decltype(in)>(in));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/expand_dims.hpp

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/matvec.hpp
/**
 * @file
 * @brief Matrix-vector multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



#ifdef MDTENSOR_USE_EIGEN
#endif

namespace mdtensor::linalg {
namespace ufunc {

constexpr void matvec_ufunc_native_noalias(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using calc_t =
        core::common_value_type_t<decltype(in1_mds), decltype(in2_mds)>;

    using out_index_t = typename decltype(out_mds)::index_type;
    using in1_index_t = typename decltype(in1_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        out_mds(i) = 0;

        for (in1_index_t j = 0; j < in1_mds.extent(1); j++) {
            out_mds(i) += static_cast<calc_t>(in1_mds(i, j)) *
                          static_cast<calc_t>(in2_mds(j));
        }
    }
}

constexpr void matvec_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    bool need_copy = false;

    if (std::is_constant_evaluated()) {
        need_copy = true;

    } else if ((void *)in1_mds.data_handle() == (void *)out_mds.data_handle() ||
               (void *)in2_mds.data_handle() == (void *)out_mds.data_handle()) {
        need_copy = true;
    }

    if (!need_copy) {
        matvec_ufunc_native_noalias(in1_mds, in2_mds, out_mds);

    } else {
        auto out_tmp = empty_like(out_mds);
        matvec_ufunc_native_noalias(in1_mds, in2_mds, out_tmp);
        copyto(out_mds, out_tmp);
    }
}

#ifdef MDTENSOR_USE_EIGEN

inline void matvec_ufunc_eigen(auto &&in1, auto &&in2, auto &&out) {
    const auto ein1 = core::eigen::to_eigen_matrix(in1);
    const auto ein2 = core::eigen::to_eigen_vector<true>(in2);
    auto eout = core::eigen::to_eigen_vector<true, core::CopyMode::FALSE>(out);

    using calc_t = core::promote_type_t<typename decltype(ein1)::Scalar,
                                        typename decltype(ein2)::Scalar>;

    eout = (ein1.template cast<calc_t>() * ein2.template cast<calc_t>())
               .template cast<typename decltype(eout)::Scalar>();
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_left<1>(
        core::slice_extents_from_right<2>(in1_mds.extents()));

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), std::index_sequence<2, 1>{},
        uout_exts, in1_mds, in2_mds);

    if constexpr (
#ifdef MDTENSOR_USE_EIGEN
        backend == core::Backend::EIGEN
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_EIGEN
        core::batch<core::Backend::NATIVE>(
            [](auto &&...elems) {
                ufunc::matvec_ufunc_eigen(
                    std::forward<decltype(elems)>(elems)...);
            },
            std::index_sequence<2, 1, 1>{},
            std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
            out_md);
#endif

    } else {
        core::batch<backend>(
            [](auto &&...elems) {
                ufunc::matvec_ufunc_native(
                    std::forward<decltype(elems)>(elems)...);
            },
            std::index_sequence<2, 1, 1>{},
            std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
            out_md);
    }

    return out_md;
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/matvec.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/vecmat.hpp
/**
 * @file
 * @brief Vector-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



#ifdef MDTENSOR_USE_EIGEN
#endif

namespace mdtensor::linalg {
namespace ufunc {

constexpr void vecmat_ufunc_native_noalias(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using calc_t =
        core::common_value_type_t<decltype(in1_mds), decltype(in2_mds)>;

    using out_index_t = typename decltype(out_mds)::index_type;
    using in1_index_t = typename decltype(in1_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        out_mds(i) = 0;

        for (in1_index_t j = 0; j < in1_mds.extent(0); j++) {
            out_mds(i) += static_cast<calc_t>(in1_mds(j)) *
                          static_cast<calc_t>(in2_mds(j, i));
        }
    }
}

constexpr void vecmat_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    bool need_copy = false;

    if (std::is_constant_evaluated()) {
        need_copy = true;

    } else if ((void *)in1_mds.data_handle() == (void *)out_mds.data_handle() ||
               (void *)in2_mds.data_handle() == (void *)out_mds.data_handle()) {
        need_copy = true;
    }

    if (!need_copy) {
        vecmat_ufunc_native_noalias(in1_mds, in2_mds, out_mds);

    } else {
        auto out_tmp = empty_like(out_mds);
        vecmat_ufunc_native_noalias(in1_mds, in2_mds, out_tmp);
        copyto(out_mds, out_tmp);
    }
}

#ifdef MDTENSOR_USE_EIGEN

inline void vecmat_ufunc_eigen(auto &&in1, auto &&in2, auto &&out) {
    const auto ein1 = core::eigen::to_eigen_vector<false>(in1);
    const auto ein2 = core::eigen::to_eigen_matrix(in2);
    auto eout = core::eigen::to_eigen_vector<false, core::CopyMode::FALSE>(out);

    using calc_t = core::promote_type_t<typename decltype(ein1)::Scalar,
                                        typename decltype(ein2)::Scalar>;

    eout = (ein1.template cast<calc_t>() * ein2.template cast<calc_t>())
               .template cast<typename decltype(eout)::Scalar>();
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_left<1>(
        core::slice_extents_from_right<2>(in2_mds.extents()));

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), std::index_sequence<1, 2>{},
        uout_exts, in1_mds, in2_mds);

    if constexpr (
#ifdef MDTENSOR_USE_EIGEN
        backend == core::Backend::EIGEN
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_EIGEN
        core::batch<core::Backend::NATIVE>(
            [](auto &&...elems) {
                ufunc::vecmat_ufunc_eigen(
                    std::forward<decltype(elems)>(elems)...);
            },
            std::index_sequence<1, 2, 1>{},
            std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
            out_md);
#endif

    } else {
        core::batch<backend>(
            [](auto &&...elems) {
                ufunc::vecmat_ufunc_native(
                    std::forward<decltype(elems)>(elems)...);
            },
            std::index_sequence<1, 2, 1>{},
            std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
            out_md);
    }

    return out_md;
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/vecmat.hpp

#ifdef MDTENSOR_USE_EIGEN
#endif

namespace mdtensor::linalg {
namespace ufunc {

constexpr void matmul_ufunc_native_noalias(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using calc_t =
        core::common_value_type_t<decltype(in1_mds), decltype(in2_mds)>;

    using out_index_t = typename decltype(out_mds)::index_type;
    using in1_index_t = typename decltype(in1_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        for (out_index_t j = 0; j < out_mds.extent(1); j++) {
            out_mds(i, j) = 0;

            for (in1_index_t k = 0; k < in1_mds.extent(1); k++) {
                out_mds(i, j) += static_cast<calc_t>(in1_mds(i, k)) *
                                 static_cast<calc_t>(in2_mds(k, j));
            }
        }
    }
}

constexpr void matmul_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    bool need_copy = false;

    if (std::is_constant_evaluated()) {
        need_copy = true;

    } else if ((void *)in1_mds.data_handle() == (void *)out_mds.data_handle() ||
               (void *)in2_mds.data_handle() == (void *)out_mds.data_handle()) {
        need_copy = true;
    }

    if (!need_copy) {
        matmul_ufunc_native_noalias(in1_mds, in2_mds, out_mds);

    } else {
        auto out_tmp = empty_like(out_mds);
        matmul_ufunc_native_noalias(in1_mds, in2_mds, out_tmp);
        copyto(out_mds, out_tmp);
    }
}

#ifdef MDTENSOR_USE_EIGEN

inline void matmul_ufunc_eigen(auto &&in1, auto &&in2, auto &&out) {
    const auto ein1 = core::eigen::to_eigen_matrix(in1);
    const auto ein2 = core::eigen::to_eigen_matrix(in2);
    auto eout = core::eigen::to_eigen_matrix<core::CopyMode::FALSE>(out);

    using calc_t = core::promote_type_t<typename decltype(ein1)::Scalar,
                                        typename decltype(ein2)::Scalar>;

    eout = (ein1.template cast<calc_t>() * ein2.template cast<calc_t>())
               .template cast<typename decltype(eout)::Scalar>();
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr bool is_in1_mds_1d = (decltype(in1_mds)::rank() == 1);
    constexpr bool is_in2_mds_1d = (decltype(in2_mds)::rank() == 1);

    if constexpr (is_in1_mds_1d && !is_in2_mds_1d) {
        return vecmat<dtype, backend>(in1_mds, in2_mds,
                                      std::forward<decltype(out)>(out));

    } else if constexpr (!is_in1_mds_1d && is_in2_mds_1d) {
        return matvec<dtype, backend>(in1_mds, in2_mds,
                                      std::forward<decltype(out)>(out));

    } else {
        using calc_t =
            core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

        const auto uin1_exts =
            core::slice_extents_from_right<2>(in1_mds.extents());
        const auto uin2_exts =
            core::slice_extents_from_right<2>(in2_mds.extents());
        const auto uout_exts =
            core::compose_extents(core::slice_extents_from_left<1>(uin1_exts),
                                  core::slice_extents_from_right<1>(uin2_exts));

        auto out_md = core::resolve_broadcasted_output<calc_t>(
            std::forward<decltype(out)>(out), std::index_sequence<2, 2>{},
            uout_exts, in1_mds, in2_mds);

        if constexpr (
#ifdef MDTENSOR_USE_EIGEN
            backend == core::Backend::EIGEN
#else
            false
#endif
        ) {
#ifdef MDTENSOR_USE_EIGEN
            core::batch<core::Backend::NATIVE>(
                [](auto &&...elems) {
                    ufunc::matmul_ufunc_eigen(
                        std::forward<decltype(elems)>(elems)...);
                },
                std::index_sequence<2, 2, 2>{},
                std::integer_sequence<bool, true, true, false>{}, in1_mds,
                in2_mds, out_md);
#endif

        } else {
            core::batch<backend>(
                [](auto &&...elems) {
                    ufunc::matmul_ufunc_native(
                        std::forward<decltype(elems)>(elems)...);
                },
                std::index_sequence<2, 2, 2>{},
                std::integer_sequence<bool, true, true, false>{}, in1_mds,
                in2_mds, out_md);
        }

        return out_md;
    }
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/matmul.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/norm.hpp
/**
 * @file
 * @brief Vector norm (L2) utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sum.hpp
/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/all.hpp
/**
 * @file
 * @brief Logical all-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_and.hpp
/**
 * @file
 * @brief Element-wise logical AND utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void logical_and_ufunc(auto &&in1, auto &&in2, auto &&out,
                                 auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (static_cast<bool>(in1) && static_cast<bool>(in2));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_and(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
            where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::logical_and_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_and.hpp

namespace mdtensor {

template <bool keepdims = false, core::Backend backend = core::Backend::AUTO,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto all(auto &&in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    // TODO: move batch outside of reduce, add escape when out is initialized
    // and already false. and specialization

    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    if constexpr (sizeof...(axes) == 0) {
        bool init = false;

        const bool is_all_true = core::batch_while(
            [&](auto &&in_u, auto &&where_u) {
                static_cast<void>(core::initialize_ufunc(init, where_u));

                if constexpr (requires { static_cast<bool>(where_u); }) {
                    if (!static_cast<bool>(where_u)) {
                        return true;
                    }
                }

                return static_cast<bool>(in_u);
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);

        if (!init) {
            throw std::runtime_error(
                "mdtensor::all: cannot initialize output tensor.");
        }

        return is_all_true;

    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            std::forward<decltype(out)>(out),
            std::integer_sequence<axes_t, axes...>{},
            core::extents<std::uint8_t>{}, in_mds);

        auto init = full_like<bool>(out_md, false);

        core::reduce<keepdims>(
            [&](auto &&...elems) {
                core::batch<backend>(
                    [](auto &&in_u, auto &&out_u, auto &&init_u,
                       auto &&where_u) {
                        if (core::initialize_ufunc(
                                std::forward<decltype(init_u)>(init_u),
                                std::forward<decltype(where_u)>(where_u))) {
                            ufunc::copy_ufunc<bool>(
                                std::forward<decltype(in_u)>(in_u),
                                std::forward<decltype(out_u)>(out_u));

                        } else {
                            ufunc::logical_and_ufunc(
                                std::forward<decltype(in_u)>(in_u),
                                std::forward<decltype(out_u)>(out_u),
                                std::forward<decltype(out_u)>(out_u),
                                std::forward<decltype(where_u)>(where_u));
                        }
                    },
                    std::integer_sequence<bool, true, false, false, true>{},
                    std::forward<decltype(elems)>(elems)...);
            },
            std::integer_sequence<axes_t, axes...>{},
            std::integer_sequence<bool, true, false, false, true>{}, in_mds,
            out_md, init, where_mds);

        if (!core::batch_while([](auto &&init_u) { return init_u; }, init)) {
            throw std::runtime_error(
                "mdtensor::all: cannot initialize output tensor.");
        }

        return out_md;
    }
}

template <core::Backend backend = core::Backend::AUTO,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<where_t>)
[[nodiscard]] constexpr bool all(auto &&in,
                                 where_t &&where = where_t{std::nullopt}) {
    return all<false, backend>(std::forward<decltype(in)>(in),
                               std::index_sequence<>{}, std::nullopt,
                               std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/all.hpp

namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(auto &&in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_reduced_output<calc_t, keepdims>(
        std::forward<decltype(out)>(out),
        std::integer_sequence<axes_t, axes...>{}, core::extents<std::uint8_t>{},
        in_mds);

    auto init = full_like<bool>(out_md, false);

    if constexpr (!core::nullopt_t_c<decltype(initial)>) {
        static_cast<void>(full_like<void>(
            out_md, std::forward<decltype(initial)>(initial), out_md));
        fill(init, true);
    }

    core::reduce<keepdims>(
        [&](auto &&...elems) {
            core::batch<backend>(
                [](auto &&in_u, auto &&out_u, auto &&init_u, auto &&where_u) {
                    if (core::initialize_ufunc(
                            std::forward<decltype(init_u)>(init_u),
                            std::forward<decltype(where_u)>(where_u))) {
                        ufunc::copy_ufunc(std::forward<decltype(in_u)>(in_u),
                                          std::forward<decltype(out_u)>(out_u));

                    } else {
                        ufunc::add_ufunc(
                            std::forward<decltype(in_u)>(in_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(where_u)>(where_u));
                    }
                },
                std::integer_sequence<bool, true, false, false, true>{},
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<axes_t, axes...>{},
        std::integer_sequence<bool, true, false, false, true>{}, in_mds, out_md,
        init, std::forward<decltype(where)>(where));

    if (!all(init)) {
        throw std::runtime_error(
            "mdtensor::sum: cannot initialize output tensor.");
    }

    return out_md;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto sum(auto &&in,
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    return sum<dtype, false, backend>(std::forward<decltype(in)>(in),
                                      std::index_sequence<>{}, std::nullopt,
                                      std::forward<decltype(initial)>(initial),
                                      std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sum.hpp

#ifdef MDTENSOR_USE_EIGEN
#endif

namespace mdtensor::linalg {
namespace ufunc {

[[nodiscard]] constexpr auto norm_ufunc_native(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = typename decltype(in_mds)::value_type;
    using index_t = typename decltype(in_mds)::index_type;

    value_t sum = 0;

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        sum += in_mds(i) * in_mds(i);
    }

    return sqrt(sum);
}

#ifdef MDTENSOR_USE_EIGEN

[[nodiscard]] constexpr auto norm_ufunc_eigen(auto &&in) {
    const auto ein =
        core::eigen::to_eigen_vector(std::forward<decltype(in)>(in));

    return ein.norm();
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(auto &&in,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), std::index_sequence<1>{},
        core::extents<std::uint8_t>{}, in_mds);

    if constexpr (backend == core::Backend::SIMD) {
        static_cast<void>(sum<void, false, backend>(
            multiply<void, backend>(in_mds, in_mds),
            std::integer_sequence<int, -1>{}, out_md));
        static_cast<void>(sqrt<void, backend>(out_md, out_md));

    } else if constexpr (
#ifdef MDTENSOR_USE_EIGEN
        backend == core::Backend::EIGEN
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_EIGEN
        core::batch<core::Backend::NATIVE>(
            [](auto &&in, auto &&out) {
                out = ufunc::norm_ufunc_eigen(std::forward<decltype(in)>(in));
            },
            std::index_sequence<1, 0>{},
            std::integer_sequence<bool, true, false>{}, in_mds, out_md);

#endif

    } else {
        core::batch<backend>(
            [](auto &&in, auto &&out) {
                out = ufunc::norm_ufunc_native(std::forward<decltype(in)>(in));
            },
            std::index_sequence<1, 0>{},
            std::integer_sequence<bool, true, false>{}, in_mds, out_md);
    }

    return out_md;
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/norm.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/solve.hpp
/**
 * @file
 * @brief Linear system solve utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::linalg {
namespace ufunc {

[[nodiscard]] constexpr bool solve_ufunc(auto &&a, auto &&b, auto &&x) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    const auto x_mds = core::to_output_mdspan(std::forward<decltype(x)>(x));

    using index_t = typename decltype(a_mds)::index_type;

    const index_t n = a_mds.extent(0);

    // LU decomposition of A
    const auto [p_indices, l, u] = lu_p_indices(a_mds);

    // check singularity
    for (index_t idx = 0; idx < n; idx++) {
        if (u(idx, idx) == 0) {
            return false;
        }
    }

    if constexpr (decltype(b_mds)::rank() == 1) {
        // initialize out
        for (index_t idx = 0; idx < n; idx++) {
            x_mds(p_indices(idx)) = b_mds(idx);
        }

        // forward substitution
        for (index_t idx = 0; idx < n; idx++) {
            for (index_t jdx = 0; jdx < idx; jdx++) {
                x_mds(idx) -= l(idx, jdx) * x_mds(jdx);
            }
        }

        // backward substitution
        for (index_t i = n; i > 0; i--) {
            const index_t idx = i - 1;

            for (index_t jdx = i; jdx < n; jdx++) {
                x_mds(idx) -= u(idx, jdx) * x_mds(jdx);
            }

            if (u(idx, idx) == 0) {
                return false;
            }

            x_mds(idx) /= u(idx, idx);
        }

    } else {
        const index_t nrhs = b_mds.extent(1);

        assert(x_mds.extent(1) == nrhs);

        for (index_t rhs = 0; rhs < nrhs; rhs++) {
            // initialize out
            for (index_t idx = 0; idx < n; idx++) {
                x_mds(p_indices(idx), rhs) = b_mds(idx, rhs);
            }

            // forward substitution
            for (index_t idx = 0; idx < n; idx++) {
                for (index_t jdx = 0; jdx < idx; jdx++) {
                    x_mds(idx, rhs) -= l(idx, jdx) * x_mds(jdx, rhs);
                }
            }

            // backward substitution
            for (index_t i = n; i > 0; i--) {
                const index_t idx = i - 1;

                for (index_t jdx = i; jdx < n; jdx++) {
                    x_mds(idx, rhs) -= u(idx, jdx) * x_mds(jdx, rhs);
                }

                if (u(idx, idx) == 0) {
                    return false;
                }

                x_mds(idx, rhs) /= u(idx, idx);
            }
        }
    }

    return true;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt}) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));

    using calc_t = core::calc_type_t<dtype, decltype(a_mds), decltype(b_mds)>;

    constexpr std::size_t rhs_rank = decltype(b_mds)::rank() == 1 ? 1 : 2;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), std::index_sequence<2, rhs_rank>{},
        core::slice_extents_from_right<rhs_rank>(b_mds.extents()), a_mds,
        b_mds);

    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2, rhs_rank>{}, core::extents<std::uint8_t>{},
        a_mds, b_mds);

    core::batch<backend>(
        [](auto &&a, auto &&b, auto &&o, auto &&valid) {
            valid = ufunc::solve_ufunc(std::forward<decltype(a)>(a),
                                       std::forward<decltype(b)>(b),
                                       std::forward<decltype(o)>(o));
        },
        std::index_sequence<2, rhs_rank, rhs_rank, 0>{},
        std::integer_sequence<bool, true, true, false, false>{}, a_mds, b_mds,
        out_md, valid);

    return std::pair{out_md, valid};
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/solve.hpp

namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    return linalg::matmul<dtype, backend>(std::forward<decltype(in1)>(in1),
                                          std::forward<decltype(in2)>(in2),
                                          std::forward<decltype(out)>(out));
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    return linalg::matvec<dtype, backend>(std::forward<decltype(in1)>(in1),
                                          std::forward<decltype(in2)>(in2),
                                          std::forward<decltype(out)>(out));
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    return linalg::vecmat<dtype, backend>(std::forward<decltype(in1)>(in1),
                                          std::forward<decltype(in2)>(in2),
                                          std::forward<decltype(out)>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/linalg/linalg.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logic.hpp
/**
 * @file
 * @brief Comparison and logical utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/allclose.hpp
/**
 * @file
 * @brief All-close comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isclose.hpp
/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using common_t = core::promote_type_t<decltype(in1), decltype(in2),
                                          decltype(rtol), decltype(atol)>;

    const bool is_in1_nan = isnan(in1);
    const bool is_in2_nan = isnan(in2);

    if (is_in1_nan || is_in2_nan) {
        // true if equal_nan is true and both inputs are nan
        out = equal_nan && is_in1_nan && is_in2_nan;

    } else if (in1 == in2) {
        // true when exact finite equality, signed zeroes, or same-sign
        // infinities
        out = true;

    } else if (isinf(in1) || isinf(in2)) {
        // false when one input is infinite and the other is finite or
        // opposite-sign infinity
        out = false;

    } else {
        out =
            absolute(static_cast<common_t>(in1) - static_cast<common_t>(in2)) <=
            (static_cast<common_t>(atol) +
             static_cast<common_t>(rtol) *
                 absolute(static_cast<common_t>(in2)));
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO, typename rtol_t = double,
          typename atol_t = double, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(auto &&in1, auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto rtol_mds =
        core::to_const_mdspan(std::forward<decltype(rtol)>(rtol));
    const auto atol_mds =
        core::to_const_mdspan(std::forward<decltype(atol)>(atol));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, rtol_mds, atol_mds);

    core::batch<backend>(
        [&](auto &&...elems) {
            ufunc::isclose_ufunc(std::forward<decltype(elems)>(elems)...,
                                 equal_nan);
        },
        std::integer_sequence<bool, true, true, false, true, true>{}, in1_mds,
        in2_mds, out_md, rtol_mds, atol_mds);

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isclose.hpp

namespace mdtensor {

template <core::Backend backend = core::Backend::AUTO, typename rtol_t = double,
          typename atol_t = double>
[[nodiscard]] constexpr bool
allclose(auto &&in1, auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
         atol_t &&atol = atol_t{1e-08}, const bool equal_nan = false) {
#if false
    // NOTE: This implementation is not used because it cannot use escape.
    // TODO: use lazy-evaluation
    return all<false, core::Backend::NATIVE>(isclose<backend>(
        std::forward<decltype(in1)>(in1), std::forward<decltype(in2)>(in2),
        std::forward<decltype(rtol)>(rtol),
        std::forward<decltype(atol)>(atol), std::nullopt, equal_nan));

#else
    bool init = false;

    const bool is_allclose = core::batch_while(
        [&](auto &&in1_u, auto &&in2_u, auto &&rtol_u, auto &&atol_u) {
            static_cast<void>(core::initialize_ufunc(init, std::nullopt));

            bool out;
            ufunc::isclose_ufunc(std::forward<decltype(in1_u)>(in1_u),
                                 std::forward<decltype(in2_u)>(in2_u), out,
                                 std::forward<decltype(rtol_u)>(rtol_u),
                                 std::forward<decltype(atol_u)>(atol_u),
                                 equal_nan);
            return out;
        },
        std::integer_sequence<bool, true, true, true, true>{},
        std::forward<decltype(in1)>(in1), std::forward<decltype(in2)>(in2),
        std::forward<decltype(rtol)>(rtol), std::forward<decltype(atol)>(atol));

    if (!init) {
        throw std::runtime_error(
            "mdtensor::allclose: cannot initialize output tensor.");
    }

    return is_allclose;

#endif
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/allclose.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/any.hpp
/**
 * @file
 * @brief Logical any-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_or.hpp
/**
 * @file
 * @brief Element-wise logical OR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void logical_or_ufunc(auto &&in1, auto &&in2, auto &&out,
                                auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (static_cast<bool>(in1) || static_cast<bool>(in2));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_or(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
           where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::logical_or_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_or.hpp

namespace mdtensor {

template <bool keepdims = false, core::Backend backend = core::Backend::AUTO,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto any(auto &&in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    // TODO: move batch outside of reduce, add escape when out is initialized
    // and already false. and specialization

    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    if constexpr (sizeof...(axes) == 0) {
        bool init = false;

        const bool is_all_false = core::batch_while(
            [&](auto &&in_u, auto &&where_u) {
                static_cast<void>(core::initialize_ufunc(init, where_u));

                if constexpr (requires { static_cast<bool>(where_u); }) {
                    if (!static_cast<bool>(where_u)) {
                        return true;
                    }
                }

                return !static_cast<bool>(in_u);
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);

        if (!init) {
            throw std::runtime_error(
                "mdtensor::any: cannot initialize output tensor.");
        }

        return !is_all_false;

    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            std::forward<decltype(out)>(out),
            std::integer_sequence<axes_t, axes...>{},
            core::extents<std::uint8_t>{}, in_mds);

        auto init = full_like<bool>(out_md, false);

        core::reduce<keepdims>(
            [&](auto &&...elems) {
                core::batch<backend>(
                    [](auto &&in_u, auto &&out_u, auto &&init_u,
                       auto &&where_u) {
                        if (core::initialize_ufunc(
                                std::forward<decltype(init_u)>(init_u),
                                std::forward<decltype(where_u)>(where_u))) {
                            ufunc::copy_ufunc<bool>(
                                std::forward<decltype(in_u)>(in_u),
                                std::forward<decltype(out_u)>(out_u));

                        } else {
                            ufunc::logical_or_ufunc(
                                std::forward<decltype(in_u)>(in_u),
                                std::forward<decltype(out_u)>(out_u),
                                std::forward<decltype(out_u)>(out_u),
                                std::forward<decltype(where_u)>(where_u));
                        }
                    },
                    std::integer_sequence<bool, true, false, false, true>{},
                    std::forward<decltype(elems)>(elems)...);
            },
            std::integer_sequence<axes_t, axes...>{},
            std::integer_sequence<bool, true, false, false, true>{}, in_mds,
            out_md, init, where_mds);

        if (!all(init)) {
            throw std::runtime_error(
                "mdtensor::any: cannot initialize output tensor.");
        }

        return out_md;
    }
}

template <core::Backend backend = core::Backend::AUTO,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<where_t>)
[[nodiscard]] constexpr bool any(auto &&in,
                                 where_t &&where = where_t{std::nullopt}) {
    return any<false, backend>(std::forward<decltype(in)>(in),
                               std::index_sequence<>{}, std::nullopt,
                               std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/any.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/array_equal.hpp
/**
 * @file
 * @brief Exact array equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <bool equal_nan>
constexpr bool array_equal_ufunc(auto &&in1, auto &&in2) {
    if constexpr (equal_nan) {
        if (isnan(in1) && isnan(in2)) {
            return true;
        }
    }

    return in1 == in2;
}

} // namespace ufunc

[[nodiscard]] constexpr bool array_equal(auto &&in1, auto &&in2,
                                         const bool equal_nan = false) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    if constexpr (core::is_always_different_extents<
                      decltype(in1_mds.extents()),
                      decltype(in2_mds.extents())>()) {
        return false;

    } else {
        if (!core::is_same_extents(in1_mds.extents(), in2_mds.extents())) {
            return false;
        }

        const auto run_batch = [&]<bool equal_nan_v>() {
            return core::batch_while(
                [](auto &&...elems) {
                    return ufunc::array_equal_ufunc<equal_nan_v>(
                        std::forward<decltype(elems)>(elems)...);
                },
                in1_mds, in2_mds);
        };

        if (equal_nan) {
            return run_batch.template operator()<true>();

        } else {
            return run_batch.template operator()<false>();
        }
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/array_equal.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/array_equiv.hpp
/**
 * @file
 * @brief Array equivalence utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

[[nodiscard]] constexpr bool array_equiv(auto &&in1, auto &&in2) {
    if constexpr (core::always_cannot_broadcast(
                      std::index_sequence<0, 0>{},
                      std::integer_sequence<bool, true, true>{},
                      std::type_identity<decltype(in1)>{},
                      std::type_identity<decltype(in2)>{})) {
        return false;

    } else {
        try {
            const auto [in1_bcast, in2_bcast] = std::get<0>(
                core::broadcast(std::index_sequence<0, 0>{},
                                std::integer_sequence<bool, true, true>{},
                                std::forward<decltype(in1)>(in1),
                                std::forward<decltype(in2)>(in2)));
            return array_equal(in1_bcast, in2_bcast);

        } catch (const std::exception &e) {
            return false;
        }
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/array_equiv.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/equal.hpp
/**
 * @file
 * @brief Element-wise equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void equal_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 == in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(auto &&in1, auto &&in2,
                                   out_t &&out = out_t{std::nullopt},
                                   where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::equal_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/equal.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/greater.hpp
/**
 * @file
 * @brief Element-wise greater-than comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void greater_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 > in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto greater(auto &&in1, auto &&in2,
                                     out_t &&out = out_t{std::nullopt},
                                     where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::greater_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/greater.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/greater_equal.hpp
/**
 * @file
 * @brief Element-wise greater-or-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void greater_equal_ufunc(auto &&in1, auto &&in2, auto &&out,
                                   auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 >= in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
greater_equal(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
              where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<bool, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::greater_equal_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/greater_equal.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isfinite.hpp
/**
 * @file
 * @brief Element-wise isfinite check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void isfinite_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = !(isinf(in) || isnan(in));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isfinite(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isfinite_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/isfinite.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/less.hpp
/**
 * @file
 * @brief Element-wise less-than comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void less_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 < in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto less(auto &&in1, auto &&in2,
                                  out_t &&out = out_t{std::nullopt},
                                  where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::less_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/less.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/less_equal.hpp
/**
 * @file
 * @brief Element-wise less-or-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void less_equal_ufunc(auto &&in1, auto &&in2, auto &&out,
                                auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 <= in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
less_equal(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
           where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::less_equal_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/less_equal.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_not.hpp
/**
 * @file
 * @brief Element-wise logical NOT utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void logical_not_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (!static_cast<bool>(in));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_not(auto &&in, out_t &&out = out_t{std::nullopt},
            where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::logical_not_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_not.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_xor.hpp
/**
 * @file
 * @brief Element-wise logical XOR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void logical_xor_ufunc(auto &&in1, auto &&in2, auto &&out,
                                 auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (static_cast<bool>(in1) != static_cast<bool>(in2));
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_xor(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
            where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::logical_xor_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logical_xor.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/not_equal.hpp
/**
 * @file
 * @brief Element-wise not-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void not_equal_ufunc(auto &&in1, auto &&in2, auto &&out,
                               auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in1 != in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
not_equal(auto &&in1, auto &&in2, out_t &&out = out_t{std::nullopt},
          where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::not_equal_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/not_equal.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/logic/logic.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/manipulation.hpp
/**
 * @file
 * @brief Manipulation utilities header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/broadcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

[[nodiscard]] constexpr auto broadcast(auto &&...ins) {
    return std::get<0>([&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return core::broadcast(
            std::index_sequence<((void)Is, 0)...>{},
            std::integer_sequence<bool, (void(Is), true)...>{},
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{}));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/broadcast.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/broadcast_to.hpp
/**
 * @file
 * @brief Broadcast_to utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

[[nodiscard]] constexpr auto broadcast_to(auto &&in, auto &&shape) {
    return core::broadcast_to(std::forward<decltype(in)>(in),
                              std::forward<decltype(shape)>(shape));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/broadcast_to.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/concatenate.hpp
/**
 * @file
 * @brief Concatenation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace detail {

template <bool concatenate, std::size_t... Extents>
[[nodiscard]] consteval std::size_t concatenate_static_extent() noexcept {
    static_assert(sizeof...(Extents) > 0,
                  "At least one extent must be provided for concatenation.");

    if constexpr (concatenate) {
        if constexpr (((Extents == core::dyn) || ...)) {
            return core::dyn;

        } else {
            return (Extents + ...);
        }

    } else {
        if constexpr (((Extents == core::dyn) && ...)) {
            return core::dyn;

        } else {
            constexpr std::size_t cext =
                std::max({((Extents != core::dyn) ? Extents : 0)...});

            static_assert(((Extents == cext || Extents == core::dyn) && ...),
                          "Incompatible static extents for concatenation.");

            return cext;
        }
    }
}

template <bool concatenate, typename index_t,
          std::convertible_to<index_t>... exts_t>
[[nodiscard]] constexpr index_t concatenate_extent(exts_t &&...exts) {
    static_assert(sizeof...(exts) > 0,
                  "At least one extent must be provided for concatenation.");

    if constexpr (concatenate) {
        return (exts + ...);

    } else {
        const index_t cext = std::get<0>(std::forward_as_tuple(exts...));

        if (((cext != static_cast<index_t>(exts)) && ...)) {
            throw std::invalid_argument(
                "Incompatible extents for concatenation.");
        }

        return cext;
    }
}

template <std::int64_t axis, core::extents_c... ins_t>
[[nodiscard]] constexpr auto concatenate_extents(ins_t &&...ins) {
    static_assert(sizeof...(ins) > 0,
                  "At least one extents must be provided for concatenation.");

    using index_t =
        std::common_type_t<typename std::remove_cvref_t<ins_t>::index_type...>;

    constexpr std::size_t rank = std::remove_cvref_t<
        std::tuple_element_t<0, std::tuple<ins_t...>>>::rank();

    static_assert(((std::remove_cvref_t<ins_t>::rank() == rank) && ...),
                  "All input extents must have the same rank.");

    if constexpr (rank == 0) {
        return core::extents<index_t>{};

    } else {
        constexpr std::size_t baxis =
            static_cast<std::size_t>(core::bounding_index(axis, rank - 1));

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto static_extent_at = [&]<std::size_t I>() {
                return concatenate_static_extent<
                    I == baxis,
                    std::remove_cvref_t<ins_t>::static_extent(I)...>();
            };

            const auto extent_at = [&]<std::size_t I>() {
                return concatenate_extent<I == baxis, index_t>(
                    ins.extent(I)...);
            };

            return core::extents<
                index_t, static_extent_at.template operator()<Is>()...> {
                extent_at.template operator()<Is>()...
            };
        }(std::make_index_sequence<rank>{});
    }
}

} // namespace detail

template <std::int64_t axis = 0, typename dtype = void>
[[nodiscard]] constexpr auto concatenate(auto &&...ins) {
    if constexpr ((!core::mdspan_c<decltype(ins)> || ...)) {
        return concatenate<axis>(
            core::to_const_mdspan(std::forward<decltype(ins)>(ins))...);

    } else {
        constexpr std::size_t rank = std::remove_cvref_t<
            std::tuple_element_t<0, std::tuple<decltype(ins)...>>>::rank();
        constexpr std::size_t baxis =
            static_cast<std::size_t>(core::bounding_index(axis, rank - 1));

        // generate out extents
        const auto out_extents =
            detail::concatenate_extents<axis>(ins.extents()...);

        // generate out
        using value_t = core::calc_type_t<
            dtype, typename std::remove_cvref_t<decltype(ins)>::value_type...>;
        auto out = empty<value_t>(out_extents);

        // concatenate
        using index_t = typename decltype(out_extents)::index_type;
        index_t offset = 0;

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (([&] {
                 const auto in = std::get<Is>(std::forward_as_tuple(
                     std::forward<decltype(ins)>(ins)...));

                 const index_t extent = static_cast<index_t>(in.extent(baxis));

                 copyto(core::submdspan_from_left<baxis>(
                            out, core::stdex::strided_slice{offset, extent, 1}),
                        in);

                 offset += extent;
             })(),
             ...);
        }(std::make_index_sequence<sizeof...(ins)>{});

        return out;
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/concatenate.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/flatten.hpp
/**
 * @file
 * @brief Flatten utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/reshape.hpp
/**
 * @file
 * @brief Reshape utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::CopyMode copy = core::CopyMode::AUTO>
[[nodiscard]] constexpr auto reshape(auto &&in, auto &&shape) {
    return core::reshape<copy>(std::forward<decltype(in)>(in),
                               std::forward<decltype(shape)>(shape));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/reshape.hpp

namespace mdtensor {
namespace detail {

template <std::size_t... Extents>
[[nodiscard]] consteval std::size_t flatten_static_extent() noexcept {
    static_assert(sizeof...(Extents) > 0,
                  "At least one extent must be provided for flattening.");

    if constexpr (((Extents == core::dyn) || ...)) {
        return core::dyn;

    } else {
        return (Extents * ...);
    }
}

template <typename index_t, std::convertible_to<index_t>... exts_t>
[[nodiscard]] constexpr index_t flatten_extent(exts_t &&...exts) noexcept {
    static_assert(sizeof...(exts) > 0,
                  "At least one extent must be provided for flattening.");

    return (exts * ...);
}

template <core::extents_c in_t>
[[nodiscard]] constexpr auto flatten_extents(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;
    using index_t = typename base_t::index_type;

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return core::extents<
            typename base_t::index_type,
            flatten_static_extent<base_t::static_extent(Is)...>()>{
            flatten_extent<index_t>(in.extent(Is)...)};
    }(std::make_index_sequence<base_t::rank()>{});
}

} // namespace detail

[[nodiscard]] constexpr auto flatten(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    return reshape<core::CopyMode::TRUE>(
        in_mds, detail::flatten_extents(in_mds.extents()));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/flatten.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/transpose.hpp
/**
 * @file
 * @brief Transpose utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto transpose(auto &&in,
                                       std::integer_sequence<axes_t, axes...>) {
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = decltype(in_mds);

    constexpr std::size_t rank = in_mds_t::rank();

    if constexpr (rank < 2) {
        return in_mds;

    } else if constexpr (sizeof...(axes) == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return transpose(std::forward<decltype(in)>(in),
                             std::index_sequence<(rank - 1 - Is)...>{});
        }(std::make_index_sequence<rank>{});

    } else {
        static_assert(sizeof...(axes) == rank,
                      "Number of axes must match rank.");

        constexpr auto axes_arr = std::array{static_cast<std::size_t>(
            core::bounding_index<axes_t>(axes, rank - 1))...};

        static_assert(
            [&]() {
                for (std::size_t i = 0; i < axes_arr.size(); i++) {
                    for (std::size_t j = i + 1; j < axes_arr.size(); j++) {
                        if (axes_arr[i] == axes_arr[j]) {
                            return false;
                        }
                    }
                }
                return true;
            }(),
            "Axes must be unique.");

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

        return core::mdspan<typename in_mds_t::element_type,
                            std::remove_cvref_t<decltype(new_extents)>,
                            core::stdex::layout_stride,
                            typename in_mds_t::accessor_type>{
            in_mds.data_handle(),
            core::stdex::layout_stride::mapping{new_extents, new_strides}};
    }
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto transpose(auto &&in) {
    return transpose(std::forward<decltype(in)>(in),
                     std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/transpose.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/manipulation/manipulation.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/math.hpp
/**
 * @file
 * @brief Math utilities header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/atan2.hpp
/**
 * @file
 * @brief Element-wise atan2 utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void atan2_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t = core::floating_calc_type_t<dtype, decltype(in1),
                                              decltype(in2), decltype(out)>;

    out = std::atan2(static_cast<calc_t>(in1), static_cast<calc_t>(in2));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(auto &&in1, auto &&in2,
                                   out_t &&out = out_t{std::nullopt},
                                   where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::atan2_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/atan2.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/clip.hpp
/**
 * @file
 * @brief Element-wise clipping utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void clip_ufunc(auto &&in, auto &&min, auto &&max, auto &&out) {
    // NOTE: std::clamp is not used to match the behavior with original np.clip
    // when min > max, np.clip returns max, and std::clamp returns min.
    // mdtensor.clip is designed to match the behavior of np.clip.

    out = in;

    if constexpr (!core::nullopt_t_c<decltype(min)>) {
        using common_t = core::promote_type_t<decltype(out), decltype(min)>;

        out = std::max(static_cast<common_t>(out), static_cast<common_t>(min));
    }

    if constexpr (!core::nullopt_t_c<decltype(max)>) {
        using common_t = core::promote_type_t<decltype(out), decltype(max)>;

        out = std::min(static_cast<common_t>(out), static_cast<common_t>(max));
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename min_t = std::nullopt_t, typename max_t = std::nullopt_t,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto clip(auto &&in, min_t &&min = min_t{std::nullopt},
                                  max_t &&max = max_t{std::nullopt},
                                  out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto min_mds =
        core::to_const_mdspan(std::forward<decltype(min)>(min));
    const auto max_mds =
        core::to_const_mdspan(std::forward<decltype(max)>(max));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds), decltype(min_mds),
                                     decltype(max_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{}, in_mds,
        min_mds, max_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::clip_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, true, false>{}, in_mds,
        std::forward<decltype(min)>(min), std::forward<decltype(max)>(max),
        out_md);

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/clip.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/cos.hpp
/**
 * @file
 * @brief Element-wise cosine utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void cos_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in), decltype(out)>;

    out = std::cos(static_cast<calc_t>(in));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto cos(auto &&in, out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::cos_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/cos.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/deg2rad.hpp
/**
 * @file
 * @brief Degree-to-radian conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto deg2rad(auto &&in,
                                     out_t &&out = out_t{std::nullopt},
                                     where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    constexpr calc_t D2R = std::numbers::pi_v<calc_t> / calc_t{180};

    static_cast<void>(multiply<void, backend>(
        in_mds, D2R, out_md, std::forward<decltype(where)>(where)));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/deg2rad.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/divide.hpp
/**
 * @file
 * @brief Element-wise division utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void divide_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = in1 / in2;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto divide(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt},
                                    where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::divide_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/divide.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/log.hpp
/**
 * @file
 * @brief Element-wise logarithm utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {
namespace detail {

template <std::floating_point calc_t>
using log_work_type_t = std::conditional_t<
    (std::numeric_limits<calc_t>::digits < std::numeric_limits<double>::digits),
    double,
    std::conditional_t<(std::numeric_limits<calc_t>::digits <
                        std::numeric_limits<long double>::digits),
                       long double, calc_t>>;

template <std::floating_point calc_t>
[[nodiscard]]
constexpr calc_t log_constexpr_impl(calc_t x) noexcept {
    using limits = std::numeric_limits<calc_t>;

    static_assert(limits::radix == 2);
    static_assert(limits::has_infinity && limits::has_quiet_NaN);

    if (x != x) {
        return x;
    }

    if (x == calc_t{0}) {
        return -limits::infinity();
    }

    if (x < calc_t{0}) {
        return limits::quiet_NaN();
    }

    if (x == limits::infinity()) {
        return x;
    }

    int exponent = 0;

    while (x >= calc_t{0x1p32}) {
        x *= calc_t{0x1p-32};
        exponent += 32;
    }

    while (x < calc_t{0x1p-32}) {
        x *= calc_t{0x1p32};
        exponent -= 32;
    }

    constexpr calc_t sqrt2 = std::numbers::sqrt2_v<calc_t>;

    while (x >= sqrt2) {
        x *= calc_t{0.5};
        ++exponent;
    }

    while (x < sqrt2 / calc_t{2}) {
        x *= calc_t{2};
        --exponent;
    }

    const calc_t z = (x - calc_t{1}) / (x + calc_t{1});
    const calc_t z2 = z * z;

    calc_t power = z;
    calc_t sum = z;

    for (std::size_t n = 1; n < limits::digits; n++) {
        power *= z2;

        const calc_t next = sum + power / static_cast<calc_t>(2 * n + 1);

        if (next == sum) {
            break;
        }

        sum = next;
    }

    return static_cast<calc_t>(exponent) * std::numbers::ln2_v<calc_t> +
           calc_t{2} * sum;
}

template <std::floating_point T>
[[nodiscard]]
constexpr T log_constexpr(T x) noexcept {
    using work_t = log_work_type_t<T>;

    return static_cast<T>(log_constexpr_impl(static_cast<work_t>(x)));
}

} // namespace detail

template <typename dtype = void>
constexpr void log_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;

    const calc_t x = static_cast<calc_t>(in);

    if (std::is_constant_evaluated()) {
        // NOTE: std::log is not required to be constexpr in C++20.
        out = detail::log_constexpr(x);

    } else {
        out = std::log(x);
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto log(auto &&in, out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::log_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/log.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/max.hpp
/**
 * @file
 * @brief Maximum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/maximum.hpp
/**
 * @file
 * @brief Element-wise maximum utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void maximum_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    // if one of the inputs is NaN, return NaN (numpy-like)
    if (isnan(in1)) {
        out = in1;
        return;

    } else if (isnan(in2)) {
        out = in2;
        return;
    }

    using common_t = core::promote_type_t<decltype(in1), decltype(in2)>;

    out = std::max(static_cast<common_t>(in1), static_cast<common_t>(in2));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto maximum(auto &&in1, auto &&in2,
                                     out_t &&out = out_t{std::nullopt},
                                     where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<dtype>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::maximum_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/maximum.hpp

namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto max(auto &&in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_reduced_output<calc_t, keepdims>(
        std::forward<decltype(out)>(out),
        std::integer_sequence<axes_t, axes...>{}, core::extents<std::uint8_t>{},
        in_mds);

    auto init = full_like<bool, backend>(out_md, false);

    if constexpr (!core::nullopt_t_c<decltype(initial)>) {
        static_cast<void>(full_like<void>(
            out_md, std::forward<decltype(initial)>(initial), out_md));
        fill(init, true);
    }

    core::reduce<keepdims>(
        [&](auto &&...elems) {
            core::batch<backend>(
                [](auto &&in_u, auto &&out_u, auto &&init_u, auto &&where_u) {
                    if (core::initialize_ufunc(
                            std::forward<decltype(init_u)>(init_u),
                            std::forward<decltype(where_u)>(where_u))) {
                        ufunc::copy_ufunc(std::forward<decltype(in_u)>(in_u),
                                          std::forward<decltype(out_u)>(out_u));

                    } else {
                        ufunc::maximum_ufunc(
                            std::forward<decltype(in_u)>(in_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(where_u)>(where_u));
                    }
                },
                std::integer_sequence<bool, true, false, false, true>{},
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<axes_t, axes...>{},
        std::integer_sequence<bool, true, false, false, true>{}, in_mds, out_md,
        init, std::forward<decltype(where)>(where));

    if (!all(init)) {
        throw std::runtime_error(
            "mdtensor::max: cannot initialize output tensor.");
    }

    return out_md;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto max(auto &&in,
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    return max<dtype, false, backend>(std::forward<decltype(in)>(in),
                                      std::index_sequence<>{}, std::nullopt,
                                      std::forward<decltype(initial)>(initial),
                                      std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/max.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/min.hpp
/**
 * @file
 * @brief Minimum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/minimum.hpp
/**
 * @file
 * @brief Element-wise minimum utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void minimum_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    // if one of the inputs is NaN, return NaN (numpy-like)
    if (isnan(in1)) {
        out = in1;
        return;

    } else if (isnan(in2)) {
        out = in2;
        return;
    }

    using common_t = core::promote_type_t<decltype(in1), decltype(in2)>;

    out = std::min(static_cast<common_t>(in1), static_cast<common_t>(in2));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto minimum(auto &&in1, auto &&in2,
                                     out_t &&out = out_t{std::nullopt},
                                     where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<dtype>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::minimum_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/minimum.hpp

namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto min(auto &&in,
                                 std::integer_sequence<axes_t, axes...>,
                                 out_t &&out = out_t{std::nullopt},
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_reduced_output<calc_t, keepdims>(
        std::forward<decltype(out)>(out),
        std::integer_sequence<axes_t, axes...>{}, core::extents<std::uint8_t>{},
        in_mds);

    auto init = full_like<bool, backend>(out_md, false);

    if constexpr (!core::nullopt_t_c<decltype(initial)>) {
        static_cast<void>(full_like<void>(
            out_md, std::forward<decltype(initial)>(initial), out_md));
        fill(init, true);
    }

    core::reduce<keepdims>(
        [&](auto &&...elems) {
            core::batch<backend>(
                [](auto &&in_u, auto &&out_u, auto &&init_u, auto &&where_u) {
                    if (core::initialize_ufunc(
                            std::forward<decltype(init_u)>(init_u),
                            std::forward<decltype(where_u)>(where_u))) {
                        ufunc::copy_ufunc(std::forward<decltype(in_u)>(in_u),
                                          std::forward<decltype(out_u)>(out_u));

                    } else {
                        ufunc::minimum_ufunc(
                            std::forward<decltype(in_u)>(in_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(out_u)>(out_u),
                            std::forward<decltype(where_u)>(where_u));
                    }
                },
                std::integer_sequence<bool, true, false, false, true>{},
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<axes_t, axes...>{},
        std::integer_sequence<bool, true, false, false, true>{}, in_mds, out_md,
        init, std::forward<decltype(where)>(where));

    if (!all(init)) {
        throw std::runtime_error(
            "mdtensor::min: cannot initialize output tensor.");
    }

    return out_md;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto min(auto &&in,
                                 initial_t &&initial = initial_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    return min<dtype, false, backend>(std::forward<decltype(in)>(in),
                                      std::index_sequence<>{}, std::nullopt,
                                      std::forward<decltype(initial)>(initial),
                                      std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/min.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/nanmax.hpp
/**
 * @file
 * @brief Maximum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
nanmax(auto &&in, std::integer_sequence<axes_t, axes...>,
       out_t &&out = out_t{std::nullopt},
       initial_t &&initial = initial_t{std::nullopt},
       where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    const auto is_not_nan = logical_not(isnan(in_mds, std::nullopt, where_mds));

    const auto mask = [&]() {
        if constexpr (core::nullopt_t_c<decltype(where)>) {
            return is_not_nan;

        } else {
            return logical_and(is_not_nan, where_mds);
        }
    }();

    return max<dtype, keepdims, backend>(
        in_mds, std::integer_sequence<axes_t, axes...>{},
        std::forward<decltype(out)>(out),
        std::forward<decltype(initial)>(initial), mask);
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t>)
[[nodiscard]] constexpr auto
nanmax(auto &&in, initial_t &&initial = initial_t{std::nullopt},
       where_t &&where = where_t{std::nullopt}) {
    return nanmax<dtype, false, backend>(
        std::forward<decltype(in)>(in), std::index_sequence<>{}, std::nullopt,
        std::forward<decltype(initial)>(initial),
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/nanmax.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/nanmin.hpp
/**
 * @file
 * @brief Minimum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
nanmin(auto &&in, std::integer_sequence<axes_t, axes...>,
       out_t &&out = out_t{std::nullopt},
       initial_t &&initial = initial_t{std::nullopt},
       where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    const auto is_not_nan = logical_not(isnan(in_mds, std::nullopt, where_mds));

    const auto mask = [&]() {
        if constexpr (core::nullopt_t_c<decltype(where)>) {
            return is_not_nan;

        } else {
            return logical_and(is_not_nan, where_mds);
        }
    }();

    return min<dtype, keepdims, backend>(
        in_mds, std::integer_sequence<axes_t, axes...>{},
        std::forward<decltype(out)>(out),
        std::forward<decltype(initial)>(initial), mask);
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
nanmin(auto &&in, initial_t &&initial = initial_t{std::nullopt},
       where_t &&where = where_t{std::nullopt}) {
    return nanmin<dtype, false, backend>(
        std::forward<decltype(in)>(in), std::index_sequence<>{}, std::nullopt,
        std::forward<decltype(initial)>(initial),
        std::forward<decltype(where)>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/nanmin.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/negative.hpp
/**
 * @file
 * @brief Element-wise negation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void negative_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = -in;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto negative(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::negative_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/negative.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/rad2deg.hpp
/**
 * @file
 * @brief Radian-to-degree conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto rad2deg(auto &&in,
                                     out_t &&out = out_t{std::nullopt},
                                     where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    constexpr calc_t R2D = std::numbers::inv_pi_v<calc_t> * calc_t{180};

    static_cast<void>(multiply<void, backend>(
        in_mds, R2D, out_md, std::forward<decltype(where)>(where)));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/rad2deg.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sign.hpp
/**
 * @file
 * @brief Element-wise sign utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void sign_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = (in > 0) - (in < 0);
}

} // namespace ufunc

template <typename dtype = std::int8_t,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sign(auto &&in, out_t &&out = out_t{std::nullopt},
                                  where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::signed_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::sign_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sign.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sin.hpp
/**
 * @file
 * @brief Element-wise sine utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void sin_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in), decltype(out)>;

    out = std::sin(static_cast<calc_t>(in));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sin(auto &&in, out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::sin_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/sin.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/tan.hpp
/**
 * @file
 * @brief Element-wise tangent utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void tan_ufunc(auto &&in, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in), decltype(out)>;

    out = std::tan(static_cast<calc_t>(in));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto tan(auto &&in, out_t &&out = out_t{std::nullopt},
                                 where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::tan_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/tan.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/math/math.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/random.hpp
/**
 * @file
 * @brief Random distribution header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/generator.hpp
/**
 * @file
 * @brief Random generator header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/splitmix64.hpp
/**
 * @file
 * @brief SplitMix64 random number generator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>

namespace mdtensor::random::generator {

class SplitMix64 {
  public:
    using result_type = std::uint64_t;

  public:
    constexpr explicit SplitMix64(result_type seed) noexcept : state_(seed) {}

  public:
    [[nodiscard]] constexpr result_type operator()() noexcept {
        // https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64

        result_type z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;

        return z ^ (z >> 31);
    }

  private:
    result_type state_;
};

} // namespace mdtensor::random::generator
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/splitmix64.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/wrapper.hpp
/**
 * @file
 * @brief Random number generator engine wrapper for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <random>

namespace mdtensor::random::generator {

template <typename EngineType = std::mt19937_64> class EngineWrapper {
  public:
    using engine_t = std::remove_cvref_t<EngineType>;
    using base_t = typename engine_t::result_type;

  public:
    constexpr explicit EngineWrapper() : engine_(engine_t{}) {}
    constexpr explicit EngineWrapper(const base_t seed)
        : engine_(engine_t{seed}) {}

  public:
    [[nodiscard]] constexpr auto operator()() { return engine_(); }

    template <std::integral value_t> [[nodiscard]] constexpr value_t get() {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::same_as<int_t, bool>) {
            return ((*this)() >> (std::numeric_limits<base_t>::digits - 1)) !=
                   0;

        } else {
            using uint_t = std::make_unsigned_t<int_t>;

            constexpr std::size_t base_bits =
                std::numeric_limits<base_t>::digits;
            constexpr std::size_t uint_bits =
                std::numeric_limits<uint_t>::digits;

            if constexpr (base_bits >= uint_bits) {
                const base_t raw = (*this)();
                const uint_t bits =
                    static_cast<uint_t>(raw >> (base_bits - uint_bits));

                return from_ordered_unsigned<int_t>(bits);

            } else {
                uint_t bits = 0;
                std::size_t shift = 0;

                while (shift < uint_bits) {
                    bits |= static_cast<uint_t>((*this)()) << shift;
                    shift += base_bits;
                }

                return from_ordered_unsigned<int_t>(bits);
            }
        }
    }

    template <std::unsigned_integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t bound) {
        using uint_t = std::remove_cvref_t<value_t>;

        if (bound == 0) {
            assert(false && "get_bounded: bound must be greater than 0");
            return 0;

        } else if (std::same_as<uint_t, bool>) {
            return get<bool>();

        } else {
            const uint_t thold = static_cast<uint_t>(uint_t{0} - bound) % bound;

            while (true) {
                const uint_t value = get<uint_t>();

                if (value >= thold) {
                    return value % bound;
                }
            }
        }
    }

    template <std::integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t low,
                                                const value_t high) {
        using int_t = std::remove_cvref_t<value_t>;

        if (low >= high) {
            assert(false && "get_bounded: low must be less than high");

            // NOTE: select mdtensor::clip like behavior
            return high;

        } else if (std::same_as<int_t, bool>) {
            return get<bool>() ? high : low;

        } else {
            using uint_t = std::make_unsigned_t<int_t>;

            const uint_t u_low = to_ordered_unsigned<int_t>(low);
            const uint_t u_high = to_ordered_unsigned<int_t>(high);

            const uint_t bound = u_high - u_low;

            return from_ordered_unsigned<int_t>(u_low +
                                                get_bounded<uint_t>(bound));
        }
    }

  private:
    template <std::integral value_t>
    [[nodiscard]] static constexpr std::make_unsigned_t<value_t>
    to_ordered_unsigned(const value_t value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < sint_t{0}) {
                return static_cast<uint_t>(
                    value - std::numeric_limits<sint_t>::lowest());
            }

            return static_cast<uint_t>(begin + static_cast<uint_t>(value));
        }
    }

    template <std::integral value_t>
    [[nodiscard]] static constexpr auto
    from_ordered_unsigned(const std::make_unsigned_t<value_t> value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < begin) {
                return static_cast<sint_t>(
                    std::numeric_limits<sint_t>::lowest() +
                    static_cast<sint_t>(value));

            } else {
                return static_cast<sint_t>(value - begin);
            }
        }
    }

  private:
    engine_t engine_;
};

} // namespace mdtensor::random::generator
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/wrapper.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/generator/generator.hpp

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/rand.hpp
/**
 * @file
 * @brief Random number generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/randint.hpp
/**
 * @file
 * @brief Random integer generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <random>

//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/seed.hpp
/**
 * @file
 * @brief Random seed utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <random>


namespace mdtensor::random {

struct seed_t {
  public:
    using value_t = std::uint64_t;

  public:
    value_t value;
};

[[nodiscard]] inline seed_t make_random_seed() {
    auto engine = generator::EngineWrapper<std::random_device>{};

    return seed_t{engine.template get<typename seed_t::value_t>()};
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/seed.hpp

namespace mdtensor::random {

using default_random_engine_t = std::mt19937_64;

namespace ufunc {

template <typename dtype = void>
constexpr void randint_ufunc(auto &&out, auto &&low, auto &&high,
                             auto &&engine) {
    using calc_t =
        core::calc_type_t<dtype, decltype(out), decltype(low), decltype(high)>;

    static_assert(std::is_integral_v<calc_t>,
                  "randint_ufunc requires integral calculation type.");

    constexpr bool has_low =
        !core::nullopt_t_c<std::remove_cvref_t<decltype(low)>>;
    constexpr bool has_high =
        !core::nullopt_t_c<std::remove_cvref_t<decltype(high)>>;

    if constexpr (has_low && has_high) {
        // NOTE: This implementation matches the behavior of
        // numpy.random.randint(low, high)

        out = engine.template get_bounded<calc_t>(static_cast<calc_t>(low),
                                                  static_cast<calc_t>(high));

    } else if constexpr (has_low && !has_high) {
        // NOTE: This implementation matches the behavior of
        // numpy.random.randint(low, high=None)

        out = engine.template get_bounded<calc_t>(calc_t{0},
                                                  static_cast<calc_t>(low));

    } else if constexpr (!has_low && has_high) {
        // NOTE: This implementation is not exist in numpy.random.randint,
        // but maybe useful for some use cases.

        out = engine.template get_bounded<calc_t>(
            std::numeric_limits<calc_t>::lowest(), static_cast<calc_t>(high));

    } else {
        // NOTE: This implementation is not exist in numpy.random.randint,
        // but maybe useful for some use cases.

        out = engine.template get<calc_t>();
    }
}

} // namespace ufunc

template <std::integral value_t = int,
          typename EngineType = default_random_engine_t,
          typename shape_t = core::extents<std::uint8_t>,
          typename low_t = std::nullopt_t, typename high_t = std::nullopt_t,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
randint(shape_t &&shape = shape_t{}, low_t &&low = low_t{std::nullopt},
        high_t &&high = high_t{std::nullopt}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds =
        core::to_const_mdspan(std::forward<decltype(low)>(low));
    const auto high_mds =
        core::to_const_mdspan(std::forward<decltype(high)>(high));

    auto out_md = core::resolve_output<value_t>(
        std::forward<decltype(out)>(out),
        core::get_broadcast_extents(
            std::index_sequence<0, 0, 0>{},
            core::to_extents(std::forward<decltype(shape)>(shape)),
            low_mds.extents(), high_mds.extents()));

    auto engine = generator::EngineWrapper<EngineType>{seed.value};

    core::batch<core::Backend::NATIVE>(
        [&](auto &&...elems) {
            ufunc::randint_ufunc<value_t>(
                std::forward<decltype(elems)>(elems)..., engine);
        },
        std::integer_sequence<bool, false, true, true>{}, out_md, low_mds,
        high_mds);

    return out_md;
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/randint.hpp

namespace mdtensor::random {
namespace ufunc {
namespace detail {

template <std::floating_point calc_t>
[[nodiscard]] constexpr calc_t pow2_neg(std::size_t bits) noexcept {
    calc_t result = calc_t{1};

    for (std::size_t i = 0; i < bits; i++) {
        result *= calc_t{0.5};
    }

    return result;
}

} // namespace detail

template <typename dtype = void>
constexpr void rand_ufunc(auto &&out, auto &&engine) {
    using base_t = typename std::remove_cvref_t<decltype(engine)>::base_t;

    static_assert(std::unsigned_integral<base_t>,
                  "rand_ufunc requires an unsigned integral engine result.");

    using calc_t = core::floating_calc_type_t<dtype, decltype(out)>;

    constexpr std::size_t base_bits = std::numeric_limits<base_t>::digits;
    constexpr std::size_t value_bits = std::numeric_limits<calc_t>::digits;

    if constexpr (value_bits <= base_bits) {
        const base_t bits = engine() >> (base_bits - value_bits);
        out = static_cast<calc_t>(bits) * detail::pow2_neg<calc_t>(value_bits);

    } else {
        calc_t result = 0;
        calc_t scale = 1;

        std::size_t remaining = value_bits;

        while (remaining > 0) {
            const std::size_t take =
                remaining < base_bits ? remaining : base_bits;

            const base_t base = engine() >> (base_bits - take);

            scale *= detail::pow2_neg<calc_t>(static_cast<calc_t>(take));
            result += static_cast<calc_t>(base) * scale;

            remaining -= take;
        }

        out = result;
    }
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          typename shape_t = core::extents<std::uint8_t>,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto rand(shape_t &&shape = shape_t{},
                                  out_t &&out = out_t{std::nullopt},
                                  const seed_t seed = make_random_seed()) {
    auto out_md = core::resolve_output<value_t>(
        std::forward<decltype(out)>(out),
        core::to_extents(std::forward<decltype(shape)>(shape)));

    auto engine = generator::EngineWrapper<EngineType>{seed.value};

    core::batch<core::Backend::NATIVE>(
        [&](auto &&...elems) {
            ufunc::rand_ufunc<value_t>(std::forward<decltype(elems)>(elems)...,
                                       engine);
        },
        out_md);

    return out_md;
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/rand.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/uniform.hpp
/**
 * @file
 * @brief Uniform random distribution utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::random {
namespace ufunc {

template <typename dtype = void>
constexpr void uniform_ufunc(auto &&out, auto &&low, auto &&high,
                             auto &&engine) {
    using calc_t = core::floating_calc_type_t<dtype, decltype(out),
                                              decltype(low), decltype(high)>;

    rand_ufunc<calc_t>(std::forward<decltype(out)>(out),
                       std::forward<decltype(engine)>(engine));

    out = static_cast<calc_t>(low) +
          (static_cast<calc_t>(high) - static_cast<calc_t>(low)) *
              static_cast<calc_t>(out);
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          typename shape_t = core::extents<std::uint8_t>,
          typename low_t = value_t, typename high_t = value_t,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
uniform(shape_t &&shape = shape_t{}, low_t &&low = low_t{0},
        high_t &&high = high_t{1}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds =
        core::to_const_mdspan(std::forward<decltype(low)>(low));
    const auto high_mds =
        core::to_const_mdspan(std::forward<decltype(high)>(high));

    auto out_md = core::resolve_output<value_t>(
        std::forward<decltype(out)>(out),
        core::get_broadcast_extents(
            std::index_sequence<0, 0, 0>{},
            core::to_extents(std::forward<decltype(shape)>(shape)),
            low_mds.extents(), high_mds.extents()));

    auto engine = generator::EngineWrapper<EngineType>{seed.value};

    core::batch<core::Backend::NATIVE>(
        [&](auto &&...elems) {
            ufunc::uniform_ufunc<value_t>(
                std::forward<decltype(elems)>(elems)..., engine);
        },
        std::integer_sequence<bool, false, true, true>{}, out_md, low_mds,
        high_mds);

    return out_md;
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/uniform.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/random/random.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/util.hpp
/**
 * @file
 * @brief Miscellaneous utility functions for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/broadcast_extents.hpp
/**
 * @file
 * @brief Broadcast extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::extents_c... ins_t>
[[nodiscard]] constexpr auto broadcast_extents(ins_t &&...ins) {
    return core::broadcast_extents(std::forward<ins_t>(ins)...);
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/broadcast_extents.hpp
//BEGIN_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/to_string.hpp
/**
 * @file
 * @brief To-string conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <type_traits>


namespace mdtensor {
namespace detail {

inline constexpr int numpy_default_precision = 8;

template <std::floating_point value_t>
[[nodiscard]] inline std::string floating_value_to_string(const value_t value) {
    if (isnan(value)) {
        return "nan";

    } else if (isinf(value)) {
        return std::signbit(value) ? "-inf" : "inf";
    }

    const value_t magnitude = std::abs(value);

    /*
     * NumPy-like scalar approximation:
     *
     * - fixed-point:      1e-4 <= |x| < 1e8, including zero
     * - scientific:       0 < |x| < 1e-4 or |x| >= 1e8
     *
     * NumPy's exact choice is array-wide, so mixed arrays may use
     * scientific notation even when an individual value would not.
     */
    const bool use_scientific =
        magnitude != value_t{0} &&
        (magnitude < value_t{1e-4} || magnitude >= value_t{1e8});

    const std::chars_format format = use_scientific
                                         ? std::chars_format::scientific
                                         : std::chars_format::fixed;

    std::array<char, 128> buffer{};

    // First obtain the shortest round-trippable representation.
    auto [ptr, ec] = std::to_chars(buffer.data(), buffer.data() + buffer.size(),
                                   value, format);

    if (ec != std::errc{}) {
        throw std::runtime_error(
            "Failed to convert floating-point value to string.");
    }

    std::string text(buffer.data(), ptr);

    const auto fractional_digits = [](const std::string &str) -> std::size_t {
        const std::size_t exponent_pos = str.find_first_of("eE");

        const std::size_t mantissa_end =
            exponent_pos == std::string::npos ? str.size() : exponent_pos;

        const std::size_t decimal_pos = str.find('.');

        if (decimal_pos == std::string::npos || decimal_pos >= mantissa_end) {
            return 0;
        }

        return mantissa_end - decimal_pos - 1;
    };

    // NumPy default: at most 8 fractional digits.
    if (fractional_digits(text) >
        static_cast<std::size_t>(numpy_default_precision)) {
        auto [rounded_ptr, rounded_ec] =
            std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                          format, numpy_default_precision);

        if (rounded_ec != std::errc{}) {
            throw std::runtime_error(
                "Failed to convert floating-point value to string.");
        }

        text.assign(buffer.data(), rounded_ptr);
    }

    // Remove unnecessary trailing zeros, but preserve the decimal point.
    const std::size_t exponent_pos = text.find_first_of("eE");

    const std::size_t mantissa_end =
        exponent_pos == std::string::npos ? text.size() : exponent_pos;

    const std::size_t decimal_pos = text.find('.');

    if (decimal_pos == std::string::npos || decimal_pos >= mantissa_end) {
        // "21"     -> "21."
        // "1e+08"  -> "1.e+08"
        text.insert(mantissa_end, 1, '.');

    } else {
        std::size_t trim_end = mantissa_end;

        while (trim_end > decimal_pos + 1 && text[trim_end - 1] == '0') {
            --trim_end;
        }

        // Decimal point itself is intentionally retained.
        text.erase(trim_end, mantissa_end - trim_end);
    }

    return text;
}

template <core::arithmetic_c value_t>
[[nodiscard]] inline std::string value_to_string(const value_t &value) {
    using base_t = std::remove_cvref_t<value_t>;

    if constexpr (std::same_as<base_t, bool>) {
        return value ? "true" : "false";

    } else if constexpr (std::is_integral_v<base_t>) {
        if constexpr (std::is_signed_v<base_t>) {
            return std::to_string(static_cast<long long>(value));

        } else {
            return std::to_string(static_cast<unsigned long long>(value));
        }

    } else if constexpr (std::is_floating_point_v<base_t>) {
        return floating_value_to_string(value);
    }
}

template <typename value_t>
[[nodiscard]] inline std::string
value_to_string(const std::optional<value_t> &value) {
    if (!value.has_value()) {
        return "nullopt";
    }

    return value_to_string(*value);
}

} // namespace detail

template <core::extents_c exts_t>
[[nodiscard]] inline std::string to_string(exts_t &&exts) {
    using base_t = std::remove_cvref_t<exts_t>;

    std::string str = "(";

    for (std::size_t i = 0; i < base_t::rank(); i++) {
        if (i != 0) {
            str += ", ";
        }

        str += std::to_string(exts.extent(i));
    }

    if constexpr (base_t::rank() == 1) {
        str += ",";
    }

    return str + ")";
}

template <typename in_t>
    requires(!core::extents_c<in_t>)
[[nodiscard]] inline std::string to_string(in_t &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<in_t>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    std::string str = "[";

    if constexpr (in_mds_t::rank() == 0) {
        if constexpr (requires { detail::value_to_string(in_mds()); }) {
            return detail::value_to_string(in_mds());

        } else {
            return "NOT_STRING_CONVERTIBLE";
        }

    } else {
        using index_t = typename in_mds_t::index_type;

        for (index_t i = 0; i < in_mds.extent(0); i++) {
            if (i != 0) {
                str += ", ";
            }

            str += to_string(core::submdspan_from_left(in_mds, i));
        }
    }

    return str + "]";
}

} // namespace mdtensor
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/to_string.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/util/util.hpp
//END_FILE_INCLUDE: /home/runner/work/mdtensor/mdtensor/mdtensor/mdtensor.hpp
#endif // MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_

