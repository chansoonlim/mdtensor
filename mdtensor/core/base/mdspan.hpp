/**
 * @file
 * @brief Mdspan utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "checked_cast.hpp"
#include "extents.hpp"
#include "floating.hpp"
#include "type/type.hpp"

namespace mdtensor::core {

namespace detail {

// A view can outlive a temporary wrapper only if its elements have an
// independent lifetime. Match the storage rule of mdarray::to_mdspan() &&.
template <typename T> inline constexpr bool borrowed_wrapper = false;

template <typename T, typename E, typename L, typename C>
inline constexpr bool borrowed_wrapper<mdarray<T, E, L, C>> =
    std::ranges::enable_borrowed_range<C>;

// A selector is never a scalar. An adapter returning an owner instead of
// a view can leave a dangling input or redirect writes to a temporary.
template <class T>
concept view_source =
    !policy_c<T> && (!requires(T &x) { x.to_mdspan(); } ||
                     requires(T &x) { { x.to_mdspan() } -> mdspan_c; });

template <typename T>
concept borrowed_source =
    view_source<T> && (std::is_lvalue_reference_v<T> || mdspan_c<T> ||
                       borrowed_wrapper<std::remove_cvref_t<T>>);

// Eager operations may use views of temporaries until the call returns.
// Function objects keep these helpers out of argument-dependent lookup,
// so unqualified calls cannot bypass the public lifetime constraints.
struct to_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&io) const;
};
struct to_const_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&in) const;
};
struct to_output_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&out) const;
};

} // namespace detail

// Keep eager callables separate from the hidden friends of mdarray.
// Qualified core calls still see these objects, while ADL ignores them.
inline namespace eager {
inline constexpr detail::to_mdspan_fn to_mdspan{};
inline constexpr detail::to_const_mdspan_fn to_const_mdspan{};
inline constexpr detail::to_output_mdspan_fn to_output_mdspan{};
} // namespace eager

constexpr auto detail::to_mdspan_fn::operator()(auto &&io) const {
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

namespace detail {

// Identify a proxy's implicit arithmetic conversion without evaluating it,
// invoking an overloaded unary + or rounding integral proxies through double.
// Narrow integral types take the usual integral promotions.
struct proxy_result {
    static int type(int);
    static unsigned type(unsigned);
    static long type(long);
    static unsigned long type(unsigned long);
    static long long type(long long);
    static unsigned long long type(unsigned long long);
    static float type(float);
    static double type(double);
    static long double type(long double);
};

// A declared integer element must already be representable. Explicit copy
// conversions to a different destination dtype have a separate modulo policy.
template <typename T, typename Ref>
[[nodiscard]] constexpr T declared_value(Ref &&x) {
    if constexpr (!arithmetic_c<Ref> && arithmetic_c<T> &&
                  requires { proxy_result::type(std::forward<Ref>(x)); }) {
        using source = decltype(proxy_result::type(std::forward<Ref>(x)));
        const source value = std::forward<Ref>(x);
        return declared_value<T>(value);
    } else if constexpr (floating_c<Ref> && arithmetic_c<T>) {
        if constexpr (bool_c<T>)
            return truth(x);
        else if constexpr (integral_c<T>)
            return checked_integer_cast<T>(x);
        else
            return fp_cast<T>(x);
    } else {
        return std::forward<Ref>(x);
    }
}

template <class A>
inline constexpr bool stable_offset =
    std::same_as<typename A::offset_policy, A> ||
    std::same_as<typename A::offset_policy,
                 stdex::default_accessor<typename A::element_type>>;

// Accessors need not provide a const rebind. Delegate indexing and handle
// offsets to the original policy, including its state on sliced views.
template <typename Accessor> struct read_only_accessor {
    using element_type = const typename Accessor::element_type;
    using data_handle_type = typename Accessor::data_handle_type;
    using offset_policy = read_only_accessor<typename Accessor::offset_policy>;
    // Materialize proxy results instead of returning a dangling reference.
    using reference =
        std::conditional_t<std::same_as<typename Accessor::reference,
                                        typename Accessor::element_type &>,
                           element_type &, std::remove_cv_t<element_type>>;

    // A slice can introduce a floating proxy even if the original accessor
    // returns an integer. An unknown chain of offset policies needs the same
    // preflight as a checked read on the original view.
    static constexpr bool checks_integer =
        integral_c<element_type> && !bool_c<element_type> &&
        (!stable_offset<Accessor> || requires {
            {
                proxy_result::type(std::declval<typename Accessor::reference>())
            } -> std::floating_point;
        });

    [[no_unique_address]] Accessor base;

    constexpr explicit read_only_accessor(const Accessor &a) : base(a) {}

    template <typename Other>
        requires std::constructible_from<Accessor, const Other &>
    constexpr read_only_accessor(const read_only_accessor<Other> &a)
        : base(a.base) {}

    constexpr reference access(data_handle_type p, std::size_t i) const {
        if constexpr (std::is_reference_v<reference>)
            return base.access(p, i);
        else
            return declared_value<reference>(base.access(p, i));
    }

    constexpr auto offset(data_handle_type p, std::size_t i) const {
        return base.offset(p, i);
    }
};

template <class A> inline constexpr bool is_read_only_accessor = false;
template <class A>
inline constexpr bool is_read_only_accessor<read_only_accessor<A>> = true;

template <class V>
concept checked_integer_input =
    requires { requires V::accessor_type::checks_integer; };

// Public borrowed views and arbitrary batch callbacks retain the reference
// type of an already const view. Built-ins normalize proxies and wider reads
// before promotion or overlap staging, but only on a selected access.
template <bool Kernel = false>
[[nodiscard]] constexpr auto const_view(auto &&in) {
    const auto view = to_mdspan(std::forward<decltype(in)>(in));
    using view_t = std::remove_cvref_t<decltype(view)>;
    using element_t = typename view_t::element_type;
    using accessor_t = typename view_t::accessor_type;

    using source_t = std::remove_cvref_t<typename view_t::reference>;
    // A matching top-level reference alone says nothing about a subview.
    // Wrap changing policies once so every slice normalizes its own reads.
    constexpr bool stable =
        std::same_as<source_t, typename view_t::value_type> &&
        stable_offset<accessor_t>;
    if constexpr (std::is_const_v<element_t> &&
                  (!Kernel || !arithmetic_c<element_t> || stable ||
                   is_read_only_accessor<accessor_t>)) {
        return view;

    } else {
        using const_accessor_t = std::conditional_t<
            std::same_as<accessor_t, stdex::default_accessor<element_t>>,
            stdex::default_accessor<const element_t>,
            detail::read_only_accessor<accessor_t>>;

        return mdspan<const element_t, typename view_t::extents_type,
                      typename view_t::layout_type, const_accessor_t>{
            view.data_handle(), view.mapping(),
            const_accessor_t{view.accessor()}};
    }
}

} // namespace detail

constexpr auto detail::to_const_mdspan_fn::operator()(auto &&in) const {
    return detail::const_view<true>(std::forward<decltype(in)>(in));
}

// Arithmetic kernels write through a real mutable reference. A read-by-value
// accessor can have a non-const element_type but has no writable destination.
template <typename T>
concept writable_reference_c =
    std::same_as<typename std::remove_cvref_t<T>::reference,
                 typename std::remove_cvref_t<T>::value_type &>;

constexpr auto detail::to_output_mdspan_fn::operator()(auto &&out) const {
    using view_t = decltype(to_mdspan(out));
    static_assert(writable_reference_c<view_t>,
                  "Output requires a mutable element reference.");
    if constexpr (mdspan_c<decltype(out)>) {

        // If the output is already an mdspan, just return it as-is
        return std::forward<decltype(out)>(out);

    } else {
        static_assert(detail::borrowed_source<decltype(out)>,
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
[[nodiscard]] constexpr bool is_c_contiguous(in_t &&in) {
    using base_t = std::remove_cvref_t<in_t>;

    if constexpr (base_t::rank() == 0) {
        return true;

    } else {
        // Empty tensors have no observable element ordering.
        const auto size = extents_size(in.extents());
        if (size == 0) {
            return true;
        }

        if (!in.is_unique() || !in.is_strided()) {
            return false;
        }

        if constexpr (requires { base_t::mapping_type::padding_value; }) {
            // Kokkos can report unused padding on a singleton axis as a
            // gap. Check the actual span, then the observable strides.
            if (static_cast<std::size_t>(in.mapping().required_span_size()) !=
                size) {
                return false;
            }
        } else if (!in.is_exhaustive()) {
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
