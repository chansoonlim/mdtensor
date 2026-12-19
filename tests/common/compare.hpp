/**
 * @file
 * @brief Independent C++20 predicates for scalar, mdarray and mdspan tests.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

namespace md_test {

// A tensor pair must have identical shapes. Only a C++ scalar expands.
// NE is the complement of EQ. All ordered relations require every pair.
enum class op {
    eq, eq_nan, ne, lt, le, gt, ge, near_abs, close, all, any, none
};

struct tolerance {
    double rtol = 1e-5;
    double atol = 1e-8;
    bool equal_nan = false;
};

namespace detail {

template <class T> constexpr auto shape(const T &value) {
    if constexpr (std::is_arithmetic_v<T>) {
        return std::array<std::size_t, 0>{};
    } else {
        std::array<std::size_t, T::rank()> dims{};
        for (std::size_t i = 0; i < dims.size(); ++i) {
            dims[i] = static_cast<std::size_t>(value.extent(i));
        }
        return dims;
    }
}

// Read by logical coordinates, including strided and custom-accessor views.
// Do not use the library's comparison, broadcast, batch or reduction kernels.
template <class T, std::size_t N>
constexpr auto read(const T &v, const std::array<std::size_t, N> &index) {
    if constexpr (std::is_arithmetic_v<T>) {
        return v;
    } else {
        return std::apply(
            [&](auto... i) { return static_cast<typename T::value_type>(v(i...)); },
            index);
    }
}

template <std::size_t N>
constexpr bool advance(std::array<std::size_t, N> &index,
                       const std::array<std::size_t, N> &dims) {
    for (std::size_t i = N; i > 0; --i) {
        if (++index[i - 1] < dims[i - 1]) {
            return true;
        }
        index[i - 1] = 0;
    }
    return false;
}

// Keep this oracle independent of mdtensor. Under finite-math-only the
// compiler can fold x != x to false even for a NaN passed by the caller.
template <class T> constexpr bool is_nan(T value) {
    if constexpr (!std::is_floating_point_v<T>) {
        return false;
    } else if constexpr (std::numeric_limits<T>::is_iec559 &&
                         (sizeof(T) == 4 || sizeof(T) == 8)) {
        using bits =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr bits mask = std::numeric_limits<bits>::max() >> 1;
        constexpr bits inf =
            std::bit_cast<bits>(std::numeric_limits<T>::infinity());
        return (std::bit_cast<bits>(value) & mask) > inf;
    } else {
        return value != value;
    }
}

template <class A, class B>
constexpr std::partial_ordering order(A a, B b) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        // Unary + promotes bool and character types for std::cmp_*.
        if (std::cmp_equal(+a, +b)) {
            return std::partial_ordering::equivalent;
        }
        return std::cmp_less(+a, +b) ? std::partial_ordering::less
                                      : std::partial_ordering::greater;
    } else {
        if (is_nan(a) || is_nan(b)) return std::partial_ordering::unordered;
        // Compare mixed integer/float pairs at least in double precision.
        using real = std::common_type_t<double, A, B>;
        return static_cast<real>(a) <=> static_cast<real>(b);
    }
}

constexpr double magnitude(double v) { return v < 0 ? -v : v; }

constexpr double distance(double a, double b) {
    if (a == b) {
        return 0.; // Also covers equal infinities.
    }
    // Floating overflow cannot be evaluated in a C++20 constant expression.
    if (std::is_constant_evaluated() && (a < 0) != (b < 0) &&
        magnitude(a * 0.5 - b * 0.5) > std::numeric_limits<double>::max() * 0.5) {
        return std::numeric_limits<double>::infinity();
    }
    return magnitude(a - b);
}

constexpr bool close(double a, double b, tolerance t, bool absolute_only) {
    if (is_nan(a) || is_nan(b)) {
        return t.equal_nan && is_nan(a) && is_nan(b);
    }
    // A comparison against a constant infinity can also be folded to
    // false under finite-math-only. NaN pairs have already been handled.
    using bytes = std::array<unsigned char, sizeof(double)>;
    if (a == b || std::bit_cast<bytes>(a) == std::bit_cast<bytes>(b)) {
        return true;
    }
    if (absolute_only) {
        return distance(a, b) <= t.atol;
    }
    constexpr double max = std::numeric_limits<double>::max();
    const double ref = magnitude(b);
    if (ref > max || magnitude(a) > max) {
        return false;
    }
    if (t.rtol > max && ref == 0.) {
        return false; // Infinity times zero makes the bound unordered.
    }
    if (t.rtol > 1. && ref > max / t.rtol) {
        return true; // The bound is positive infinity.
    }
    const double scaled = t.rtol * ref;
    // Both terms are nonnegative. Use the same overflow guard for their sum.
    return distance(a, b) <= distance(t.atol, -scaled);
}

// A false predicate stops the scan. NE and ANY invert the final result.
template <op Op, class A, class B>
constexpr bool matches(A a, B b, tolerance t) {
    if constexpr (Op == op::all) {
        return static_cast<bool>(a);
    } else if constexpr (Op == op::none || Op == op::any) {
        return !static_cast<bool>(a);
    } else if constexpr (Op == op::near_abs || Op == op::close) {
        return close(static_cast<double>(a), static_cast<double>(b), t,
                     Op == op::near_abs);
    } else {
        const auto cmp = order(a, b);
        if constexpr (Op == op::lt) return cmp < 0;
        if constexpr (Op == op::le) return cmp <= 0;
        if constexpr (Op == op::gt) return cmp > 0;
        if constexpr (Op == op::ge) return cmp >= 0;
        if constexpr (Op == op::eq_nan && std::is_floating_point_v<A> &&
                      std::is_floating_point_v<B>) {
            return cmp == 0 || (is_nan(a) && is_nan(b));
        }
        return cmp == 0;
    }
}

} // namespace detail

enum class failure { none, shape, element, identical, no_true, invalid_tolerance };

template <std::size_t N, class A, class B> struct result {
    failure reason = failure::none;
    std::array<std::size_t, N> index{};
    A actual{};
    B expected{};

    [[nodiscard]] constexpr bool passed() const {
        return reason == failure::none;
    }
};

// Return the first mismatch, including the values already read. No temporary
// mask, repeated input evaluation or dynamic allocation is needed.
template <op Op, class L, class R>
[[nodiscard]] constexpr auto compare(const L &lhs, const R &rhs,
                                     tolerance tol = {}) {
    const auto l = detail::shape(lhs);
    const auto r = detail::shape(rhs);
    constexpr bool both = !std::is_arithmetic_v<L> && !std::is_arithmetic_v<R>;
    constexpr auto mismatch = Op == op::ne ? failure::none : failure::shape;
    constexpr std::size_t n = std::is_arithmetic_v<L> ? r.size() : l.size();
    using left = decltype(detail::read(lhs, l));
    using right = decltype(detail::read(rhs, r));
    result<n, left, right> out;

    if constexpr (both && l.size() != r.size()) {
        out.reason = mismatch;
    } else {
        if constexpr (both) {
            if (l != r) {
                out.reason = mismatch;
                return out;
            }
        }
        if constexpr (Op == op::near_abs || Op == op::close) {
            if (detail::is_nan(tol.atol) || detail::is_nan(tol.rtol) ||
                tol.atol < 0. || tol.rtol < 0.) {
                out.reason = failure::invalid_tolerance;
                return out;
            }
        }
        if constexpr (Op == op::ne) out.reason = failure::identical;
        if constexpr (Op == op::any) out.reason = failure::no_true;

        const auto &dims = [&]() -> const auto & {
            if constexpr (std::is_arithmetic_v<L>) {
                return r;
            } else {
                return l;
            }
        }();
        for (auto extent : dims) {
            if (extent == 0) return out;
        }
        do {
            const auto a = detail::read(lhs, out.index);
            const auto b = detail::read(rhs, out.index);
            if (!detail::matches<Op>(a, b, tol)) {
                if constexpr (Op == op::ne || Op == op::any) {
                    out.reason = failure::none;
                } else {
                    out.reason = failure::element;
                    out.actual = a;
                    out.expected = b;
                }
                break;
            }
        } while (detail::advance(out.index, dims));
    }
    return out;
}

[[nodiscard]] constexpr bool equal(const auto &a, const auto &b) {
    return compare<op::eq>(a, b).passed();
}

} // namespace md_test
