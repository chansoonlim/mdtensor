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
enum class number_kind { negative_inf, finite, positive_inf, nan };

template <class T> constexpr number_kind classify(T value) {
    using enum number_kind;
    using limits = std::numeric_limits<T>;
    if constexpr (!std::is_floating_point_v<T>) {
        return finite;
    } else if constexpr (limits::is_iec559 && (sizeof(T) == 4 || sizeof(T) == 8)) {
        using bits =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr bits mask = std::numeric_limits<bits>::max() >> 1;
        constexpr auto inf = std::bit_cast<bits>(limits::infinity());
        const auto raw = std::bit_cast<bits>(value);
        if ((raw & mask) < inf) return finite;
        if ((raw & mask) > inf) return nan;
        return raw == inf ? positive_inf : negative_inf;
    } else {
        // Inspect only the significand and exponent, never x87 padding.
        if constexpr (limits::is_iec559 && limits::max_exponent == 16384 &&
                      (limits::digits == 64 || limits::digits == 113) &&
                      std::endian::native == std::endian::little) {
            if (!std::is_constant_evaluated()) {
                constexpr auto n = limits::digits == 64 ? 8 : 14;
                const auto b =
                    std::bit_cast<std::array<unsigned char, sizeof(T)>>(value);
                if ((b[n + 1] & 127) != 127 || b[n] != 255) return finite;
                // x87 stores the leading one explicitly.
                if (b[n - 1] != (n == 8 ? 128 : 0)) return nan;
                for (int i = 0; i < n - 1; ++i) {
                    if (b[i] != 0) return nan;
                }
                return b[n + 1] == 127 ? positive_inf : negative_inf;
            }
        }
        if (value != value) return nan;
        if (value > limits::max()) return positive_inf;
        if (value < limits::lowest()) return negative_inf;
        return finite;
    }
}

template <class T> constexpr bool is_nan(T value) {
    return classify(value) == number_kind::nan;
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
        const auto x = classify(a), y = classify(b);
        if (x == number_kind::nan || y == number_kind::nan) {
            return std::partial_ordering::unordered;
        }
        if (x != number_kind::finite || y != number_kind::finite) {
            return x <=> y;
        }
        // Compare mixed integer/float pairs at least in double precision.
        using real = std::common_type_t<double, A, B>;
        return static_cast<real>(a) <=> static_cast<real>(b);
    }
}

template <class T> constexpr T magnitude(T v) { return v < 0 ? -v : v; }

template <class A, class B>
constexpr auto distance(A lhs, B rhs) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        // Subtract before rounding. Same-sign distances fit in uintmax_t
        // even at the signed minimum. Opposite signs cannot cancel.
        if (std::cmp_less(+lhs, 0) != std::cmp_less(+rhs, 0)) {
            return magnitude(static_cast<long double>(lhs) -
                             static_cast<long double>(rhs));
        }
        const auto a = static_cast<std::uintmax_t>(lhs);
        const auto b = static_cast<std::uintmax_t>(rhs);
        return static_cast<long double>(a < b ? b - a : a - b);
    } else {
        using real = std::common_type_t<double, A, B>;
        const real a = static_cast<real>(lhs);
        const real b = static_cast<real>(rhs);
        if (a == b) {
            return real{0}; // Also covers equal infinities.
        }
        // Floating overflow cannot be evaluated in a C++20 constant expression.
        constexpr real max = std::numeric_limits<real>::max();
        if (std::is_constant_evaluated() && (a < 0) != (b < 0) &&
            magnitude(a * 0.5 - b * 0.5) > max * 0.5) {
            return std::numeric_limits<real>::infinity();
        }
        return magnitude(a - b);
    }
}

template <class A, class B>
constexpr bool close(A a, B b, tolerance t, bool absolute_only) {
    const auto cmp = order(a, b);
    if (cmp == std::partial_ordering::unordered) {
        return t.equal_nan && is_nan(a) && is_nan(b);
    }
    if (cmp == 0) return true;
    if (t.atol == 0 && (absolute_only || t.rtol == 0)) return false;
    if (classify(a) != number_kind::finite || classify(b) != number_kind::finite) {
        return absolute_only && classify(t.atol) == number_kind::positive_inf;
    }
    const auto error = distance(a, b);
    if (absolute_only) {
        return error <= t.atol;
    }
    using real = std::remove_cv_t<decltype(error)>;
    constexpr real max = std::numeric_limits<real>::max();
    const real ref = magnitude(static_cast<real>(b));
    if (classify(t.rtol) == number_kind::positive_inf && ref == 0.) {
        return false; // Infinity times zero makes the bound unordered.
    }
    if (t.rtol > 1. && ref > max / t.rtol) {
        return true; // The bound is positive infinity.
    }
    const real scaled = t.rtol * ref;
    // Both terms are nonnegative. Use the same overflow guard for their sum.
    return error <= distance(t.atol, -scaled);
}

// A false predicate stops the scan. NE and ANY invert the final result.
template <op Op, class A, class B>
constexpr bool matches(A a, B b, tolerance t) {
    if constexpr (Op == op::all) {
        return static_cast<bool>(a);
    } else if constexpr (Op == op::none || Op == op::any) {
        return !static_cast<bool>(a);
    } else if constexpr (Op == op::near_abs || Op == op::close) {
        return close(a, b, t, Op == op::near_abs);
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
