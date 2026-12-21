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
    eq,
    eq_nan,
    ne,
    lt,
    le,
    gt,
    ge,
    near_abs,
    close,
    all,
    any,
    none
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
            [&](auto... i) {
                return static_cast<typename T::value_type>(v(i...));
            },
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
    } else if constexpr (limits::is_iec559 &&
                         (sizeof(T) == 4 || sizeof(T) == 8)) {
        using bits =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr bits mask = std::numeric_limits<bits>::max() >> 1;
        constexpr auto inf = std::bit_cast<bits>(limits::infinity());
        const auto raw = std::bit_cast<bits>(value);
        if ((raw & mask) < inf)
            return finite;
        if ((raw & mask) > inf)
            return nan;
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
                if ((b[n + 1] & 127) != 127 || b[n] != 255)
                    return finite;
                // x87 stores the leading one explicitly.
                if (b[n - 1] != (n == 8 ? 128 : 0))
                    return nan;
                for (int i = 0; i < n - 1; ++i) {
                    if (b[i] != 0)
                        return nan;
                }
                return b[n + 1] == 127 ? positive_inf : negative_inf;
            }
        }
        if (value != value)
            return nan;
        if (value > limits::max())
            return positive_inf;
        if (value < limits::lowest())
            return negative_inf;
        return finite;
    }
}

template <class T> constexpr bool is_nan(T value) {
    return classify(value) == number_kind::nan;
}

// Widen a subnormal from its integer significand. Under DAZ even a
// conversion from float to double can replace the source by zero.
template <class Real, class T> constexpr Real promote(T value) {
    using limits = std::numeric_limits<T>;
    if constexpr (limits::is_iec559 && (sizeof(T) == 4 || sizeof(T) == 8) &&
                  std::numeric_limits<Real>::min_exponent <=
                      limits::min_exponent - limits::digits + 1) {
        using bits =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr auto unit = static_cast<Real>(limits::denorm_min());
        constexpr auto sign = bits{1} << (sizeof(T) * 8 - 1);
        const auto raw = std::bit_cast<bits>(value);
        const auto mag = raw & ~sign;
        if (mag < std::bit_cast<bits>(limits::min())) {
            return static_cast<Real>(mag) * (raw & sign ? -unit : unit);
        }
    }
    return static_cast<Real>(value);
}

template <class A, class B> constexpr std::partial_ordering order(A a, B b) {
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
        // Compare same-type IEEE bits in sign/magnitude order. A fast
        // math runtime may otherwise treat subnormal operands as zero.
        if constexpr (std::is_same_v<A, B> &&
                      std::numeric_limits<A>::is_iec559 &&
                      (sizeof(A) == 4 || sizeof(A) == 8)) {
            using bits = std::conditional_t<sizeof(A) == 4, std::uint32_t,
                                            std::uint64_t>;
            const auto key = [](A v) {
                constexpr auto sign = bits{1} << (sizeof(A) * 8 - 1);
                const auto raw = std::bit_cast<bits>(v);
                return raw & sign ? bits{0} - raw : raw | sign;
            };
            return key(a) <=> key(b);
        }
        // Retain floating promotion for mixed pairs, then compare in
        // the common type so the same bit ordering applies at zero.
        if constexpr (!std::is_same_v<A, B>) {
            using real = std::common_type_t<double, A, B>;
            return order(promote<real>(a), promote<real>(b));
        } else {
            return a <=> b;
        }
    }
}

template <class T> constexpr T magnitude(T v) { return v < 0 ? -v : v; }

// A uint64_t and a negative int64_t can be 65 bits apart. Keep the
// carry through the comparison, even if long double has only 64 digits.
using word = std::uintmax_t;
inline constexpr int word_bits = std::numeric_limits<word>::digits;

constexpr word unsigned_abs(auto x) {
    const auto u = static_cast<word>(x);
    return std::cmp_less(+x, 0) ? word{0} - u : u;
}

struct integer_gap {
    word low;
    bool carry;
};

constexpr integer_gap exact_gap(auto a, auto b) {
    const word x = unsigned_abs(a), y = unsigned_abs(b);
    if (std::cmp_less(+a, 0) != std::cmp_less(+b, 0)) {
        return {x + y, x + y < x};
    }
    return {x < y ? y - x : x - y, false};
}

// A nonnegative binary64 tolerance as significand * 2^shift.
struct binary_term {
    word significand;
    int shift;

    constexpr explicit binary_term(double value) {
        constexpr auto hidden = std::uint64_t{1} << 52;
        const auto bits =
            std::bit_cast<std::uint64_t>(value) & 0x7fffffffffffffffULL;
        const auto exponent = static_cast<int>(bits >> 52);
        significand = (bits & (hidden - 1)) | (exponent ? hidden : 0);
        shift = bits ? (exponent ? exponent : 1) - 1023 - 52 : 0;
    }

    constexpr bool bit(int i) const {
        return i >= shift && i <= shift + 52 &&
               ((significand >> (i - shift)) & 1);
    }
};

constexpr bool within_integer_bound(integer_gap gap, word ref, tolerance t) {
    if (!ref || order(t.rtol, 0.) == 0) {
        constexpr auto high = word{1} << (word_bits - 1);
        constexpr double unit = static_cast<double>(high) * 2;
        if (t.atol >= 2 * unit)
            return true;
        if ((t.atol >= unit) != gap.carry)
            return !gap.carry;
        return gap.low <= static_cast<word>(gap.carry ? t.atol - unit : t.atol);
    }
    const binary_term absolute(t.atol), relative(t.rtol);
    // A higher bit (including an infinite tolerance) covers every gap.
    if (absolute.shift + 52 > word_bits || relative.shift + 52 > word_bits) {
        return true;
    }

    // Add atol and rtol * ref from low to high. Each set bit contributes
    // one or ref units. Carry fractional bits into the units column before
    // comparing, so rounding the bound cannot admit the next integer.
    int first =
        absolute.shift < relative.shift ? absolute.shift : relative.shift;
    word carry = 0;
    bool fits = true;
    for (int i = first < 0 ? first : 0; i <= word_bits; ++i) {
        const word extra = relative.bit(i) ? ref : 0;
        const word sum = carry + extra;
        const word digit = sum + absolute.bit(i);
        if (i >= 0) {
            const bool required =
                i == word_bits ? gap.carry : (gap.low >> i) & 1;
            if (required != bool(digit & 1)) {
                fits = !required; // The most significant difference wins.
            }
        }
        const word overflow = sum < carry || digit < sum;
        carry = (digit >> 1) | (overflow << (word_bits - 1));
    }
    return carry || fits;
}

template <class A, class B> constexpr auto distance(A lhs, B rhs) {
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        return exact_gap(lhs, rhs);
    } else {
        using real = std::common_type_t<double, A, B>;
        const real a = promote<real>(lhs);
        const real b = promote<real>(rhs);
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
    if (cmp == 0)
        return true;
    if (order(t.atol, 0.) == 0 && (absolute_only || order(t.rtol, 0.) == 0)) {
        return false;
    }
    if (classify(a) != number_kind::finite ||
        classify(b) != number_kind::finite) {
        return absolute_only && classify(t.atol) == number_kind::positive_inf;
    }
    if (absolute_only)
        t.rtol = 0.;
    if (classify(t.rtol) == number_kind::positive_inf) {
        // Infinity times zero makes the bound unordered.
        return order(b, B{}) != 0;
    }
    if constexpr (std::is_integral_v<A> && std::is_integral_v<B>) {
        return within_integer_bound(exact_gap(a, b), unsigned_abs(b), t);
    } else {
        using real = std::common_type_t<double, A, B>;
        constexpr real max = std::numeric_limits<real>::max();
        const real x = promote<real>(a), y = promote<real>(b);
        const real atol = promote<real>(t.atol), rtol = promote<real>(t.rtol);
        // A tiny reference can give a normal relative bound even when
        // the actual value is much larger. Also cover nearby normal
        // operands with a subnormal difference. Scaling by 2^128 keeps
        // the least binary64 bit normal and the relative term below 2^192.
        if constexpr (sizeof(real) == 8 &&
                      std::numeric_limits<real>::is_iec559) {
            if (magnitude(y) < 0x1p-960 && magnitude(x) < 0x1p895) {
                // Keep both scaled operands below 2^1023 for headroom.
                if (atol >= 0x1p895)
                    return true;
                const auto scaled = [](real v) {
                    const auto raw = std::bit_cast<std::uint64_t>(v);
                    const auto mag = raw & 0x7fffffffffffffffULL;
                    if (mag < (1ULL << 52)) {
                        return static_cast<real>(mag) *
                               (raw >> 63 ? -0x1p-946 : 0x1p-946);
                    }
                    return v * 0x1p128;
                };
                return magnitude(scaled(x) - scaled(y)) <=
                       scaled(atol) + magnitude(scaled(y)) * rtol;
            }
        }
        const real ref = magnitude(y);
        // Leave headroom for both the difference and the tolerance sum.
        // A rounded max / rtol can overflow when multiplied back, even
        // at equality. Scale both sides before any unsafe arithmetic.
        if (magnitude(x) > max / 2 || ref > max / 2 ||
            (rtol > 1 && ref >= (max / 2) / rtol)) {
            const auto quarter = [](real v) -> real {
                if (std::is_constant_evaluated())
                    return v / 4;
                // Keep fast-math from factoring the scale out again.
                const volatile real scaled = v / 4;
                return scaled;
            };
            const real scaled_ref = quarter(ref);
            if (rtol > 1 && scaled_ref > (max / 2) / rtol) {
                return true; // The bound exceeds every scaled difference.
            }
            return magnitude(quarter(x) - quarter(y)) <=
                   quarter(atol) + scaled_ref * rtol;
        }
        return distance(a, b) <= distance(atol, -(ref * rtol));
    }
}

// A false predicate stops the scan. NE and ANY invert the final result.
template <op Op, class A, class B>
constexpr bool matches(A a, B b, tolerance t) {
    if constexpr (Op == op::all) {
        return order(a, A{}) != 0;
    } else if constexpr (Op == op::none || Op == op::any) {
        return order(a, A{}) == 0;
    } else if constexpr (Op == op::near_abs || Op == op::close) {
        return close(a, b, t, Op == op::near_abs);
    } else {
        const auto cmp = order(a, b);
        if constexpr (Op == op::lt)
            return cmp < 0;
        if constexpr (Op == op::le)
            return cmp <= 0;
        if constexpr (Op == op::gt)
            return cmp > 0;
        if constexpr (Op == op::ge)
            return cmp >= 0;
        if constexpr (Op == op::eq_nan && std::is_floating_point_v<A> &&
                      std::is_floating_point_v<B>) {
            return cmp == 0 || (is_nan(a) && is_nan(b));
        }
        return cmp == 0;
    }
}

} // namespace detail

enum class failure {
    none,
    shape,
    element,
    identical,
    no_true,
    invalid_tolerance
};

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
                detail::order(tol.atol, 0.) < 0 ||
                detail::order(tol.rtol, 0.) < 0) {
                out.reason = failure::invalid_tolerance;
                return out;
            }
        }
        if constexpr (Op == op::ne)
            out.reason = failure::identical;
        if constexpr (Op == op::any)
            out.reason = failure::no_true;

        const auto &dims = [&]() -> const auto & {
            if constexpr (std::is_arithmetic_v<L>) {
                return r;
            } else {
                return l;
            }
        }();
        for (auto extent : dims) {
            if (extent == 0)
                return out;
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
