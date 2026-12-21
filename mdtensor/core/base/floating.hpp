/**
 * @file
 * @brief Read IEEE values without depending on denormal handling modes.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mdtensor::core::detail {

// The process that linked the application may enable DAZ or FTZ even
// when this translation unit used ordinary math flags. Select once per
// kernel, never change the caller's mode. Elsewhere use the portable
// path without assuming that the active mode supports gradual underflow.
constexpr bool protect_subnormals() {
    if (std::is_constant_evaluated())
        return false;
#if defined(__SSE__) && (defined(__i386__) || defined(__x86_64__)) &&          \
    (defined(__GNUC__) || defined(__clang__))
    return (__builtin_ia32_stmxcsr() & ((1u << 6) | (1u << 15))) != 0;
#else
    return true;
#endif
}

template <typename T>
concept binary_float =
    std::floating_point<T> && std::numeric_limits<T>::is_iec559 &&
    ((sizeof(T) == 4 && std::numeric_limits<T>::digits == 24) ||
     (sizeof(T) == 8 && std::numeric_limits<T>::digits == 53));

template <binary_float T>
using fp_uint =
    std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <binary_float T> constexpr fp_uint<T> fp_magnitude(T x) noexcept {
    constexpr auto mask = std::numeric_limits<fp_uint<T>>::max() >> 1;
    return std::bit_cast<fp_uint<T>>(x) & mask;
}

template <binary_float T> constexpr bool fp_negative(T x) noexcept {
    return std::bit_cast<fp_uint<T>>(x) >> (sizeof(T) * 8 - 1);
}

// Test the stored magnitude. Hardware comparison to zero can erase the
// distinction between zero and a nonzero subnormal mask under DAZ.
template <class T>
constexpr bool truth(const T &x) noexcept(noexcept(static_cast<bool>(x))) {
    if constexpr (binary_float<T>) {
#if defined(__clang__)
        // Clang can replace a masked-bit zero test with a floating
        // comparison, which treats a stored subnormal as zero under DAZ.
        // Fold the exponent and fraction with integer operations instead.
        constexpr auto shift = std::numeric_limits<T>::digits - 1;
        constexpr auto fraction = (fp_uint<T>{1} << shift) - 1;
        const auto m = fp_magnitude(x);
        return ((m >> shift) | (m & fraction)) != 0;
#else
        return fp_magnitude(x) != 0;
#endif
    } else {
        return static_cast<bool>(x);
    }
}

template <class T> constexpr bool subnormal(T x) noexcept {
    if constexpr (binary_float<T>)
        return fp_magnitude(x) - 1 <
               fp_magnitude(std::numeric_limits<T>::min()) - 1;
    else
        return false;
}

// Convert a nonnegative count of minimum subnormal units back to bits,
// rounding ties to even. A carry may produce the smallest normal value.
template <binary_float T, std::floating_point F,
          class Residual = std::nullptr_t>
constexpr T fp_from_units(F units, bool negative,
                          Residual residual = {}) noexcept {
    using U = fp_uint<T>;
    constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
    auto n = static_cast<U>(units);
    const F tail = units - static_cast<F>(n);
    bool above = tail > F{0.5};
    if (tail == F{0.5}) {
        // A rounded product can land exactly on a half-unit. Inspect the
        // lost bits before treating that case as an actual tie.
        F error{};
        if constexpr (!std::is_same_v<Residual, std::nullptr_t>)
            error = residual();
        above = error > 0 || (error == 0 && (n & 1));
    }
    if (above)
        ++n;
    return std::bit_cast<T>(negative ? (n | sign) : n);
}

// Widen the significand before converting a tiny input. Conversely, count
// units in the wider format before narrowing into the subnormal range.
template <typename To, typename From>
constexpr To fp_cast(From x) noexcept(noexcept(static_cast<To>(x))) {
    if constexpr (std::same_as<To, bool>) {
        return truth(x);
    } else if constexpr (std::floating_point<To> && std::floating_point<From>) {
        using src = std::numeric_limits<From>;
        using dst = std::numeric_limits<To>;
        if constexpr (binary_float<From> &&
                      dst::min_exponent < src::min_exponent - src::digits) {
            if (!std::is_constant_evaluated() && subnormal(x)) {
                constexpr To unit = src::denorm_min();
                const To v = static_cast<To>(fp_magnitude(x)) * unit;
                return fp_negative(x) ? -v : v;
            }
        } else if constexpr (binary_float<To> &&
                             src::min_exponent <
                                 dst::min_exponent - dst::digits) {
            if (!std::is_constant_evaluated() &&
                std::abs(x) < static_cast<From>(dst::min())) {
                constexpr From unit = dst::denorm_min();
                return fp_from_units<To>(std::abs(x) / unit, std::signbit(x));
            }
        }
    }
    return static_cast<To>(x);
}

// A wider destination changes storage only. A plain implicit conversion
// can discard a correctly rounded subnormal result when DAZ is enabled.
template <typename To, typename From>
constexpr void store_result(To &out, From value) noexcept {
    out = fp_cast<std::remove_cv_t<To>>(value);
}

// A 64-bit exponent shift makes even the smallest binary64 subnormal
// normal. Reconstruct its value from its fraction instead of multiplying
// an operand that DAZ could first turn into zero.
template <binary_float T> constexpr T scale_up_64(T x) noexcept {
    if (subnormal(x)) {
        constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
        const T v = static_cast<T>(fp_magnitude(x)) * step;
        return fp_negative(x) ? -v : v;
    }
    return x * T{0x1p64};
}

template <binary_float T> constexpr T scale_down_64(T x) noexcept {
    constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
    if (fp_magnitude(x) < fp_magnitude(low)) {
        constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
        return fp_from_units<T>(std::abs(x) / step, fp_negative(x));
    }
    return x * T{0x1p-64};
}

// Above this range a subnormal addend is less than half an ulp, and
// cancellation of two distinct normals cannot yield a subnormal.
template <std::floating_point T> constexpr T fp_sum(T a, T b) noexcept {
#if defined(__clang__)
    // The reduction tree also depends on this out-of-line addition.
#pragma clang fp reassociate(off)
#endif
    if constexpr (binary_float<T>) {
        constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
        if (!std::is_constant_evaluated() &&
            fp_magnitude(a) < fp_magnitude(low) &&
            fp_magnitude(b) < fp_magnitude(low)) {
            return scale_down_64(scale_up_64(a) + scale_up_64(b));
        }
    }
    return a + b;
}

template <std::floating_point T> constexpr T fp_product(T a, T b) noexcept {
    if constexpr (binary_float<T>) {
        constexpr int shift = std::numeric_limits<T>::digits - 1;
        constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
        const auto x = fp_magnitude(a) >> shift;
        const auto y = fp_magnitude(b) >> shift;
        if (!std::is_constant_evaluated() &&
            (subnormal(a) || subnormal(b) || x + y <= bias)) {
            // Scaling only the smaller factor also handles subnormal * max.
            // If both are subnormal, their product rounds to zero.
            const auto small = scale_up_64(x <= y ? a : b);
            const auto large = x <= y ? b : a;
            const T product = small * large;
            constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
            if (fp_magnitude(product) >= fp_magnitude(low))
                return product * T{0x1p-64};
            constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
            const T units = std::abs(product) / step;
            return fp_from_units<T>(units, fp_negative(product), [=] {
                return std::fma(std::abs(small) / step, std::abs(large),
                                -units);
            });
        }
    }
    return a * b;
}

} // namespace mdtensor::core::detail
