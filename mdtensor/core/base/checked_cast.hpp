/**
 * @file
 * @brief Range checks for floating-point inputs to integer operations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mdtensor::core {

template <std::floating_point F>
[[nodiscard]] constexpr bool is_finite_value(F value) noexcept {
    using limits = std::numeric_limits<F>;
    if constexpr (limits::is_iec559 && (sizeof(F) == 4 || sizeof(F) == 8)) {
        // Fast-math can discard floating-point comparisons with NaN or
        // infinity.
        using bits_t =
            std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
        constexpr bits_t exponent =
            sizeof(F) == 4 ? 0x7f800000u : 0x7ff0000000000000ull;
        return (std::bit_cast<bits_t>(value) & exponent) != exponent;
    } else if constexpr (limits::is_iec559 && limits::max_exponent == 16384 &&
                         (limits::digits == 64 || limits::digits == 113) &&
                         std::endian::native == std::endian::little) {
        // The 15-bit exponent precedes any x87 padding.
        constexpr auto n = limits::digits == 64 ? 8 : 14;
        const auto bytes =
            std::bit_cast<std::array<unsigned char, sizeof(F)>>(value);
        return (bytes[n + 1] & 0x7f) != 0x7f || bytes[n] != 0xff;
    } else {
        return value >= limits::lowest() && value <= limits::max();
    }
}

// max()+1 is an exact power of two even when max() rounds up in F.
template <std::integral I, std::floating_point F>
inline constexpr F integer_limit_v =
    static_cast<F>(std::numeric_limits<I>::max() / 2 + 1) * F{2};

template <std::integral I, std::floating_point F>
[[nodiscard]] constexpr bool integer_castable(F value) noexcept {
    if (!is_finite_value(value)) {
        return false;
    }
    if constexpr (std::same_as<std::remove_cv_t<I>, bool>) {
        return true;
    }
    using limits = std::numeric_limits<I>;
    constexpr auto lower = static_cast<F>(limits::lowest());
    if constexpr (std::is_signed_v<I> &&
                  std::numeric_limits<F>::digits <= limits::digits) {
        // No representable fractional value lies just below lowest().
        return value >= lower && value < integer_limit_v<I, F>;
    } else {
        // Conversion truncates toward zero, including -0.5 to unsigned zero.
        return value > lower - F{1} && value < integer_limit_v<I, F>;
    }
}

template <std::integral I, std::floating_point F>
[[nodiscard]] constexpr I checked_integer_cast(F value) {
    if (!integer_castable<I>(value)) {
        throw std::invalid_argument("Integer conversion out of range");
    }
    return static_cast<I>(value);
}

// Explicit copies truncate first, then keep the low bits. Converting an
// out-of-range floating value directly to an integer would be undefined.
template <std::integral I, std::floating_point F>
    requires(!std::same_as<I, bool>)
[[nodiscard]] constexpr I modular_integer_cast(F x) {
    if (integer_castable<I>(x))
        return static_cast<I>(x);
    if (!is_finite_value(x))
        throw std::invalid_argument("Nonfinite integer conversion");

    using U = std::make_unsigned_t<I>;
    constexpr F modulus = integer_limit_v<U, F>;
    F r = x < 0 ? -x : x;
    if (r >= modulus) {
        // Binary scaling is exact. When the ulp reaches the modulus,
        // every representable value is already a multiple of it.
        F step = modulus;
        for (int i = 1; step <= r / 2; ++i) {
            if (i >= std::numeric_limits<F>::digits)
                return I{0};
            step *= 2;
        }
        for (; step >= modulus; step /= 2) {
            if (r >= step)
                r -= step;
        }
    }
    const U low = static_cast<U>(r);
    return static_cast<I>(x < 0 ? U{0} - low : low);
}

} // namespace mdtensor::core
