/**
 * @file
 * @brief Element-wise isnan check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace detail {

// Reductions and element-wise kernels need a scalar test without building
// a mask. Fast-math may fold floating comparisons against NaNs to false.
template <core::arithmetic_c T>
[[nodiscard]] constexpr bool is_nan(const T &value) noexcept {
    using limits = std::numeric_limits<T>;
    if constexpr (core::integral_c<T>) {
        return false;

    } else if constexpr (limits::is_iec559 &&
                         (sizeof(T) == 4 || sizeof(T) == 8)) {
        using bits_t =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr auto infinity = std::bit_cast<bits_t>(limits::infinity());
        constexpr auto magnitude = std::numeric_limits<bits_t>::max() >> 1;
        return (std::bit_cast<bits_t>(value) & magnitude) > infinity;

    } else if constexpr (limits::is_iec559 && limits::max_exponent == 16384 &&
                         (limits::digits == 64 || limits::digits == 113) &&
                         std::endian::native == std::endian::little) {
        // x87 extended and binary128 have a 15-bit exponent. Inspect only
        // the value bytes, skipping x87 padding and the explicit integer bit.
        constexpr std::size_t n = limits::digits == 64 ? 8 : 14;
        const auto bytes =
            std::bit_cast<std::array<unsigned char, sizeof(T)>>(value);

        if ((bytes[n + 1] & 0x7f) != 0x7f || bytes[n] != 0xff) {
            return false;
        }

        for (std::size_t i = 0; i < n - 1; ++i) {
            if (bytes[i] != 0) {
                return true;
            }
        }

        constexpr auto mask = limits::digits == 64 ? 0x7f : 0xff;
        return (bytes[n - 1] & mask) != 0;

    } else {
        return std::is_constant_evaluated() ? value != value
                                            : std::isnan(value);
    }
}

} // namespace detail

namespace ufunc {

constexpr void
isnan_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = mdtensor::detail::is_nan(in);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isnan(P, const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isnan_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isnan(const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isnan(exec::default_policy, in, std::forward<out_t>(out),
                           where);
}

} // namespace mdtensor
