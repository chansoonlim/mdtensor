/**
 * @file
 * @brief To-string conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "../core/core.hpp"

namespace mdtensor {
namespace detail {

inline constexpr int numpy_default_precision = 8;

// A library may support scientific output but lack long double input.
// Only a subnormal rendered as zero needs this round-trip check.
template <std::floating_point Wide>
[[nodiscard]] inline bool read_tiny_decimal(const char *first, const char *last,
                                            Wide &value) {
    constexpr auto fmt = std::chars_format::scientific;
    if constexpr (requires { std::from_chars(first, last, value, fmt); }) {
        const auto r = std::from_chars(first, last, value, fmt);
        return r.ec == std::errc{} && r.ptr == last;
    } else {
        // Read only the normal significand in double. Applying the negative
        // exponent in Wide avoids flushing or overflowing the parser.
        double significand{};
        const auto m = std::from_chars(first, last, significand,
                                       std::chars_format::fixed);
        if (m.ec != std::errc{} || m.ptr == last || *m.ptr != 'e')
            return false;
        int exponent{};
        const auto e = std::from_chars(m.ptr + 1, last, exponent);
        if (e.ec != std::errc{} || e.ptr != last)
            return false;
        value = static_cast<Wide>(significand) * std::pow(Wide{10}, exponent);
        return true;
    }
}

template <std::floating_point value_t>
[[nodiscard]] inline std::string floating_value_to_string(const value_t value) {
    if (std::isnan(value)) {
        return "nan";

    } else if (std::isinf(value)) {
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
        core::detail::truth(magnitude) &&
        (magnitude < value_t{1e-4} || magnitude >= value_t{1e8});

    const std::chars_format format = use_scientific
                                         ? std::chars_format::scientific
                                         : std::chars_format::fixed;

    std::array<char, 128> buffer{};

    // First obtain the shortest round-trippable representation.
    auto *const begin = buffer.data();
    auto *const end = begin + buffer.size();
    auto [ptr, ec] = std::to_chars(begin, end, value, format);

    // Some standard libraries format a subnormal as zero under DAZ.
    // Where a wider exponent range is available, find the shortest
    // decimal that rounds back to the stored value, up to our digit cap.
    if constexpr (core::detail::binary_float<value_t> &&
                  std::numeric_limits<long double>::min_exponent <
                      std::numeric_limits<value_t>::min_exponent -
                          std::numeric_limits<value_t>::digits) {
        if (core::detail::subnormal(value) && ec == std::errc{} &&
            begin[core::detail::fp_negative(value)] == '0') {
            const auto wide = core::detail::fp_cast<long double>(value);
            for (int digits = 0; digits <= numpy_default_precision; ++digits) {
                const auto r = std::to_chars(begin, end, wide, format, digits);
                ptr = r.ptr;
                ec = r.ec;
                if (ec != std::errc{} || digits == numpy_default_precision)
                    break;
                long double parsed{};
                if (read_tiny_decimal(begin, ptr, parsed) &&
                    core::cmp_equal(core::detail::fp_cast<value_t>(parsed),
                                    value))
                    break;
            }
        }
    }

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

namespace operators {

template <typename in_t>
    requires(core::md_c<in_t> || core::extents_c<in_t>)
inline std::ostream &operator<<(std::ostream &os, const in_t &in) {
    return os << mdtensor::to_string(in);
}

} // namespace operators
} // namespace mdtensor
