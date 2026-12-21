/**
 * @file
 * @brief Element-wise logarithm utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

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

template <core::floating_c calc_t>
constexpr void
log_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const calc_t x = core::detail::fp_cast<calc_t>(in);

    if (std::is_constant_evaluated()) {
        // NOTE: std::log is not required to be constexpr in C++20.
        out = detail::log_constexpr(x);

    } else {
        if constexpr (core::detail::binary_float<calc_t>) {
            if (core::detail::subnormal(x)) {
                out = std::log(core::detail::scale_up_64(x)) -
                      calc_t{64} * std::numbers::ln2_v<calc_t>;
                return;
            }
        }
        out = std::log(x);
    }
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto log(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::log_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto log(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::log<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
