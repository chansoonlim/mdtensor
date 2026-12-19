/**
 * @file
 * @brief Element-wise square root utilities for mdtensor.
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
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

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

template <core::floating_c calc_t>
constexpr void
sqrt_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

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

template <core::ufunc_dtype_c dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires (std::is_void_v<dtype> || core::floating_c<dtype>) &&
             core::ufunc_output_c<
                 out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    const auto in_mds = core::ufunc_input(in);
    const auto where_mds = core::ufunc_input(where);

    using calc_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{}, in_mds,
        where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::sqrt_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        where_mds);

    return out_md;
}

} // namespace mdtensor
