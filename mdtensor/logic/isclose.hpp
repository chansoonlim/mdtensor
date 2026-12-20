/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../math/absolute.hpp"
#include "isinf.hpp"
#include "isnan.hpp"

namespace mdtensor {
namespace detail {

// np.result_type(b, 1.) keeps a floating reference and converts integers
// (including bool) to float64 before both subtraction and equality.
template <typename B>
using close_reference_t =
    std::conditional_t<core::integral_c<B>, double, std::remove_cvref_t<B>>;

// NumPy's defaults are Python floats. They adopt the dtype of the operand
// at each step. Explicit C++ scalars and tensors retain their own dtype.
struct default_tolerance {
    double value;
};

template <typename T, typename Tol>
[[nodiscard]] constexpr decltype(auto) close_tolerance(Tol &tol) {
    if constexpr (std::is_same_v<std::remove_cv_t<Tol>, default_tolerance>) {
        return static_cast<T>(tol.value);

    } else {
        return (tol);
    }
}

// Infer dtypes from the views so adapters only need to_mdspan(). Keep
// default tolerance values alive for the entire batch.
[[nodiscard]] constexpr auto with_close_inputs(auto &in1, auto &in2, auto &rtol,
                                               auto &atol, auto &&run) {
    const auto in1_mds = core::detail::kernel_input(in1);
    const auto in2_mds = core::detail::kernel_input(in2);
    using ref_t = close_reference_t<typename decltype(in2_mds)::value_type>;

    auto &&relative_tol = close_tolerance<ref_t>(rtol);
    const auto rtol_mds = core::detail::kernel_input(relative_tol);
    using scale_t =
        core::promote_type_t<ref_t, typename decltype(rtol_mds)::value_type>;
    auto &&absolute_tol = close_tolerance<scale_t>(atol);
    const auto atol_mds = core::detail::kernel_input(absolute_tol);

    return run(in1_mds, in2_mds, rtol_mds, atol_mds);
}

// C++20 rejects overflowing and invalid operations in constant expressions.
// Reproduce the rounded result of each NumPy operation in its own dtype.
template <core::floating_c T>
[[nodiscard]] constexpr T close_add(T a, T b) noexcept {
    if (std::is_constant_evaluated()) {
        using limits = std::numeric_limits<T>;
        constexpr T inf = limits::infinity();
        if (a != a || b != b || ((a == inf || a == -inf) && b == -a)) {
            return limits::quiet_NaN();
        }

        // A half-sized sum retains the rounding boundary at the top of
        // the binary range, including max + a small finite increment.
        constexpr T half_max = limits::max() / 2;
        const T half = a / 2 + b / 2;
        if (half > half_max) {
            return inf;
        }
        if (half < -half_max) {
            return -inf;
        }
    }
    return core::detail::fp_sum(a, b);
}

// The reference is finite here and magnitude is its absolute value.
template <core::floating_c T>
[[nodiscard]] constexpr T close_product(T rtol, T magnitude) noexcept {
    if (std::is_constant_evaluated()) {
        using limits = std::numeric_limits<T>;
        constexpr T inf = limits::infinity();
        const T r = rtol < 0 ? -rtol : rtol;
        if (rtol != rtol || (r == inf && magnitude == 0)) {
            return limits::quiet_NaN();
        }

        if (r > 1 && magnitude > 1) {
            // Avoid overflowing even the half product. Division alone
            // cannot decide the boundary because its result is rounded.
            const T half = r / 2;
            if (half >= limits::max() / magnitude ||
                half * magnitude > limits::max() / 2) {
                return rtol < 0 ? -inf : inf;
            }
        }
    }
    return core::detail::fp_product(rtol, magnitude);
}

} // namespace detail

namespace ufunc {

constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using ref_t = mdtensor::detail::close_reference_t<decltype(in2)>;
    using diff_t = core::promote_type_t<decltype(in1), ref_t>;
    using scale_t = core::promote_type_t<decltype(rtol), ref_t>;
    using tol_t = core::promote_type_t<decltype(atol), scale_t>;

    const auto x = core::detail::fp_cast<diff_t>(in1);
    const auto y = core::detail::fp_cast<ref_t>(in2);
    // Finite-only optimizations can turn unordered comparisons into equality.
    const bool x_nan = mdtensor::detail::is_nan(x);
    const bool y_nan = mdtensor::detail::is_nan(y);
    if (x_nan || y_nan) {
        out = equal_nan && x_nan && y_nan;
        return;
    }
    if (core::cmp_equal(x, y)) {
        out = true; // Includes equal infinities, even at zero tolerance.
        return;
    }
    if (isinf(y)) {
        out = false;
        return;
    }

    // Match the separate NumPy ufuncs. The tolerances do not widen x - y,
    // and atol does not widen the product rtol * abs(y).
    const auto distance =
        absolute(mdtensor::detail::close_add(
            x, -core::detail::fp_cast<diff_t>(y)));
    const auto product = mdtensor::detail::close_product(
        core::detail::fp_cast<scale_t>(rtol),
        core::detail::fp_cast<scale_t>(absolute(y)));
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
    // GCC can otherwise contract across statements into a single FMA.
    const auto scaled = __builtin_assoc_barrier(product);
#else
    const auto scaled = product;
#endif
    const auto tolerance = mdtensor::detail::close_add(
        core::detail::fp_cast<tol_t>(atol),
        core::detail::fp_cast<tol_t>(scaled));
    out = core::cmp_less_equal(distance, tolerance);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename rtol_t = detail::default_tolerance,
          typename atol_t = detail::default_tolerance,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(auto &&in1, auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false)
    requires core::ufunc_output_c<out_t, bool>
{
    const auto run = [&](const auto &x, const auto &y, const auto &r,
                         const auto &a) {
        auto out_md = core::resolve_broadcasted_output<bool>(
            core::forward_output<out_t>(out), core::extents<std::uint8_t>{}, x,
            y, r, a, out);

        core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>>(
            [equal_nan](auto &&...elems) {
                ufunc::isclose_ufunc(std::forward<decltype(elems)>(elems)...,
                                     equal_nan);
            },
            std::integer_sequence<bool, true, true, false, true, true>{}, x, y,
            out_md, r, a);
        return out_md;
    };
    return detail::with_close_inputs(in1, in2, rtol, atol, run);
}

} // namespace mdtensor
