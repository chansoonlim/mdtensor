/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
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

// Constrain both entry points before any view conversion. A misplaced
// execution policy must not bind as an operand or an explicit tolerance.
template <class T>
concept close_operand_c = core::readable_operand_c<T>;

template <class T>
concept tolerance_c = close_operand_c<T> ||
                      std::same_as<std::remove_cvref_t<T>, default_tolerance>;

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

template <bool protect = true>
constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using ref_t = mdtensor::detail::close_reference_t<decltype(in2)>;
    using diff_t = core::promote_type_t<decltype(in1), ref_t>;
    using scale_t = core::promote_type_t<decltype(rtol), ref_t>;
    using tol_t = core::promote_type_t<decltype(atol), scale_t>;

    // Gradual underflow is selected once for a whole worker or SIMD
    // loop. Keep all three NumPy rounding points in their own dtypes.
    if constexpr (!protect) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const diff_t x = static_cast<diff_t>(in1);
        const ref_t y = static_cast<ref_t>(in2);
        if (x == y || !std::isfinite(y)) {
            out = x == y || (equal_nan && std::isnan(x) && std::isnan(y));
            return;
        }
        const diff_t distance = std::abs(x - static_cast<diff_t>(y));
        const scale_t product =
            static_cast<scale_t>(rtol) * static_cast<scale_t>(std::abs(y));
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
        const auto scaled = __builtin_assoc_barrier(product);
#else
        const auto scaled = product;
#endif
        const tol_t bound = static_cast<tol_t>(atol) + static_cast<tol_t>(scaled);
        out = distance <= bound;
        return;
    }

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

template <core::policy_c P,
          detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(P, detail::close_operand_c auto &&in1,
        detail::close_operand_c auto &&in2,
        rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false)
    requires core::ufunc_output_c<out_t, bool>
{
    const auto run = [&](const auto &x, const auto &y, const auto &r,
                         const auto &a) {
        using ref_t = detail::close_reference_t<
            typename std::remove_cvref_t<decltype(y)>::value_type>;
        const auto op = [equal_nan]<bool protect>(
                            const auto &left, const auto &right,
                            const auto &rt, const auto &at, auto &dst,
                            const auto &) {
            ufunc::isclose_ufunc<protect>(left, right, dst, rt, at, equal_nan);
        };
        return core::detail::apply_elementwise<bool, P::backend>(
            core::detail::arithmetic_kernel<ref_t>(op),
            std::forward<out_t>(out), std::nullopt, x, y, r, a);
    };
    return detail::with_close_inputs(in1, in2, rtol, atol, run);
}

template <detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(detail::close_operand_c auto &&in1,
        detail::close_operand_c auto &&in2,
        rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isclose(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<rtol_t>(rtol),
        std::forward<atol_t>(atol), std::forward<out_t>(out), equal_nan);
}

} // namespace mdtensor
