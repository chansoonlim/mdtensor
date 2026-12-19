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
using close_reference_t = std::conditional_t<core::integral_c<B>, double,
                                             std::remove_cvref_t<B>>;

// NumPy's defaults are Python floats. They adopt the dtype of the operand
// at each step. Explicit C++ scalars and tensors retain their own dtype.
struct default_tolerance {
    double value;
};

template <typename T, typename Tol>
[[nodiscard]] constexpr decltype(auto) close_tolerance(const Tol &tol) {
    if constexpr (std::is_same_v<Tol, default_tolerance>) {
        return static_cast<T>(tol.value);

    } else {
        return (tol);
    }
}

} // namespace detail

namespace ufunc {

constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using ref_t = mdtensor::detail::close_reference_t<decltype(in2)>;
    using diff_t = core::promote_type_t<decltype(in1), ref_t>;
    using scale_t = core::promote_type_t<decltype(rtol), ref_t>;
    using tol_t = core::promote_type_t<decltype(atol), scale_t>;

    const auto x = static_cast<diff_t>(in1);
    const auto y = static_cast<ref_t>(in2);
    if (x == y) {
        out = true; // Includes equal infinities, even at zero tolerance.
        return;
    }
    const bool x_nan = isnan(x);
    const bool y_nan = isnan(y);
    if (x_nan || y_nan || isinf(y)) {
        out = equal_nan && x_nan && y_nan;
        return;
    }

    // Match the separate NumPy ufuncs. The tolerances do not widen x - y,
    // and atol does not widen the product rtol * abs(y).
    const auto distance = absolute(x - static_cast<diff_t>(y));
    const auto product =
        static_cast<scale_t>(rtol) * static_cast<scale_t>(absolute(y));
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
    // GCC can otherwise contract across statements into a single FMA.
    const auto scaled = __builtin_assoc_barrier(product);
#else
    const auto scaled = product;
#endif
    const auto tolerance =
        static_cast<tol_t>(atol) + static_cast<tol_t>(scaled);
    out = distance <= tolerance;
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
        const bool equal_nan = false) {
    using ref_t =
        detail::close_reference_t<core::common_value_type_t<decltype(in2)>>;
    const auto &r = detail::close_tolerance<ref_t>(rtol);
    using scale_t = core::common_value_type_t<ref_t, decltype(r)>;
    const auto &a = detail::close_tolerance<scale_t>(atol);

    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto rtol_mds = core::to_const_mdspan(r);
    const auto atol_mds = core::to_const_mdspan(a);

    auto out_md = core::resolve_broadcasted_output<bool>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, rtol_mds, atol_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>>(
        [&](auto &&...elems) {
            ufunc::isclose_ufunc(std::forward<decltype(elems)>(elems)...,
                                 equal_nan);
        },
        std::integer_sequence<bool, true, true, false, true, true>{}, in1_mds,
        in2_mds, out_md, rtol_mds, atol_mds);

    return out_md;
}

} // namespace mdtensor
