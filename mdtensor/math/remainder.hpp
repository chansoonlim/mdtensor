/**
 * @file
 * @brief Element-wise remainder utilities for mdtensor.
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

#include "../core/core.hpp"

namespace mdtensor {
namespace detail {

// NumPy uses the int8 loop for two Boolean inputs.
template <typename dtype, typename in1_t, typename in2_t>
using remainder_calc_t =
    std::conditional_t<core::bool_c<core::calc_type_t<dtype, in1_t, in2_t>>,
                       std::int8_t, core::calc_type_t<dtype, in1_t, in2_t>>;

// C++20 has no constexpr std::fmod. Reduce by powers of two so a large
// quotient never needs to fit in an integer or even in a floating type.
template <core::floating_c T>
[[nodiscard]] constexpr T constexpr_fmod(T x, T y) noexcept {
    using limits = std::numeric_limits<T>;
    if (x != x || y != y || y == 0 || x < limits::lowest() ||
        x > limits::max()) {
        return limits::quiet_NaN();
    }

    T value = x < 0 ? -x : x;
    const T divisor = y < 0 ? -y : y;
    if (value < divisor) {
        return x;
    }

    T step = divisor;
    while (step <= value - step) {
        step *= 2;
    }
    for (;;) {
        if (value >= step) {
            value -= step;
        }
        if (step == divisor) {
            return x < 0 ? -value : value;
        }
        step /= 2;
    }
}

} // namespace detail
namespace ufunc {

template <core::arithmetic_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
remainder_ufunc(const core::arithmetic_c auto &in1,
                const core::arithmetic_c auto &in2,
                core::arithmetic_c auto &out,
                const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    const auto in1_casted = static_cast<calc_t>(in1);
    const auto in2_casted = static_cast<calc_t>(in2);
    calc_t result;

    if constexpr (core::integral_c<calc_t>) {
        // Avoid both division by zero and the signed minimum % -1 case.
        if (in2_casted == 0 || (std::is_signed_v<calc_t> &&
                                in2_casted == static_cast<calc_t>(-1))) {
            out = calc_t{0};
            return;
        }
        result = static_cast<calc_t>(in1_casted % in2_casted);

    } else {
        result = std::is_constant_evaluated()
                     ? mdtensor::detail::constexpr_fmod(in1_casted, in2_casted)
                     : std::fmod(in1_casted, in2_casted);
        if (result == 0) {
            out = in2_casted < 0 ? -calc_t{0} : calc_t{0};
            return;
        }
    }

    // Floor division gives a nonzero remainder the sign of the divisor.
    if constexpr (std::is_signed_v<calc_t>) {
        if (result != 0 && (result < 0) != (in2_casted < 0)) {
            result = static_cast<calc_t>(result + in2_casted);
        }
    }
    out = result;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t,
          core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(std::is_void_v<dtype> || core::floating_c<dtype> ||
             (core::integral_c<dtype> && !core::bool_c<dtype> &&
              core::integral_tensor_c<in1_t> && core::integral_tensor_c<in2_t>))
[[nodiscard]] constexpr auto remainder(const in1_t &in1, const in2_t &in2,
                                       out_t &&out = out_t{std::nullopt},
                                       const where_t &where = std::nullopt) {
    const auto in1_mds = core::ufunc_input(in1);
    const auto in2_mds = core::ufunc_input(in2);
    const auto where_mds = core::ufunc_input(where);

    using calc_t = detail::remainder_calc_t<dtype, in1_t, in2_t>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::remainder_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(core::arithmetic_md_c<in1_t> || core::arithmetic_md_c<in2_t>)
[[nodiscard]] constexpr auto operator%(const in1_t &in1, const in2_t &in2) {
    return mdtensor::remainder(in1, in2);
}

template <core::arithmetic_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires core::ufunc_assignable_c<
        in1_t, mdtensor::detail::remainder_calc_t<void, in1_t, in2_t>>
constexpr in1_t &operator%=(in1_t &in1, const in2_t &in2) {
    static_cast<void>(mdtensor::remainder(in1, in2, in1));
    return in1;
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator%=(v, r); }
constexpr auto operator%=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return mdtensor::remainder(out.view, rhs, out);
}

} // namespace core
} // namespace mdtensor
