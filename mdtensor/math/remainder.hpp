/**
 * @file
 * @brief Element-wise remainder utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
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

// Near zero a nonzero fmod result may flush before the divisor-sign
// adjustment. Lift the entire calculation by 64 exponent bits. A very
// large dividend is reduced in two steps to avoid overflowing that shift.
template <core::detail::binary_float T>
[[nodiscard]] inline T small_remainder(T x, T y) noexcept {
    using namespace core::detail;
    constexpr T upper = std::numeric_limits<T>::max() * T{0x1p-64};
    if (fp_magnitude(y) > fp_magnitude(std::numeric_limits<T>::infinity()))
        return y;
    if (fp_magnitude(y) > fp_magnitude(upper)) {
        // The dividend is subnormal, too small to affect rounding of y.
        return fp_negative(x) != fp_negative(y) ? y : x;
    }
    const T divisor = scale_up_64(y);
    const T dividend =
        fp_magnitude(x) > fp_magnitude(upper) ? std::fmod(x, divisor) : x;
    const T r = std::fmod(scale_up_64(dividend), divisor);
    if (r == 0)
        return std::copysign(T{0}, y);
    return scale_down_64(fp_negative(r) != fp_negative(y) ? r + divisor : r);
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
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);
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
        if constexpr (core::detail::binary_float<calc_t>) {
            constexpr calc_t low =
                std::numeric_limits<calc_t>::min() * calc_t{0x1p64};
            if (!std::is_constant_evaluated() &&
                (core::detail::subnormal(in1_casted) ||
                 core::detail::fp_magnitude(in2_casted) <
                     core::detail::fp_magnitude(low))) {
                core::detail::store_result(
                    out,
                    mdtensor::detail::small_remainder(in1_casted, in2_casted));
                return;
            }
        }
        result = std::is_constant_evaluated()
                     ? mdtensor::detail::constexpr_fmod(in1_casted, in2_casted)
                     : std::fmod(in1_casted, in2_casted);
        if (result == 0) {
            // A conditional on +/-0 can fold away under -fno-signed-zeros.
            if constexpr (core::detail::binary_float<calc_t>) {
                using U = core::detail::fp_uint<calc_t>;
                constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
                out =
                    std::bit_cast<calc_t>(std::bit_cast<U>(in2_casted) & sign);
            } else {
                out = std::copysign(calc_t{0}, in2_casted);
            }
            return;
        }
    }

    // Floor division gives a nonzero remainder the sign of the divisor.
    if constexpr (std::is_signed_v<calc_t>) {
        if (result != 0 && (result < 0) != (in2_casted < 0)) {
            result = static_cast<calc_t>(result + in2_casted);
        }
    }
    core::detail::store_result(out, result);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t,
          core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(!core::bool_c<dtype>) &&
            core::ufunc_inputs_c<dtype, in1_t, in2_t>
            [[nodiscard]] constexpr auto
            remainder(P, const in1_t &in1, const in2_t &in2,
                      out_t &&out = out_t{std::nullopt},
                      const where_t &where = std::nullopt)
                requires core::ufunc_output_c<
                    out_t, detail::remainder_calc_t<dtype, in1_t, in2_t>>
{
    using calc_t = detail::remainder_calc_t<dtype, in1_t, in2_t>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::remainder_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t,
          core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(!core::bool_c<dtype>) && core::ufunc_inputs_c<dtype, in1_t, in2_t>
                                  [[nodiscard]] constexpr auto
                                  remainder(const in1_t &in1, const in2_t &in2,
                                            out_t &&out = out_t{std::nullopt},
                                            const where_t &where = std::nullopt)
                requires core::ufunc_output_c<
                    out_t, detail::remainder_calc_t<dtype, in1_t, in2_t>>
{
    return mdtensor::remainder<dtype>(exec::default_policy, in1, in2,
                                      std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto remainder_assign = compound_assignment(
    [](auto &...args) { return mdtensor::remainder(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator%(const in1_t &in1, const in2_t &in2) {
    return mdtensor::remainder(in1, in2);
}

template <core::arithmetic_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires core::ufunc_assignable_c<
        in1_t, mdtensor::detail::remainder_calc_t<void, in1_t, in2_t>>
constexpr in1_t &operator%=(in1_t &in1, const in2_t &in2) {
    return detail::remainder_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator%=(v, r); }
constexpr auto operator%=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::remainder_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
