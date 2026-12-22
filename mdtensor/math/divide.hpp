/**
 * @file
 * @brief Element-wise division utilities for mdtensor.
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
#include "detail/tiny_ratio.hpp"

namespace mdtensor {
namespace detail {

template <core::floating_c T>
[[nodiscard]] constexpr T divide_quotient(T x, T y) noexcept {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#elif defined(__RECIPROCAL_MATH__) || defined(__ASSOCIATIVE_MATH__) ||         \
    defined(__FAST_MATH__) || defined(_M_FP_FAST)
    // A shared reciprocal may overflow, flush to zero or round max()
    // to infinity. In those ranges a zero numerator can instead divide
    // by a signed unit. Keep zero and NaN divisors intact. The resulting
    // lane-dependent divisor lets GCC vectorize the division directly.
    if (!std::is_constant_evaluated()) {
        constexpr T limit = T{1} / std::numeric_limits<T>::min();
        const T a = std::abs(y);
        const bool risky = (a > T{0} && a < T{1}) || a >= limit;
        const T den = risky && x == T{0} ? std::copysign(T{1}, y) : y;
        return x / den;
    }
#endif
    return x / y;
}

} // namespace detail

namespace ufunc {

template <core::floating_c calc_t, bool protect = true>
constexpr void
divide_ufunc(const core::arithmetic_c auto &in1,
             const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
             const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#endif
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto x = core::detail::fp_cast<calc_t>(in1);
    const auto y = core::detail::fp_cast<calc_t>(in2);
    if constexpr (protect && core::detail::binary_float<calc_t>) {
        if (!std::is_constant_evaluated()) {
            if (core::detail::tiny_ratio_possible(x, y)) {
                core::detail::store_result(out, core::detail::tiny_ratio(x, y));
                return;
            }
            if (core::detail::subnormal(y)) {
                out = mdtensor::detail::divide_quotient(
                    core::detail::scale_up_64(x), core::detail::scale_up_64(y));
                return;
            }
            if (core::detail::subnormal(x)) {
                out = core::detail::scale_down_64(core::detail::scale_up_64(x) /
                                                  y);
                return;
            }
        }
    }
    out = mdtensor::detail::divide_quotient(x, y);
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
divide(P, const core::arithmetic_tensor_c auto &in1,
       const core::arithmetic_tensor_c auto &in2,
       out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t =
        core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend,
                                           core::AliasMode::AUTO,
                                           core::detail::arithmetic_threshold>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::divide_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto divide(const core::arithmetic_tensor_c auto &in1,
                                    const core::arithmetic_tensor_c auto &in2,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::divide<dtype>(exec::default_policy, in1, in2,
                                   std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto divide_assign = compound_assignment(
    [](auto &...args) { return mdtensor::divide(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator/(const in1_t &in1, const in2_t &in2) {
    return mdtensor::divide(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires(core::floating_md_c<in1_t> &&
             detail::compound_assignable_c<in1_t, in2_t>)
constexpr in1_t &operator/=(in1_t &in1, const in2_t &in2) {
    return detail::divide_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator/=(v, r); }
constexpr auto operator/=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::divide_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
