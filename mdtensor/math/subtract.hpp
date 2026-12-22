/**
 * @file
 * @brief Element-wise subtraction utilities for mdtensor.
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

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t, bool protect = true>
    requires(!core::bool_c<calc_t>)
constexpr void
subtract_ufunc(const core::arithmetic_c auto &in1,
               const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    if constexpr (core::integral_c<calc_t>) {
        using diff_t = std::make_unsigned_t<decltype(in1_casted - in2_casted)>;

        out = static_cast<calc_t>(static_cast<diff_t>(in1_casted) -
                                  static_cast<diff_t>(in2_casted));

    } else if constexpr (!protect) {
        out = in1_casted - in2_casted;
    } else {
        core::detail::store_result(
            out, core::detail::fp_sum(in1_casted, -in2_casted));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
subtract(P, const core::arithmetic_tensor_c auto &in1,
         const core::arithmetic_tensor_c auto &in2,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             (!core::bool_c<
                 core::calc_type_t<dtype, decltype(in1), decltype(in2)>>) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend,
                                           core::AliasMode::AUTO,
                                           core::detail::arithmetic_threshold>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::subtract_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto subtract(const core::arithmetic_tensor_c auto &in1,
                                      const core::arithmetic_tensor_c auto &in2,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             (!core::bool_c<
                 core::calc_type_t<dtype, decltype(in1), decltype(in2)>>) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::subtract<dtype>(exec::default_policy, in1, in2,
                                     std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto subtract_assign = compound_assignment(
    [](auto &...args) { return mdtensor::subtract(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires(detail::binary_operands_c<in1_t, in2_t> &&
             !core::bool_c<core::calc_type_t<void, in1_t, in2_t>>)
[[nodiscard]] constexpr auto operator-(const in1_t &in1, const in2_t &in2) {
    return mdtensor::subtract(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires(detail::compound_assignable_c<in1_t, in2_t> &&
             !core::bool_c<core::calc_type_t<void, in1_t, in2_t>>)
constexpr in1_t &operator-=(in1_t &in1, const in2_t &in2) {
    return detail::subtract_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator-=(v, r); }
constexpr auto operator-=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::subtract_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
