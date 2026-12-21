/**
 * @file
 * @brief Bit-wise OR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
bitwise_or_ufunc(const core::integral_c auto &in1,
                 const core::integral_c auto &in2, core::arithmetic_c auto &out,
                 const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::bit_or<calc_t>{}(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto bitwise_or(P,
                                        const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<void, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::bitwise_or_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto bitwise_or(const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    return mdtensor::bitwise_or(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto bitwise_or_assign = compound_assignment(
    [](auto &...args) { return mdtensor::bitwise_or(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator|(const in1_t &in1, const in2_t &in2) {
    return mdtensor::bitwise_or(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator|=(in1_t &in1, const in2_t &in2) {
    return detail::bitwise_or_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator|=(v, r); }
constexpr auto operator|=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::bitwise_or_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
