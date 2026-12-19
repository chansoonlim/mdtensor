/**
 * @file
 * @brief Element-wise addition utilities for mdtensor.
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

template <core::arithmetic_c calc_t>
constexpr void
add_ufunc(const core::arithmetic_c auto &in1,
          const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    const auto in1_casted = static_cast<calc_t>(in1);
    const auto in2_casted = static_cast<calc_t>(in2);

    if constexpr (core::bool_c<calc_t>) {
        out = in1_casted || in2_casted;

    } else if constexpr (core::integral_c<calc_t>) {
        using sum_t = std::make_unsigned_t<decltype(in1_casted + in2_casted)>;

        out = static_cast<calc_t>(static_cast<sum_t>(in1_casted) +
                                  static_cast<sum_t>(in2_casted));

    } else {
        out = static_cast<calc_t>(in1_casted + in2_casted);
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires (std::is_void_v<dtype> ||
              (core::same_kind_cast_c<core::calc_type_t<void, decltype(in1)>,
                                      dtype> &&
               core::same_kind_cast_c<core::calc_type_t<void, decltype(in2)>,
                                      dtype>)) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    const auto in1_mds = core::ufunc_input(in1);
    const auto in2_mds = core::ufunc_input(in2);
    const auto where_mds = core::ufunc_input(where);

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::add_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(core::arithmetic_md_c<in1_t> || core::arithmetic_md_c<in2_t>)
[[nodiscard]] constexpr auto operator+(const in1_t &in1, const in2_t &in2) {
    return mdtensor::add(in1, in2);
}

template <core::arithmetic_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires core::ufunc_assignable_c<in1_t,
                                      core::calc_type_t<void, in1_t, in2_t>>
constexpr in1_t &operator+=(in1_t &in1, const in2_t &in2) {
    static_cast<void>(mdtensor::add(in1, in2, in1));
    return in1;
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator+=(v, r); }
constexpr auto operator+=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return mdtensor::add(out.view, rhs, out);
}

} // namespace core
} // namespace mdtensor
