/**
 * @file
 * @brief Element-wise division utilities for mdtensor.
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

template <core::floating_c calc_t>
constexpr void
divide_ufunc(const core::arithmetic_c auto &in1,
             const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
             const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = static_cast<calc_t>(in1) / static_cast<calc_t>(in2);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
    requires(std::is_void_v<dtype> || core::floating_c<dtype>)
[[nodiscard]] constexpr auto divide(const core::arithmetic_tensor_c auto &in1,
                                    const core::arithmetic_tensor_c auto &in2,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt) {
    const auto in1_mds = core::ufunc_input(in1);
    const auto in2_mds = core::ufunc_input(in2);
    const auto where_mds = core::ufunc_input(where);

    using common_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;
    using calc_t =
        std::conditional_t<core::integral_c<common_t>, double, common_t>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::divide_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(core::arithmetic_md_c<in1_t> || core::arithmetic_md_c<in2_t>)
[[nodiscard]] constexpr auto operator/(const in1_t &in1, const in2_t &in2) {
    return mdtensor::divide(in1, in2);
}

template <core::floating_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires core::ufunc_assignable_c<in1_t,
                                      core::calc_type_t<void, in1_t, in2_t>>
constexpr in1_t &operator/=(in1_t &in1, const in2_t &in2) {
    static_cast<void>(mdtensor::divide(in1, in2, in1));
    return in1;
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator/=(v, r); }
constexpr auto operator/=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return mdtensor::divide(out.view, rhs, out);
}

} // namespace core
} // namespace mdtensor
