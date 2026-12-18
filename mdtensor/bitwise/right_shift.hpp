/**
 * @file
 * @brief Bit-wise right shift utilities for mdtensor.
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

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
right_shift_ufunc(const core::integral_c auto &in1,
                  const core::integral_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using bits_t = std::make_unsigned_t<calc_t>;
    constexpr int width = std::numeric_limits<bits_t>::digits;

    const auto value = static_cast<calc_t>(in1);

    if (core::cmp_less(in2, 0) || core::cmp_greater_equal(in2, width)) {
        out = static_cast<calc_t>(core::cmp_less(value, 0) ? -1 : 0);
        return;
    }

    out = static_cast<calc_t>(value >> in2);
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
right_shift(const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
        core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    const auto in1_mds = core::ufunc_input(in1);
    const auto in2_mds = core::ufunc_input(in2);
    const auto where_mds = core::ufunc_input(where);

    using calc_t =
        core::shift_calc_type_t<decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds, where_mds, out);

    core::elementwise_batch<backend, core::alias_mode_v<out_t, mode>, true>(
        [](auto &&...elems) { ufunc::right_shift_ufunc<calc_t>(elems...); },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::integral_tensor_c in1_t, core::integral_tensor_c in2_t>
    requires((core::integral_md_c<in1_t> || core::integral_md_c<in2_t>) &&
             core::integral_c<core::calc_type_t<void, in1_t, in2_t>>)
[[nodiscard]] constexpr auto operator>>(const in1_t &in1, const in2_t &in2) {
    return mdtensor::right_shift(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires core::ufunc_assignable_c<in1_t,
                                      core::shift_calc_type_t<in1_t, in2_t>>
constexpr in1_t &operator>>=(in1_t &in1, const in2_t &in2) {
    static_cast<void>(mdtensor::right_shift(in1, in2, in1));
    return in1;
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator>>=(v, r); }
constexpr auto operator>>=(const alias_output<Mode, View> &out,
                           const Rhs &rhs) {
    return mdtensor::right_shift(out.view, rhs, out);
}

} // namespace core
} // namespace mdtensor
