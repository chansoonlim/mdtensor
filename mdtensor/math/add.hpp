/**
 * @file
 * @brief Element-wise addition utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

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

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt) {
    const auto in1_mds = core::to_const_mdspan(in1);
    const auto in2_mds = core::to_const_mdspan(in2);
    const auto where_mds = core::to_const_mdspan(where);

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<out_t>(out), core::extents<std::uint8_t>{}, in1_mds,
        in2_mds, where_mds, out);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::add_ufunc<calc_t>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, where_mds);

    return out_md;
}

namespace operators {

template <core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(core::arithmetic_md_c<in1_t> || core::arithmetic_md_c<in2_t>)
[[nodiscard]] constexpr auto operator+(const in1_t &in1, const in2_t &in2) {
    return add(in1, in2);
}

template <core::arithmetic_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(!std::is_const_v<in1_t> &&
             !std::is_const_v<typename in1_t::element_type>)
constexpr in1_t &operator+=(in1_t &in1, const in2_t &in2) {
    static_cast<void>(add(in1, in2, in1));
    return in1;
}

} // namespace operators
} // namespace mdtensor
