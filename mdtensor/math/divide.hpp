/**
 * @file
 * @brief Element-wise division utilities for mdtensor.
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
divide_ufunc(core::arithmetic_c auto &&in1, core::arithmetic_c auto &&in2,
             core::arithmetic_c auto &&out,
             core::arithmetic_or_nullopt_t_c auto &&where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = static_cast<calc_t>(in1) / static_cast<calc_t>(in2);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto divide(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt},
                                    where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    using common_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;
    using calc_t =
        std::conditional_t<std::is_void_v<dtype> && std::integral<common_t>,
                           double, common_t>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::divide_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires(core::tensor_c<in1_t> || core::tensor_c<in2_t>)
[[nodiscard]] constexpr auto operator/(in1_t &&in1, in2_t &&in2) {
    return divide(std::forward<in1_t>(in1), std::forward<in2_t>(in2));
}

constexpr auto &operator/=(core::tensor_c auto &&in1, auto &&in2) {
    static_cast<void>(divide(std::forward<decltype(in1)>(in1),
                             std::forward<decltype(in2)>(in2),
                             std::forward<decltype(in1)>(in1)));
    return in1;
}

} // namespace operators
} // namespace mdtensor
