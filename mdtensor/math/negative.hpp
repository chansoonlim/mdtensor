/**
 * @file
 * @brief Element-wise negation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "../creation/empty_like.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
negative_ufunc(core::arithmetic_c auto &&in, core::arithmetic_c auto &&out,
               core::arithmetic_or_nullopt_t_c auto &&where) noexcept {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    out = -static_cast<calc_t>(in);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto negative(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::negative_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

namespace operators {

template <typename in_t>
    requires(core::tensor_c<in_t>)
[[nodiscard]] constexpr auto operator-(in_t &&in) {
    return negative(std::forward<in_t>(in));
}

} // namespace operators
} // namespace mdtensor
