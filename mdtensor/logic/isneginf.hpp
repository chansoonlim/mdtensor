/**
 * @file
 * @brief Element-wise isneginf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../creation/empty_like.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void isneginf_ufunc(core::arithmetic_c auto &&in,
                              core::arithmetic_c auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using in_t = std::remove_cvref_t<decltype(in)>;

    if (std::is_constant_evaluated()) {
        // NOTE: std::isinf is not required to be constexpr in C++20.
        if constexpr (std::numeric_limits<in_t>::has_infinity &&
                      requires(const in_t &value) {
                          {
                              value == -std::numeric_limits<in_t>::infinity()
                          } -> std::convertible_to<bool>;
                      }) {
            out =
                static_cast<bool>(in == -std::numeric_limits<in_t>::infinity());

        } else {
            out = false;
        }

    } else if constexpr (requires {
                             { std::isinf(in) } -> std::convertible_to<bool>;
                         }) {
        out = std::isinf(in) && in < 0;

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isneginf(auto &&in,
                                      out_t &&out = out_t{std::nullopt},
                                      where_t &&where = where_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    auto out_md = core::resolve_output_like<bool>(
        std::forward<decltype(out)>(out), in_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::isneginf_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, false, true>{}, in_mds, out_md,
        std::forward<decltype(where)>(where));

    return out_md;
}

} // namespace mdtensor
