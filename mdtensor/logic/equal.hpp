/**
 * @file
 * @brief Element-wise equality utilities for mdtensor.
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

constexpr void equal_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    using in1_t = std::remove_cvref_t<decltype(in1)>;
    using in2_t = std::remove_cvref_t<decltype(in2)>;

    if constexpr (std::is_integral_v<in1_t> && std::is_integral_v<in2_t> &&
                  !std::is_same_v<in1_t, bool> &&
                  !std::is_same_v<in2_t, bool> &&
                  (std::is_signed_v<in1_t> != std::is_signed_v<in2_t>) &&
                  requires {
                      typename std::enable_if_t<
                          std::is_same_v<in1_t, signed char> ||
                          std::is_same_v<in1_t, unsigned char> ||
                          std::is_same_v<in1_t, short> ||
                          std::is_same_v<in1_t, unsigned short> ||
                          std::is_same_v<in1_t, int> ||
                          std::is_same_v<in1_t, unsigned int> ||
                          std::is_same_v<in1_t, long> ||
                          std::is_same_v<in1_t, unsigned long> ||
                          std::is_same_v<in1_t, long long> ||
                          std::is_same_v<in1_t, unsigned long long>>;
                      typename std::enable_if_t<
                          std::is_same_v<in2_t, signed char> ||
                          std::is_same_v<in2_t, unsigned char> ||
                          std::is_same_v<in2_t, short> ||
                          std::is_same_v<in2_t, unsigned short> ||
                          std::is_same_v<in2_t, int> ||
                          std::is_same_v<in2_t, unsigned int> ||
                          std::is_same_v<in2_t, long> ||
                          std::is_same_v<in2_t, unsigned long> ||
                          std::is_same_v<in2_t, long long> ||
                          std::is_same_v<in2_t, unsigned long long>>;
                  }) {
        out = std::cmp_equal(in1, in2);

    } else {
        out = (in1 == in2);
    }
}

} // namespace ufunc

template <core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(auto &&in1, auto &&in2,
                                   out_t &&out = out_t{std::nullopt},
                                   where_t &&where = where_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    auto out_md = core::resolve_broadcasted_output<bool>(
        std::forward<decltype(out)>(out), core::extents<std::uint8_t>{},
        in1_mds, in2_mds);

    core::batch<backend>(
        [](auto &&...elems) {
            ufunc::equal_ufunc(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, true, true, false, true>{}, in1_mds,
        in2_mds, out_md, std::forward<decltype(where)>(where));

    return out_md;
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires(core::tensor_c<in1_t> || core::tensor_c<in2_t>)
[[nodiscard]] constexpr auto operator==(in1_t &&in1, in2_t &&in2) {
    return equal(std::forward<in1_t>(in1), std::forward<in2_t>(in2));
}

} // namespace operators
} // namespace mdtensor
