/**
 * @file
 * @brief Identity matrix (eye) creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include "detail/arguments.hpp"
#include "empty.hpp"

namespace mdtensor {
namespace detail {

template <typename T>
inline constexpr bool is_eye_offset_v = core::integral_c<T>;

template <core::integral_c T, T K>
inline constexpr bool is_eye_offset_v<std::integral_constant<T, K>> = true;

template <typename T>
concept eye_offset_c = is_eye_offset_v<std::remove_cvref_t<T>>;

template <typename Shape>
concept eye_shape_c =
    (core::integral_c<Shape> && !core::bool_c<Shape>) ||
    (core::extents_c<Shape> && std::remove_cvref_t<Shape>::rank() >= 2);

} // namespace detail
namespace ufunc {

constexpr void eye_ufunc(auto &&out, core::integral_c auto k) {
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(out_mds)::index_type;

    // Take the magnitude in unsigned arithmetic, even for INT64_MIN.
    const bool lower = core::cmp_less(k, 0);
    const auto bits = static_cast<std::uintmax_t>(k);
    const auto offset = lower ? std::uintmax_t{0} - bits : bits;
    for (index_t i = 0; i < out_mds.extent(0); i++) {
        for (index_t j = 0; j < out_mds.extent(1); j++) {
            const bool on_diagonal =
                lower ? i >= j && core::cmp_equal(i - j, offset)
                      : j >= i && core::cmp_equal(j - i, offset);
            out_mds(i, j) = on_diagonal ? 1 : 0;
        }
    }
}

} // namespace ufunc

template <core::arithmetic value_t = std::int8_t, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_shape_c Shape, detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(P policy, Shape &&shape, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    using shape_t = std::remove_cvref_t<Shape>;

    if constexpr (core::extents_c<shape_t>) {
        const auto exts = core::to_extents(std::forward<Shape>(shape));

        auto out_md = core::resolve_output<value_t>(
            core::forward_output<out_t>(out), exts);

        // A nonempty batch can still contain matrices with no columns.
        // Skip the row loop only after validating the supplied shape.
        if (out_md.size() == 0)
            return out_md;

        // Unary + unwraps a standard integer constant without narrowing.
        const auto offset = +k;
        core::batch<P::backend>(
            [&](auto &&...elems) {
                ufunc::eye_ufunc(std::forward<decltype(elems)>(elems)...,
                                 offset);
            },
            std::index_sequence<2>{}, std::integer_sequence<bool, false>{},
            out_md);

        return out_md;

    } else {
        // Only the inferred square may widen the caller's index type.
        const auto side = core::to_extents(shape);
        return mdtensor::eye<value_t>(policy, core::compose_extents(side, side),
                                      k, std::forward<out_t>(out));
    }
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          core::policy_c P, detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(P policy, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<value_t>(policy, core::extents<std::size_t, N, N>{}, k,
                                  std::forward<out_t>(out));
}

template <core::arithmetic value_t = std::int8_t,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_shape_c Shape, detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(Shape &&shape, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<value_t>(exec::default_policy,
                                  std::forward<Shape>(shape), k,
                                  std::forward<out_t>(out));
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<N, value_t>(exec::default_policy, k,
                                     std::forward<out_t>(out));
}

} // namespace mdtensor
