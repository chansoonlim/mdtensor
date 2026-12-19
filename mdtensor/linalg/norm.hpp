/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../math/multiply.hpp"
#include "../math/sqrt.hpp"
#include "../math/sum.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::arithmetic_c calc_t>
[[nodiscard]] constexpr auto norm_ufunc_native(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using index_t = typename decltype(in_mds)::index_type;

    calc_t sum = 0;

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        const auto x = static_cast<calc_t>(in_mds(i));
        sum += x * x;
    }

    return sqrt(sum);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(auto &&in,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    // Promote integers before squaring, including on the SIMD path.
    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<1>{},
        core::extents<std::uint8_t>{}, in_mds);

    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    if constexpr (backend == core::Backend::SIMD) {
        static_cast<void>(sum<calc_t, false, backend, policy>(
            multiply<calc_t, backend, policy>(in_mds, in_mds),
            std::integer_sequence<int, -1>{}, out_md));
        static_cast<void>(sqrt<calc_t, backend, policy>(out_md, out_md));

    } else {
        core::batch<backend, policy>(
            [](auto &&in, auto &&out) {
                out = ufunc::norm_ufunc_native<calc_t>(
                    std::forward<decltype(in)>(in));
            },
            std::index_sequence<1, 0>{},
            std::integer_sequence<bool, true, false>{}, in_mds, out_md);
    }

    return out_md;
}

} // namespace mdtensor::linalg
