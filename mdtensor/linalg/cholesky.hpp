/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "../math/sqrt.hpp"
#include "../util/fill.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <bool upper, core::floating_c calc_t>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(in_mds)::index_type;

    // Traverse the selected triangle as a lower factor without copying it.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    // A wider output is storage only. Reuse each factor in the requested
    // computation type, just as if it were stored in a calc_t matrix.
    const auto factor = [&](index_t i, index_t j) {
        return static_cast<calc_t>(entry(out_mds, i, j));
    };

    fill(out_mds, calc_t{0});
    for (index_t i = 0; i < in_mds.extent(0); i++) {
        for (index_t j = 0; j <= i; j++) {
            calc_t sum = 0;
            for (index_t k = 0; k < j; k++) {
                sum += factor(i, k) * factor(j, k);
            }

            const calc_t value = static_cast<calc_t>(entry(in_mds, i, j)) - sum;
            if (i == j) {
                if (!(value > 0)) {
                    return false;
                }
                entry(out_mds, i, j) = sqrt(value);

            } else {
                entry(out_mds, i, j) = value / factor(j, j);
            }
        }
    }

    return true;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_matrix_c<decltype(in)>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        core::batch<backend, core::alias_mode_v<out_t, mode>>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::cholesky_ufunc<upper_v, calc_t>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            core::detail::scratch_output{valid});
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

} // namespace mdtensor::linalg
