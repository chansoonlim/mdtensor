/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <bool upper, core::floating_c calc_t>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto src = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto dst = core::to_output_mdspan(std::forward<decltype(out)>(out));

    // Early rounding of a factor can reverse the sign of a later pivot,
    // even when that pivot is well outside its local rounding tolerance.
    constexpr bool widen = std::same_as<calc_t, float>;
    using work_t = std::conditional_t<widen, double, calc_t>;
    using output_t = typename decltype(dst)::value_type;
    using index_t = typename decltype(src)::index_type;
    const index_t n = src.extent(0);

    // Traverse either triangle as a lower factor.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    // For float32, the double workspace has enough exponent range for
    // LDL^T. Delay L*sqrt(D) to keep rounded roots out of later pivots.
    // Without a wider work type, retain Cholesky directly to avoid
    // overflowing a unit-lower multiplier on badly scaled inputs.
    const auto factor = [&](const auto &work) {
        for (index_t i = 0; i < n; ++i) {
            for (index_t j = 0; j <= i; ++j) {
                work_t sum = 0;
                for (index_t k = 0; k < j; ++k) {
                    work_t left = work(i, k);
                    if constexpr (widen) {
                        left *= static_cast<work_t>(work(k, k));
                    }
                    sum += left * static_cast<work_t>(work(j, k));
                }

                // Preserve explicit input rounding before widening.
                const work_t aij = static_cast<calc_t>(entry(src, i, j));
                const work_t value = aij - sum;
                if (i != j) {
                    work(i, j) = value / static_cast<work_t>(work(j, j));
                    continue;
                }
                if (!(value > 0 && aij <= std::numeric_limits<calc_t>::max())) {
                    return false;
                }
                if constexpr (widen) {
                    // Reject a sign still unresolved in double precision.
                    constexpr auto eps = std::numeric_limits<work_t>::epsilon();
                    const work_t error = (2 * (i + 1) * eps) * aij;
                    if (i && value <= error) {
                        return false;
                    }
                    work(i, i) = value;
                } else {
                    work(i, i) = sqrt(value);
                }
            }
        }

        // Round only the final factor, even for a wider supplied output.
        for (index_t j = 0; j < n; ++j) {
            if constexpr (widen) {
                const auto scale = sqrt(static_cast<work_t>(work(j, j)));
                entry(dst, j, j) = static_cast<calc_t>(scale);
                for (index_t i = j + 1; i < n; ++i) {
                    const work_t value = static_cast<work_t>(work(i, j)) * scale;
                    entry(dst, i, j) = static_cast<calc_t>(value);
                }
            }
            for (index_t i = j + 1; i < n; ++i) {
                entry(dst, j, i) = 0;
            }
        }
        return true;
    };

    if constexpr (widen && std::same_as<output_t, float>) {
        // Only a narrow destination needs separate storage. Pack one
        // triangle and retain static allocation for known dimensions.
        constexpr auto offset = [](std::size_t i) {
            return i % 2 ? i * (i / 2 + 1) : (i / 2) * (i + 1);
        };
        constexpr auto dim = decltype(src)::static_extent(0);
        constexpr auto count = dim == core::dyn ? core::dyn : offset(dim);
        auto tmp = core::make_tensor<work_t>(
            core::extents<std::size_t, count>{offset(n)});
        return factor([&](index_t i, index_t j) -> work_t & {
            return tmp(offset(i) + j);
        });
    } else {
        return factor([&](index_t i, index_t j) -> output_t & {
            return entry(dst, i, j);
        });
    }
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
