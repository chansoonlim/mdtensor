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
#include <optional>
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

    const auto factor = [&](const auto &work) {
        using axis_t = decltype(core::slice_extents_from_left<1>(src.extents()));
        std::optional<core::tensor<work_t, axis_t>> probe;
        index_t first = n; // First column participating in elimination.
        bool sensitive = false;
        for (index_t i = 0; i < n; ++i) {
            if constexpr (widen) {
                // Store the unscaled columns L(:,k)*D(k) below D. In a
                // Schur update, subtract the products before dividing by
                // the pivot. In particular both products in every leading
                // 2x2 minor of float32 data are exact in double. Rounding
                // L(i,k) first can flip the sign of a later pivot.
                for (index_t j = 0; j <= i; ++j) {
                    work(i, j) = static_cast<calc_t>(entry(src, i, j));
                }
                const work_t aii = work(i, i);
                if (!(aii > 0 && aii <= std::numeric_limits<calc_t>::max())) {
                    return false;
                }
                for (index_t k = 0; k < i; ++k) {
                    const work_t x = work(i, k);
                    if (x == 0) {
                        continue;
                    }
                    if (k < first) {
                        first = k;
                    }
                    const work_t d = work(k, k);
                    const work_t inv = 1 / d;
                    for (index_t j = k + 1; j <= i; ++j) {
                        const work_t minor =
                            d * static_cast<work_t>(work(i, j)) -
                            x * static_cast<work_t>(work(j, k));
                        work(i, j) = minor * inv;
                    }
                    // A nonpositive Schur diagonal cannot recover.
                    if (!(work(i, i) > 0)) {
                        return false;
                    }
                }
                constexpr auto eps = std::numeric_limits<work_t>::epsilon();
                const work_t tol = 2 * (i + 1) * eps;
                const work_t pivot = work(i, i);
                if (pivot <= tol * aii) {
                    return false;
                }
                // In later Schur updates a small earlier pivot can amplify
                // roundoff. For a suspect diagonal, solve L^T z = e_i on
                // the first Schur complement and weight its diagonal by
                // z^2. This checks the scale of z^T S z = D(i) without
                // penalizing cancellation already resolved by exact products.
                sensitive = sensitive || pivot * pivot <= tol * aii * aii;
                if (sensitive && i > first && i - first > 2) {
                    if (!probe) {
                        probe.emplace(core::slice_extents_from_left<1>(
                            src.extents()));
                    }
                    auto &z = *probe;
                    work_t bound = aii;
                    for (index_t k = i - 1; k > first; --k) {
                        work_t v = work(i, k);
                        for (index_t j = k + 1; j < i; ++j) {
                            v += z(j) * static_cast<work_t>(work(j, k));
                        }
                        z(k) = -v / static_cast<work_t>(work(k, k));
                        work_t diag = work(k, k);
                        for (index_t j = first + 1; j < k; ++j) {
                            const work_t t = work(k, j);
                            diag += t * t / static_cast<work_t>(work(j, j));
                        }
                        bound += z(k) * z(k) * diag;
                    }
                    if (!(pivot > tol * bound)) {
                        return false;
                    }
                }
            } else {
                // Direct Cholesky avoids products outside the exponent
                // range when no wider workspace is available.
                for (index_t j = 0; j <= i; ++j) {
                    work_t sum = 0;
                    for (index_t k = 0; k < j; ++k) {
                        sum += static_cast<work_t>(work(i, k)) *
                               static_cast<work_t>(work(j, k));
                    }
                    const work_t aij = static_cast<calc_t>(entry(src, i, j));
                    const work_t value = aij - sum;
                    if (i != j) {
                        work(i, j) = value / static_cast<work_t>(work(j, j));
                    } else {
                        if (!(value > 0 &&
                              aij <= std::numeric_limits<calc_t>::max())) {
                            return false;
                        }
                        work(i, i) = sqrt(value);
                    }
                }
            }
        }

        // Round only the final factor, even for a wider supplied output.
        for (index_t j = 0; j < n; ++j) {
            if constexpr (widen) {
                const auto scale = sqrt(static_cast<work_t>(work(j, j)));
                entry(dst, j, j) = static_cast<calc_t>(scale);
                for (index_t i = j + 1; i < n; ++i) {
                    const work_t value = static_cast<work_t>(work(i, j)) / scale;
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
