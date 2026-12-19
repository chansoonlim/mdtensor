/**
 * @file
 * @brief Linear system solve utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "../creation/empty_like.hpp"
#include "../manipulation/copyto.hpp"

#include "detail/factorization.hpp"
#include "lu.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t>
[[nodiscard]] constexpr bool solve_ufunc(auto &&a, auto &&b, auto &&x) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    const auto x_mds = core::to_output_mdspan(std::forward<decltype(x)>(x));

    // The algorithm updates its output in place. A wider user buffer
    // must not silently change the precision of those intermediate steps.
    if constexpr (!std::same_as<calc_t, typename decltype(x_mds)::value_type>) {
        auto tmp = empty_like<calc_t>(x_mds);

        if (!solve_ufunc<calc_t>(a_mds, b_mds, tmp)) {
            return false;
        }

        copyto<void, core::Backend::NATIVE, core::AliasMode::NO_ALIAS>(x_mds,
                                                                       tmp);

        return true;
    }

    using index_t = typename decltype(a_mds)::index_type;

    const index_t n = a_mds.extent(0);

    // LU decomposition of A
    const auto [p_indices, l, u] = lu_p_indices<calc_t>(a_mds);

    // Check the diagonal once, before substitution for any right-hand side.
    const auto tolerance = detail::pivot_tolerance<calc_t>(a_mds);
    for (index_t idx = 0; idx < n; idx++) {
        if (!detail::usable_pivot(u(idx, idx), tolerance)) {
            return false;
        }
    }

    if constexpr (decltype(b_mds)::rank() == 1) {
        // initialize out
        for (index_t idx = 0; idx < n; idx++) {
            x_mds(p_indices(idx)) = b_mds(idx);
        }

        // forward substitution
        for (index_t idx = 0; idx < n; idx++) {
            for (index_t jdx = 0; jdx < idx; jdx++) {
                x_mds(idx) -= l(idx, jdx) * x_mds(jdx);
            }
        }

        // backward substitution
        for (index_t i = n; i > 0; i--) {
            const index_t idx = i - 1;

            for (index_t jdx = i; jdx < n; jdx++) {
                x_mds(idx) -= u(idx, jdx) * x_mds(jdx);
            }

            x_mds(idx) /= u(idx, idx);
        }

    } else {
        // A small coefficient matrix can have many right-hand sides.
        using rhs_index_t = typename decltype(b_mds)::index_type;
        const rhs_index_t nrhs = b_mds.extent(1);

        for (rhs_index_t rhs = 0; rhs < nrhs; rhs++) {
            // initialize out
            for (index_t idx = 0; idx < n; idx++) {
                x_mds(p_indices(idx), rhs) = b_mds(idx, rhs);
            }

            // forward substitution
            for (index_t idx = 0; idx < n; idx++) {
                for (index_t jdx = 0; jdx < idx; jdx++) {
                    x_mds(idx, rhs) -= l(idx, jdx) * x_mds(jdx, rhs);
                }
            }

            // backward substitution
            for (index_t i = n; i > 0; i--) {
                const index_t idx = i - 1;

                for (index_t jdx = i; jdx < n; jdx++) {
                    x_mds(idx, rhs) -= u(idx, jdx) * x_mds(jdx, rhs);
                }

                x_mds(idx, rhs) /= u(idx, idx);
            }
        }
    }

    return true;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt})
    requires detail::solve_inputs_c<decltype(a), decltype(b)>
{
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    detail::check_square(a_mds, b_mds);

    using calc_t =
        detail::factorization_type_t<dtype, decltype(a_mds), decltype(b_mds)>;

    constexpr auto rhs_rank = detail::rhs_rank_v<decltype(b_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<2, rhs_rank>{},
        core::slice_extents_from_right<rhs_rank>(b_mds.extents()), a_mds,
        b_mds);

    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2, rhs_rank>{}, core::extents<std::uint8_t>{},
        a_mds, b_mds);

    core::batch<backend, core::alias_mode_v<out_t, mode>>(
        [](auto &&a, auto &&b, auto &&o, auto &&valid) {
            valid = ufunc::solve_ufunc<calc_t>(std::forward<decltype(a)>(a),
                                               std::forward<decltype(b)>(b),
                                               std::forward<decltype(o)>(o));
        },
        std::index_sequence<2, rhs_rank, rhs_rank, 0>{},
        std::integer_sequence<bool, true, true, false, false>{}, a_mds, b_mds,
        out_md, core::detail::scratch_output{valid});

    return std::pair{std::move(out_md), std::move(valid)};
}

} // namespace mdtensor::linalg
