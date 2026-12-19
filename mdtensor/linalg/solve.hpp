/**
 * @file
 * @brief Linear system solve utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <type_traits>
#include <utility>

#include "../core/base/checked_cast.hpp"
#include "../creation/copy.hpp"

#include "detail/factorization.hpp"
#include "lu.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t>
[[nodiscard]] constexpr bool solve_ufunc(auto &&a, auto &&b, auto &&x) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    const auto x_mds = core::to_output_mdspan(std::forward<decltype(x)>(x));

    // A finite float32 solution may require values outside the float32
    // range during both elimination and substitution. Keep the work type
    // independent of the caller's output buffer.
    using work_t =
        std::conditional_t<std::same_as<calc_t, float>, double, calc_t>;
    using index_t = typename decltype(a_mds)::index_type;
    using rhs_index_t = typename decltype(b_mds)::index_type;
    constexpr bool vector = decltype(b_mds)::rank() == 1;
    const index_t n = a_mds.extent(0);
    const auto nrhs = [&] {
        if constexpr (vector) {
            return rhs_index_t{1};
        } else {
            return b_mds.extent(1);
        }
    }();

    // Explicit solve<float> converts wider operands to float before
    // elimination. Only that narrowing case needs a converted matrix.
    using value_t = typename decltype(a_mds)::value_type;
    if constexpr (!std::same_as<work_t, calc_t> &&
                  std::numeric_limits<value_t>::digits >
                      std::numeric_limits<calc_t>::digits) {
        const auto rounded = copy<calc_t>(a_mds);
        return solve_ufunc<calc_t>(rounded, b_mds, x_mds);
    }

    auto [p_indices, l, u] = lu_p_indices<work_t>(a_mds);

    // Check the diagonal once, before substitution for any right-hand side.
    const auto tolerance = detail::pivot_tolerance<work_t>(a_mds);
    for (index_t i = 0; i < n; ++i) {
        if (!detail::usable_pivot(u(i, i), tolerance)) {
            return false;
        }
    }

    // Forward substitution reads only L(i,j) with j < i. The first row of
    // this local unit-lower factor is never read, so it can hold one column
    // of the permuted RHS in work precision without another allocation.
    for (rhs_index_t rhs = 0; rhs < nrhs; ++rhs) {
        for (index_t i = 0; i < n; ++i) {
            if constexpr (vector) {
                l(0, p_indices(i)) = static_cast<calc_t>(b_mds(i));
            } else {
                l(0, p_indices(i)) = static_cast<calc_t>(b_mds(i, rhs));
            }
        }

        for (index_t i = 0; i < n; ++i) {
            for (index_t j = 0; j < i; ++j) {
                l(0, i) -= l(i, j) * l(0, j);
            }
        }

        for (index_t k = n; k > 0; --k) {
            const index_t i = k - 1;
            for (index_t j = k; j < n; ++j) {
                l(0, i) -= u(i, j) * l(0, j);
            }
            l(0, i) /= u(i, i);

            const auto value = l(0, i);
            constexpr auto limit = std::numeric_limits<calc_t>::max();
            if (!core::is_finite_value(value) || value > limit ||
                value < -limit) {
                return false;
            }
        }

        // Round once to the requested result type, even for a wider out.
        for (index_t i = 0; i < n; ++i) {
            const auto value = static_cast<calc_t>(l(0, i));
            if constexpr (vector) {
                x_mds(i) = value;
            } else {
                x_mds(i, rhs) = value;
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
