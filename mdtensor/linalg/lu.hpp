/**
 * @file
 * @brief LU decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <stdexcept>

#include "../creation/arange.hpp"
#include "../creation/copy.hpp"
#include "../creation/empty.hpp"
#include "../math/absolute.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void lu_p_indices_ufunc(auto &&in, auto &&p_indices, auto &&l,
                                  auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_indices_mds =
        core::to_output_mdspan(std::forward<decltype(p_indices)>(p_indices));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using p_indices_mds_t = decltype(p_indices_mds);

    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    assert(p_indices_mds.extent(0) == m);
    assert(l_mds.extent(0) == m);
    assert(l_mds.extent(1) == k);
    assert(u_mds.extent(0) == k);
    assert(u_mds.extent(1) == n);

    // initialize
    auto in_copy = copy<calc_t>(in_mds);
    auto row_order = empty<index_t>(core::extents<index_t, m_s>{m});
    for (index_t i = 0; i < m; i++) {
        row_order(i) = i;
    }

    // Compute LU decomposition with partial pivoting
    for (index_t i = 0; i < k; i++) {
        // find maximum element in the current column
        index_t pivot_row = i;
        auto max_abs = absolute(in_copy(i, i));

        for (index_t j = i + 1; j < m; j++) {
            const auto candidate = absolute(in_copy(j, i));
            if (candidate > max_abs) {
                max_abs = candidate;
                pivot_row = j;
            }
        }

        // swap row if necessary
        if (pivot_row != i) {
            for (index_t j = 0; j < n; j++) {
                std::swap(in_copy(i, j), in_copy(pivot_row, j));
            }
            std::swap(row_order(i), row_order(pivot_row));
        }

        if (max_abs == 0) {
            continue;
        }

        // compute the multipliers and update the U matrix
        for (index_t j = i + 1; j < m; j++) {
            in_copy(j, i) /= in_copy(i, i);

            const auto factor = in_copy(j, i);

            for (index_t k = i + 1; k < n; k++) {
                in_copy(j, k) -= factor * in_copy(i, k);
            }
        }
    }

    // Generate P
    for (index_t i = 0; i < m; i++) {
        p_indices_mds(row_order(i)) =
            static_cast<typename p_indices_mds_t::value_type>(i);
    }

    // Generate L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            if (i > j) {
                l_mds(i, j) = in_copy(i, j);

            } else if (i == j) {
                l_mds(i, j) = 1;

            } else {
                l_mds(i, j) = 0;
            }
        }
    }

    // Generate U
    for (index_t i = 0; i < k; i++) {
        for (index_t j = 0; j < n; j++) {
            if (i <= j) {
                u_mds(i, j) = in_copy(i, j);

            } else {
                u_mds(i, j) = 0;
            }
        }
    }
}

template <core::floating_c calc_t>
constexpr void lu_full_ufunc(auto &&in, auto &&p, auto &&l, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_mds = core::to_output_mdspan(std::forward<decltype(p)>(p));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);

    auto p_indices = empty<index_t>(core::extents<index_t, m_s>{m});

    lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l_mds, u_mds);

    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < m; j++) {
            p_mds(i, j) = (j == p_indices(i) ? 1 : 0);
        }
    }
}

template <core::floating_c calc_t>
constexpr void lu_permute_l_ufunc(auto &&in, auto &&pl, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto pl_mds = core::to_output_mdspan(std::forward<decltype(pl)>(pl));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using pl_mds_t = decltype(pl_mds);

    using index_t = typename in_mds_t::index_type;
    using value_t = typename pl_mds_t::value_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);
    constexpr std::size_t n_s = in_mds_t::static_extent(1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    auto p_indices = empty<index_t>(core::extents<index_t, m_s>{m});
    auto l = empty<value_t>(core::extents<index_t, m_s, k_s>{m, k});

    lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l, u_mds);

    // Apply the permutation to L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            pl_mds(i, j) = l(p_indices(i), j);
        }
    }
}

} // namespace ufunc

namespace detail {

// Preserve the value category of each output so a temporary tuple of
// owning tensors cannot leave dangling views in the result.
template <typename T> [[nodiscard]] constexpr auto lu_output(T &&out) {
    if constexpr (core::nullopt_t_c<T>) {
        return std::nullopt;

    } else {
        return core::to_output_mdspan(core::forward_output<T>(out));
    }
}

// Row numbers are independent of the scalar type used for L and U.
// Retain caller-supplied numeric buffers if every row index fits exactly.
template <typename index_t>
[[nodiscard]] constexpr auto lu_indices(auto &out, const auto &exts,
                                        index_t m) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return core::make_tensor<index_t>(exts);
    } else {
        using value_t = typename std::remove_cvref_t<decltype(out)>::value_type;
        static_assert(!core::bool_c<value_t>,
                      "LU permutation indices require a numeric buffer.");
        using limits = std::numeric_limits<value_t>;
        if constexpr (limits::digits < std::numeric_limits<index_t>::digits) {
            constexpr auto last = [] {
                if constexpr (limits::is_integer) {
                    return static_cast<index_t>(limits::max());
                } else {
                    return index_t{1} << limits::digits;
                }
            }();
            if (m > 0 && m - 1 > last) {
                throw std::invalid_argument(
                    "LU permutation index out of range.");
            }
        }
        return core::resolve_output<value_t>(out, exts);
    }
}

// Resolve P independently of the numerical factors. A permutation matrix
// only stores zeros and ones, while an index vector must hold every row.
template <typename calc_t, core::extents_c p_exts_t>
[[nodiscard]] constexpr auto lu_factors(const auto &outputs, const auto &batch,
                                        const p_exts_t &p, const auto &l,
                                        const auto &u) {
    auto [p_out, l_out, u_out] = [&] {
        if constexpr (core::nullopt_t_c<decltype(outputs)>) {
            return std::tuple{std::nullopt, std::nullopt, std::nullopt};
        } else {
            return outputs;
        }
    }();

    auto perm = [&](auto &dst) {
        const auto exts = core::compose_extents(batch, p);
        if constexpr (p_exts_t::rank() == 1) {
            return lu_indices(dst, exts, p.extent(0));
        } else if constexpr (core::nullopt_t_c<decltype(dst)>) {
            return core::make_tensor<calc_t>(exts);
        } else {
            return core::resolve_output<bool>(dst, exts);
        }
    }(p_out);

    return std::tuple{
        std::move(perm),
        core::resolve_output<calc_t>(l_out, core::compose_extents(batch, l)),
        core::resolve_output<calc_t>(u_out, core::compose_extents(batch, u))};
}

// A tag on any output applies to the entire factorization.
template <core::AliasMode Mode>
[[nodiscard]] constexpr auto lu_outputs(auto &&outputs) {
    if constexpr (core::nullopt_t_c<decltype(outputs)>) {
        constexpr auto policy = core::alias_mode_v<std::nullopt_t, Mode>;
        return std::pair{std::integral_constant<core::AliasMode, policy>{},
                         std::nullopt};

    } else {
        return std::apply(
            []<typename... Out>(Out &&...out) {
                constexpr auto policy =
                    core::combined_alias_mode_v<Mode, Out...>;
                return std::pair{
                    std::integral_constant<core::AliasMode, policy>{},
                    std::tuple{lu_output(std::forward<Out>(out))...}};
            },
            std::forward<decltype(outputs)>(outputs));
    }
}

} // namespace detail

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<mode>(std::forward<out_tuple_t>(out_tuple));
    auto [p_indices_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s>{m}, core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_p_indices_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds,
        p_indices_md, l_md, u_md);

    return std::tuple{std::move(p_indices_md), std::move(l_md),
                      std::move(u_md)};
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<mode>(std::forward<out_tuple_t>(out_tuple));
    auto [p_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s, m_s>{m, m},
        core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_full_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds, p_md,
        l_md, u_md);

    return std::tuple{std::move(p_md), std::move(l_md), std::move(u_md)};
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr std::size_t m_s = in_mds_t::static_extent(rank - 2);
    constexpr std::size_t n_s = in_mds_t::static_extent(rank - 1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<mode>(std::forward<out_tuple_t>(out_tuple));
    auto [pl_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        outputs, std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_permute_l_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2>{},
        std::integer_sequence<bool, true, false, false>{}, in_mds, pl_md, u_md);

    return std::tuple{std::move(pl_md), std::move(u_md)};
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt}) {
    static_assert(!(permute_l && p_indices),
                  "lu cannot return both permuted L and P indices.");

    if constexpr (permute_l) {
        return lu_permute_l<dtype, backend, mode>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else if constexpr (p_indices) {
        return lu_p_indices<dtype, backend, mode>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else {
        return lu_full<dtype, backend, mode>(
            std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));
    }
}

} // namespace mdtensor::linalg
