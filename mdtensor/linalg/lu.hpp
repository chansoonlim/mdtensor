/**
 * @file
 * @brief LU decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "../creation/arange.hpp"
#include "../creation/copy.hpp"
#include "../creation/empty.hpp"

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
    auto in_copy = mdtensor::copy<calc_t>(in_mds);
    auto row_order = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});
    for (index_t i = 0; i < m; i++) {
        row_order(i) = i;
    }

    detail::factor_lu(in_copy, row_order);

    // Generate P
    for (index_t i = 0; i < m; i++) {
        p_indices_mds(row_order(i)) =
            static_cast<typename p_indices_mds_t::value_type>(i);
    }

    // Generate L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            if (i > j) {
                using out_t = typename decltype(l_mds)::value_type;
                l_mds(i, j) = core::detail::fp_cast<out_t>(in_copy(i, j));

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
                using out_t = typename decltype(u_mds)::value_type;
                u_mds(i, j) = core::detail::fp_cast<out_t>(in_copy(i, j));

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

    auto p_indices = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});

    ufunc::lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l_mds, u_mds);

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

    auto p_indices = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});
    auto l = mdtensor::empty<value_t>(core::extents<index_t, m_s, k_s>{m, k});

    ufunc::lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l, u_mds);

    // Apply the permutation to L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            pl_mds(i, j) = l(p_indices(i), j);
        }
    }
}

} // namespace ufunc

namespace detail {

template <class View> struct lu_sizes {
    static constexpr auto m = View::static_extent(View::rank() - 2);
    static constexpr auto n = View::static_extent(View::rank() - 1);
    static constexpr auto k = m == dyn || n == dyn ? dyn : std::min(m, n);
};

template <class... Out>
[[nodiscard]] consteval bool lu_tags_compatible() {
    constexpr auto has = [](core::AliasMode mode) {
        return ((core::alias_output_c<Out> &&
                 core::alias_mode_v<Out> == mode) || ...);
    };
    return !(has(core::AliasMode::NO_ALIAS) &&
             has(core::AliasMode::ALWAYS_COPY));
}

template <class Tuple, std::size_t I>
using lu_element_t = decltype(std::get<I>(std::declval<Tuple>()));

// A dynamic input dimension can be fixed by any supplied factor. Unify
// those dimensions across the tuple before checking k = min(m, n).
template <class Out>
constexpr std::size_t lu_axis(std::size_t axis) {
    if constexpr (core::nullopt_t_c<Out>)
        return core::dyn;
    else
        return core::output_view_t<Out>::static_extent(axis);
}

template <class View, bool Indices, class P, class L, class U>
[[nodiscard]] consteval bool lu_factors_match() {
    const auto match = [](std::size_t &known, std::size_t axis) {
        if (known == core::dyn)
            known = axis;
        return axis == core::dyn || known == axis;
    };
    constexpr auto row = View::rank() - 2;
    for (std::size_t i = 0; i < row; ++i) {
        auto dim = View::static_extent(i);
        if (!match(dim, lu_axis<P>(i)) || !match(dim, lu_axis<L>(i)) ||
            !match(dim, lu_axis<U>(i)))
            return false;
    }
    auto m = lu_sizes<View>::m;
    auto n = lu_sizes<View>::n;
    auto k = lu_axis<L>(row + 1);
    if (!match(m, lu_axis<P>(row)) ||
        (!Indices && !match(m, lu_axis<P>(row + 1))) ||
        !match(m, lu_axis<L>(row)) || !match(n, lu_axis<U>(row + 1)) ||
        !match(k, lu_axis<U>(row)))
        return false;
    if (k != core::dyn && (k > m || k > n ||
                           (m != core::dyn && n != core::dyn &&
                            k != std::min(m, n))))
        return false;
    return lu_tags_compatible<P, L, U>();
}

// Inspect each element in its original value category. A temporary tuple
// of references or tagged views is valid, a tuple of temporary owners is not.
template <bool Permute, bool Indices, class D, class View, class Tuple>
[[nodiscard]] consteval bool lu_outputs_match() {
    using tuple_t = std::remove_cvref_t<Tuple>;
    if constexpr (core::nullopt_t_c<Tuple>) {
        return true;
    } else if constexpr (!requires { std::tuple_size<tuple_t>::value; }) {
        return false;
    } else if constexpr (std::tuple_size_v<tuple_t> != (Permute ? 2 : 3)) {
        return false;
    } else if constexpr (!requires { std::get<0>(std::declval<Tuple>()); }) {
        return false;
    } else {
        using calc_t = factorization_type_t<D, View>;
        using sizes = lu_sizes<View>;
        using index_t = typename View::index_type;
        using batch = core::slice_extents_from_left_t<
            View::rank() - 2, typename View::extents_type>;
        using l = core::extents<index_t, sizes::m, sizes::k>;
        using u = core::extents<index_t, sizes::k, sizes::n>;
        using L = lu_element_t<Tuple, Permute ? 0 : 1>;
        using U = lu_element_t<Tuple, Permute ? 1 : 2>;
        using lower = decltype(core::compose_extents(batch{}, l{}));
        using upper = decltype(core::compose_extents(batch{}, u{}));
        if constexpr (!factor_output_c<L, calc_t, lower> ||
                      !factor_output_c<U, calc_t, upper>) {
            return false;
        } else if constexpr (Permute) {
            return lu_factors_match<View, false, std::nullopt_t, L, U>();
        } else {
            using P = lu_element_t<Tuple, 0>;
            using p = std::conditional_t<
                Indices, core::extents<index_t, sizes::m>,
                core::extents<index_t, sizes::m, sizes::m>>;
            using shape = decltype(core::compose_extents(batch{}, p{}));
            if constexpr (!factor_output_c<P, bool, shape>) {
                return false;
            } else {
                if constexpr (Indices && !core::nullopt_t_c<P>) {
                    using value_t = typename core::output_view_t<P>::value_type;
                    if constexpr (core::bool_c<value_t>)
                        return false;
                }
                return lu_factors_match<View, Indices, P, L, U>();
            }
        }
    }
}

template <bool Permute, bool Indices, class D, class In, class Tuple>
concept lu_call_c =
    !(Permute && Indices) && core::ufunc_dtype_c<D> &&
    factor_input_c<In> &&
    core::arithmetic_md_c<decltype(core::to_mdspan(std::declval<In>()))> &&
    (decltype(core::to_mdspan(std::declval<In>()))::rank() >= 2) &&
    lu_outputs_match<Permute, Indices, D,
                     decltype(core::to_mdspan(std::declval<In>())), Tuple>();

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

// Snapshot the source for any always_copy request. Skip overlap checks
// only when every supplied destination promises to be disjoint. A fresh
// slot has no prior storage and contributes NO_ALIAS to this decision.
template <class Input>
[[nodiscard]] constexpr auto lu_outputs(auto &&outputs) {
    if constexpr (core::nullopt_t_c<decltype(outputs)>) {
        constexpr auto policy = core::alias_mode_v<std::nullopt_t>;
        return std::pair{std::integral_constant<core::AliasMode, policy>{},
                         std::nullopt};

    } else {
        return std::apply(
            []<typename... Out>(Out &&...out) {
                // A disjoint destination cannot waive checked input
                // conversions. Finish those before any batch writes.
                using enum core::AliasMode;
                constexpr auto mode = [] {
                    if constexpr (((core::alias_mode_v<Out> == NO_ALIAS) && ...))
                        return NO_ALIAS;
                    else if constexpr (((core::alias_mode_v<Out> ==
                                         ALWAYS_COPY) || ...))
                        return ALWAYS_COPY;
                    else
                        return AUTO;
                }();
                constexpr auto policy =
                    core::detail::checked_input_policy<mode, false, Input>;
                return std::pair{
                    std::integral_constant<core::AliasMode, policy>{},
                    std::tuple{lu_output(std::forward<Out>(out))...}};
            },
            std::forward<decltype(outputs)>(outputs));
    }
}

} // namespace detail

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(P, auto &&in,
             out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, true, dtype, decltype(in),
                               out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [p_indices_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s>{m}, core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<P::backend, decltype(policy)::value>(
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

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, true, dtype, decltype(in),
                               out_tuple_t>
{
    return mdtensor::linalg::lu_p_indices<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(P, auto &&in,
        out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, false, dtype, decltype(in),
                               out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [p_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s, m_s>{m, m},
        core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<P::backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_full_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds, p_md,
        l_md, u_md);

    return std::tuple{std::move(p_md), std::move(l_md), std::move(u_md)};
}

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, false, dtype, decltype(in),
                               out_tuple_t>
{
    return mdtensor::linalg::lu_full<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(P, auto &&in,
             out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<true, false, dtype, decltype(in),
                               out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [pl_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        outputs, std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<P::backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_permute_l_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2>{},
        std::integer_sequence<bool, true, false, false>{}, in_mds, pl_md, u_md);

    return std::tuple{std::move(pl_md), std::move(u_md)};
}

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<true, false, dtype, decltype(in),
                               out_tuple_t>
{
    return mdtensor::linalg::lu_permute_l<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(P exec, auto &&in,
   out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<permute_l, p_indices, dtype, decltype(in),
                               out_tuple_t>
{
    if constexpr (permute_l) {
        return mdtensor::linalg::lu_permute_l<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else if constexpr (p_indices) {
        return mdtensor::linalg::lu_p_indices<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else {
        return mdtensor::linalg::lu_full<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));
    }
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<permute_l, p_indices, dtype, decltype(in),
                               out_tuple_t>
{
    return mdtensor::linalg::lu<permute_l, p_indices, dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

} // namespace mdtensor::linalg
