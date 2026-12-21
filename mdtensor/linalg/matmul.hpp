/**
 * @file
 * @brief Matrix-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <limits>
#include <type_traits>

#include "../core/ufunc/parallel_rows.hpp"
#include "detail/contract.hpp"
#include "dot.hpp"
#include "matvec.hpp"
#include "vecmat.hpp"

namespace mdtensor::linalg {
namespace detail {

// Use the same policy for serial rows, parallel rows and batches. With
// ordinary strided views, cache offsets instead of invoking two mappings
// per product. Keep indexing inside the lambdas so empty inputs need no
// pointer arithmetic, including when their handles are null.
template <class Calc, core::Accuracy accuracy, class A, class B, class C>
constexpr void matmul_row(const A &a, const B &b, const C &out,
                          typename C::index_type i) {
    if constexpr (core::detail::direct_view<A> &&
                  core::detail::direct_view<B>) {
        const auto *x = a.data_handle();
        const auto *y = b.data_handle();
        const std::size_t row = std::size_t(i) * a.stride(0);
        const std::size_t sx = a.stride(1), sy = b.stride(0);
        for (typename C::index_type j = 0; j < out.extent(1); ++j) {
            const std::size_t col = std::size_t(j) * b.stride(1);
            out(i, j) = contract<Calc, typename C::value_type, accuracy>(
                a.extent(1), [&](auto k) { return x[row + k * sx]; },
                [&](auto k) { return y[k * sy + col]; });
        }
    } else {
        for (typename C::index_type j = 0; j < out.extent(1); ++j) {
            out(i, j) = contract<Calc, typename C::value_type, accuracy>(
                a.extent(1), [&](auto k) { return product_element(a, i, k); },
                [&](auto k) { return product_element(b, k, j); });
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

// Batches and rows are independent. Keep each inner product ordered.
// Estimate work in scalar products, saturating before multiplication.
template <core::Backend backend, class C>
[[nodiscard]] bool parallel_matmul(std::size_t n, const C &out) {
    if (!n || out.empty() || !out.is_unique())
        return false;
    const auto count = core::extents_size(out.extents());
    const auto cols = static_cast<std::size_t>(out.extent(C::rank() - 1));
    if (count <= cols)
        return false;
    const auto rows =
        C::rank() == 2 ? static_cast<std::size_t>(out.extent(0)) : count / cols;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto work = count > max / n ? max : count * n;
    if constexpr (backend == core::Backend::AUTO) {
        // Team startup can dominate a single 64^3 product. Apply a larger
        // minimum here before the common per-worker and nesting checks.
        return work >= 1048576 &&
               core::detail::select_elementwise_backend(
                   backend, rows, n, work) == core::Backend::OPENMP;
    } else {
        // Keep the existing explicit batch path for small matrices.
        const bool batches = rows > std::size_t(out.extent(C::rank() - 2));
        return (batches || work >= 32768) && !omp_in_parallel() &&
               omp_get_max_threads() > 1;
    }
}

#endif

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void matmul_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        detail::matmul_row<calc_t, accuracy>(in1_mds, in2_mds, out_mds, i);
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(P exec, auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matmul, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    constexpr auto backend = P::backend;
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr bool is_in1_mds_1d = (decltype(in1_mds)::rank() == 1);
    constexpr bool is_in2_mds_1d = (decltype(in2_mds)::rank() == 1);

    if constexpr (is_in1_mds_1d && is_in2_mds_1d) {
        return mdtensor::linalg::dot<dtype>(exec, in1_mds, in2_mds,
                                            std::forward<out_t>(out));

    } else if constexpr (is_in1_mds_1d && !is_in2_mds_1d) {
        return mdtensor::linalg::vecmat<dtype>(exec, in1_mds, in2_mds,
                                               std::forward<out_t>(out));

    } else if constexpr (!is_in1_mds_1d && is_in2_mds_1d) {
        return mdtensor::linalg::matvec<dtype>(exec, in1_mds, in2_mds,
                                               std::forward<out_t>(out));

    } else {
        using calc_t =
            core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

        const auto uin1_exts =
            core::slice_extents_from_right<2>(in1_mds.extents());
        const auto uin2_exts =
            core::slice_extents_from_right<2>(in2_mds.extents());

        core::assert_same_extents(core::slice_extents_from_right<1>(uin1_exts),
                                  core::slice_extents_from_left<1>(uin2_exts));

        const auto uout_exts =
            core::compose_extents(core::slice_extents_from_left<1>(uin1_exts),
                                  core::slice_extents_from_right<1>(uin2_exts));

        auto out_md = core::resolve_broadcasted_output<calc_t>(
            core::forward_output<out_t>(out), std::index_sequence<2, 2>{},
            uout_exts, in1_mds, in2_mds);

        constexpr auto policy = core::alias_mode_v<out_t>;
        constexpr std::index_sequence<2, 2, 2> ranks{};
        const auto product = [](const auto &a, const auto &b, const auto &dst) {
            ufunc::matmul_ufunc_native<calc_t, P::accuracy>(a, b, dst);
        };
#ifdef MDTENSOR_USE_OPENMP
        if constexpr ((backend == core::Backend::AUTO ||
                       backend == core::Backend::OPENMP) &&
                      core::detail::direct_view<decltype(in1_mds)> &&
                      core::detail::direct_view<decltype(in2_mds)> &&
                      core::detail::direct_view<decltype(core::to_mdspan(
                          out_md))>) {
            if (!std::is_constant_evaluated() &&
                detail::parallel_matmul<backend>(uin1_exts.extent(1),
                                                 core::to_mdspan(out_md))) {
                // Use the full output rank before reference capture. Stage
                // aliases before partitioning independent batches and rows.
                using result_type = std::remove_cvref_t<decltype(out_md)>;
                const auto split =
                    [&]<std::size_t Axes>(std::size_t begin, std::size_t end,
                                          const auto &a, const auto &b,
                                          const auto &dst) {
                        if constexpr (Axes > 1) {
                            core::detail::batch_range<Axes - 1>(product, begin,
                                                                end, a, b, dst);
                        } else {
                            for (auto i = begin; i < end; ++i) {
                                detail::matmul_row<calc_t, P::accuracy>(a, b,
                                                                        dst, i);
                            }
                        }
                    };
                constexpr std::integer_sequence<bool, true, true, false>
                    flags{};
                const auto staged = [&](auto &&...args) {
                    const auto views = core::broadcast(ranks, flags, args...);
                    const auto &items = std::get<0>(views);
                    core::detail::split_batch<result_type::rank() - 1>(
                        split, std::get<0>(items), std::get<1>(items),
                        std::get<2>(items));
                };
                core::detail::with_safe_ios<false, policy>(
                    flags, staged, in1_mds, in2_mds, out_md);
                return out_md;
            }
        }
        constexpr auto fallback =
            backend == core::Backend::OPENMP ? core::Backend::NATIVE : backend;
#else
        constexpr auto fallback = backend;
#endif
        detail::product_batch<fallback, policy>(product, ranks, in1_mds,
                                                in2_mds, out_md);

        return out_md;
    }
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matmul, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::matmul<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
