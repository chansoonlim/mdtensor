/**
 * @file
 * @brief Logical reductions with independent output slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <type_traits>

#include "../../core/ufunc/parallel_rows.hpp"
#include "../../util/fill.hpp"
#include "../../util/reduction_views.hpp"

namespace mdtensor::detail {

#ifdef MDTENSOR_USE_OPENMP

// Traverse adjacent columns together. Each worker owns its output interval
// from initialization through the last row, with no barriers between rows.
template <bool Identity>
inline void logical_columns(const auto &src, const auto &out) {
    const auto run = [&]<std::size_t>(std::size_t begin, std::size_t end,
                                      const auto &view) {
        auto *dst = view.data_handle();
        std::fill(dst + begin, dst + end, Identity);
        for (decltype(src.extent(0)) i = 0; i < src.extent(0); ++i) {
            const auto *row = &src(i, 0);
#pragma omp simd
            for (auto j = begin; j < end; ++j) {
                if constexpr (Identity) {
                    dst[j] &= core::detail::truth(row[j]);
                } else {
                    dst[j] |= core::detail::truth(row[j]);
                }
            }
        }
    };
    core::detail::split_batch<1>(run, out);
}

template <bool Identity, bool Keep, auto Reduced, typename Input, typename Mask>
inline void parallel_logical_reduce(const Input &src, const auto &dst,
                                    const Mask &mask) {
    constexpr auto rank = Input::rank() - Reduced.size();
    const auto results = reduction_batch_view<Keep, Reduced>(dst);
    if constexpr (Input::rank() == 2 && rank == 1 && Reduced[0] == 0 &&
                  core::nullopt_t_c<typename Mask::value_type> &&
                  core::bool_c<typename decltype(results)::value_type>) {
        if (src.stride(1) == 1 && results.stride(0) == 1) {
            return logical_columns<Identity>(src, results);
        }
    }

    // Check the mask before accessing a value. An empty selection leaves
    // the identity unchanged. Stop a slice at its first decisive value.
    const auto reduce = []<class Row>(const Row &row, auto &result,
                                      const auto &selected) {
        const bool unchanged =
            core::detail::batch_impl_native<Row::rank(), true, true>(
                [](const auto &x, const auto &) {
                    return core::detail::truth(x) == Identity;
                },
                row, selected);
        result = unchanged ? Identity : !Identity;
    };
    const auto rows = reduction_rows<Reduced>(src);
    const auto masks =
        reduction_rows<Reduced>(core::broadcast_to(mask, src.extents()));
    core::detail::split_batch<rank>(
        [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                              const auto &...views) {
            core::detail::batch_range<Rank>(reduce, begin, end, views...);
        },
        rows, results, masks);
}

#endif

template <bool Identity, bool Keep, core::Backend Backend, core::AliasMode Mode,
          typename Input, typename Mask>
constexpr void logical_reduce(auto axes, const Input &in, auto &out,
                              const Mask &mask, auto op) {
    const auto dest = core::to_mdspan(out);
    using flags = std::integer_sequence<bool, true, false, true>;

    // Shapes have already been checked. With no input values to read,
    // initializing a nonempty result cannot clobber a later read.
    if (dest.empty())
        return;
    if (in.empty()) {
        mdtensor::fill(exec::native, out, Identity);
        return;
    }

#ifdef MDTENSOR_USE_OPENMP
    constexpr auto reduced =
        core::detail::reduction_axes<Input::rank(), true>(axes);
    if constexpr (Backend == core::Backend::OPENMP &&
                  Input::rank() > reduced.size() &&
                  core::detail::direct_view<Input> &&
                  core::detail::direct_view<Mask> &&
                  core::detail::direct_view<decltype(dest)> &&
                  decltype(dest)::is_always_unique() &&
                  !std::is_volatile_v<typename Input::element_type> &&
                  !std::is_volatile_v<typename Mask::element_type>) {
        if (!std::is_constant_evaluated() && !omp_in_parallel()) {
            // Protect both sources before writing. Snapshot a mask in its
            // original shape and broadcast it only after staging.
            const auto run = [&](const auto &src, const auto &dst,
                                 const auto &use) {
                parallel_logical_reduce<Identity, Keep, reduced>(src, dst, use);
            };
            return core::detail::with_safe_ios<false, Mode, true>(
                flags{}, run, in, dest, mask);
        }
    }
#endif

    // Keep ordered, mask-first traversal for custom accessors, scalar
    // reductions, nested calls, constant evaluation and serial backends.
    core::detail::reduce_masked<Keep, core::Backend::NATIVE, Mode>(
        [&] { mdtensor::fill(exec::native, out, Identity); }, op, axes, flags{},
        in, dest, mask);
}

} // namespace mdtensor::detail
