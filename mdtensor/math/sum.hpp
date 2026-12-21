/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/ufunc/parallel_rows.hpp"
#include "../util/reduction_views.hpp"
#include "add.hpp"
#include "detail/pairwise_sum.hpp"
#include "detail/reduction.hpp"

namespace mdtensor {
namespace detail {

// NumPy counts bools in a signed platform integer. Other integer inputs
// keep their sign and at least their own width. Explicit dtypes opt out.
template <typename dtype, typename Input> struct sum_accumulator {
    using value_t = core::calc_type_t<dtype, Input>;
    using platform_t = std::conditional_t<std::is_unsigned_v<value_t> &&
                                              !core::bool_c<value_t>,
                                          std::uintptr_t, std::intptr_t>;

    using type =
        std::conditional_t<std::is_void_v<dtype> && core::integral_c<value_t> &&
                               (core::bool_c<value_t> ||
                                sizeof(value_t) < sizeof(platform_t)),
                           platform_t, value_t>;
};

template <typename dtype, typename Input>
using sum_accumulator_t = typename sum_accumulator<dtype, Input>::type;

// Choose the traversal before an alias snapshot can change either layout.
// Axes are stored fastest first, in the coordinates of the reduced slice.
template <std::size_t N> struct sum_plan {
    std::array<std::size_t, N> axes{};
    std::size_t count = 0;
    std::size_t run = 0;
    std::size_t chunk = 0;

    template <typename Input, typename Mask>
    constexpr sum_plan(const Input &input, const Mask &mask,
                       const std::array<std::size_t, N> &reduced,
                       bool convert) {
        constexpr auto rank = Input::rank();
        const auto pitch = [&](std::size_t d) {
            return static_cast<std::size_t>(input.stride(d));
        };
        const auto mask_pitch = [&](std::size_t d) -> std::size_t {
            if constexpr (Mask::rank() > 0) {
                constexpr auto leading = rank - Mask::rank();
                if (d >= leading && mask.extent(d - leading) > 1) {
                    return static_cast<std::size_t>(mask.stride(d - leading));
                }
            }
            return 0;
        };

        // Start in C order. A zero stride has no preference. Move an axis
        // only when at least one operand prefers it and neither objects.
        const auto compare = [](std::size_t a, std::size_t b) {
            if (!a || !b || a == b) {
                return 0;
            }
            return a < b ? -1 : 1;
        };
        std::array<std::size_t, rank> order{};
        std::size_t length = 0;
        for (std::size_t d = rank; d-- > 0;) {
            if (input.extent(d) <= 1) {
                continue;
            }
            auto pos = length;
            for (auto j = length; j > 0; --j) {
                const auto other = order[j - 1];
                const auto x = compare(pitch(d), pitch(other));
                const auto m = compare(mask_pitch(d), mask_pitch(other));
                if (x > 0 || m > 0) {
                    break;
                }
                if (x < 0 || m < 0) {
                    pos = j - 1;
                }
            }
            if constexpr (rank > 1) {
                for (auto j = length; j > pos; --j) {
                    order[j] = order[j - 1];
                }
            }
            order[pos] = d;
            ++length;
        }

        // NumPy 2.3.5 packs complete inner groups into its default buffer.
        // Track the largest group that fits, stopping at the first larger
        // plane so that a short tail cannot spill into the next plane.
        constexpr std::size_t capacity = 8192;
        std::size_t group = 0;
        bool closed = false;

        // A kept axis separates pairwise runs. If it is fastest, add
        // serially in the same traversal order, including repeated axes.
        for (std::size_t i = 0; i < length; ++i) {
            const auto d = order[i];
            std::size_t axis = 0;
            while (axis < N && reduced[axis] != d) {
                ++axis;
            }
            if (axis == N) {
                continue;
            }
            axes[count++] = axis;
            if (closed || count != i + 1) {
                continue;
            }

            if (i == 0) {
                run = 1;
            } else {
                const auto prev = order[i - 1];
                const auto extent =
                    static_cast<std::size_t>(input.extent(prev));
                const bool data_gap = pitch(d) != extent * pitch(prev);
                const bool mask_gap =
                    mask_pitch(d) != extent * mask_pitch(prev);
                if (data_gap || mask_gap) {
                    // When only two rows fit, a joint gap keeps them
                    // separate unless conversion already requires packing.
                    closed = run > capacity;
                    if (!closed && !group && !convert && data_gap && mask_gap) {
                        const auto total = core::extents_size(input.extents());
                        auto rows = std::min(capacity, total) / run;
                        // A gap needs two reduced axes. Only a partial
                        // reduction can have a kept axis after that gap.
                        if constexpr (N > 1 && N < rank) {
                            if (i + 1 < length &&
                                std::find(reduced.begin(), reduced.end(),
                                          order[i + 1]) == reduced.end()) {
                                // Pack complete slices when one fits.
                                const auto height =
                                    static_cast<std::size_t>(input.extent(d));
                                if (height <= rows) {
                                    rows -= rows % height;
                                }
                            }
                        }
                        closed = rows == 2;
                    }
                    if (closed) {
                        continue;
                    }
                    group = run;
                }
            }
            run *= static_cast<std::size_t>(input.extent(d));
        }
        // A uniform stride can bypass buffering unless the input needs
        // casting to the accumulator dtype. No actual buffer is allocated.
        if (group) {
            chunk = capacity / group * group;
        } else {
            chunk = convert ? std::min(capacity, run) : run;
        }
    }
};

// Read the original traversal through the actual input or mask. Coalesce
// adjacent axes so dense or uniformly strided rows need just one multiply.
// Packed copies of transposes may need multiple coordinates per run.
template <typename View> struct sum_slice {
    const View &view;
    std::array<std::size_t, View::rank()> size{}, stride{};
    std::size_t count = 0;

    constexpr sum_slice(const View &v, const sum_plan<View::rank()> &plan)
        : view(v) {
        for (std::size_t i = 0; i < plan.count; ++i) {
            const auto d = plan.axes[i];
            const auto n = static_cast<std::size_t>(v.extent(d));
            const auto s = static_cast<std::size_t>(v.stride(d));
            if (count && s == stride[count - 1] * size[count - 1]) {
                size[count - 1] *= n;
            } else {
                stride[count] = s;
                size[count++] = n;
            }
        }
    }

    [[nodiscard]] constexpr std::size_t offset(std::size_t i) const {
        if (!count) {
            return 0; // All reduced axes are singleton.
        }
        std::size_t pos = 0;
        for (std::size_t j = 0; j + 1 < count; ++j) {
            pos += (i % size[j]) * stride[j];
            i /= size[j];
        }
        return pos + i * stride[count - 1];
    }

    [[nodiscard]] constexpr decltype(auto) operator[](std::size_t i) const {
        if constexpr (core::detail::direct_view<View>) {
            return view.data_handle()[offset(i)];
        } else {
            // A custom mapping may start away from its data handle.
            // Convert a proxy through the declared element type exactly once.
            const auto origin =
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    return view.mapping()((static_cast<void>(I), 0)...);
                }(std::make_index_sequence<View::rank()>{});
            return static_cast<typename View::value_type>(
                view.accessor().access(view.data_handle(), origin + offset(i)));
        }
    }
};

template <typename View>
concept direct_sum_operand = core::detail::direct_view<View> &&
                             !std::is_volatile_v<typename View::element_type>;

// Use blocks of 128, 256 or 1024 terms with 8, 16 or 32 independent
// lanes. Wider blocks reduce recursion but change rounding under cancellation.
// Only direct, unmasked, unseeded, same-dtype rows can retry after overflow
// without rereading an accessor or splitting the selected input differently.
template <core::Accuracy A>
inline constexpr std::size_t sum_leaf_size =
    A == core::Accuracy::FAST       ? 1024
    : A == core::Accuracy::BALANCED ? 256
                                    : sum_block_size;

template <std::size_t Leaf, bool Small, core::floating_c Calc>
[[nodiscard]] constexpr Calc contiguous_sum(const Calc *p, std::size_t n) {
    if constexpr (!Small && Leaf > sum_block_size) {
        // Keep constant evaluation on the original tree. An overflow cannot
        // be caught and retried inside a constant expression.
        if (!std::is_constant_evaluated() && n > sum_block_size) {
            const auto x = pairwise_sum<Calc, false, false, Leaf>(p, 0, n);
            if (core::is_finite_value(x))
                return x;
        }
    }
    return pairwise_sum<Calc, Small>(p, 0, n);
}

template <bool scalar_mask, bool Protect, std::size_t Leaf, typename Row,
          typename Calc>
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC)
__attribute__((optimize("no-associative-math")))
#endif
[[nodiscard]] constexpr Calc
sum_row(const Row &row, const auto &mask, Calc seed,
        const sum_plan<Row::rank()> &plan) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    const sum_slice data(row, plan);
    const auto n = core::extents_size(row.extents());
    if (plan.run == 0) {
        // Serial accumulation follows the same original axis order, even
        // when staging has changed the strides of the data or the mask.
        const sum_slice selected(mask, plan);
        for (std::size_t i = 0; i < n; ++i) {
            if (scalar_mask || core::detail::where_enabled(selected[i])) {
                const auto value = sum_term<Calc, Protect>(data[i]);
                seed = sum_pair<Protect>(seed, value);
            }
        }
        return seed;
    }

    // A selected run cannot exceed the static slice. Keep recursion out
    // of small fixed-size reductions even when the mask is dynamic.
    using E = typename Row::extents_type;
    constexpr bool small =
        E::rank_dynamic() == 0 && core::extents_size(E{}) <= sum_block_size;
    const auto subtotal = [&](std::size_t first, std::size_t length) {
        // No mask can select eight elements from a shorter static slice.
        // Keep the pairwise leaf's order and negative-zero identity, and
        // do not instantiate the vector loop with an impossible bound.
        if constexpr (small && core::extents_size(E{}) < 8) {
            Calc total = -Calc{0};
            for (std::size_t i = 0; i < length; ++i)
                total = sum_pair<Protect>(
                    total, sum_term<Calc, Protect>(data[first + i]));
            return total;
        } else if constexpr (core::detail::direct_view<Row>) {
            // Keep the pointer kernel for runs still contiguous after staging.
            // Both lengths are products of the same leading physical axes.
            if (data.stride[0] == 1 && data.size[0] >= plan.run) {
                const auto *p = row.data_handle() + data.offset(first);
                if constexpr (Protect && core::detail::binary_float<Calc> &&
                              std::same_as<Calc, typename Row::value_type>) {
                    // If each nonzero input is a multiple of the minimum
                    // normal, all partial sums are, even after cancellation.
                    // Check only this selected contiguous run.
                    constexpr auto limit = core::detail::fp_magnitude(
                        std::numeric_limits<Calc>::min() /
                        std::numeric_limits<Calc>::epsilon());
                    unsigned tiny = 0;
                    for (std::size_t i = 0; i < length; ++i) {
                        const auto m = core::detail::fp_magnitude(p[i]);
                        tiny |= m - 1 < limit - 1;
                    }
                    if (!tiny)
                        return contiguous_sum<Leaf, small>(p, length);
                } else if constexpr (!Protect &&
                                     std::same_as<Calc,
                                                  typename Row::value_type>) {
                    return contiguous_sum<Leaf, small>(p, length);
                }
                return pairwise_sum<Calc, small, Protect>(p, 0, length);
            }
            return pairwise_sum<Calc, small, Protect>(data, first, length);
        } else {
            return pairwise_sum<Calc, small, Protect>(data, first, length);
        }
    };
    const sum_slice selected(mask, plan);
    for (std::size_t i = 0; i < n;) {
        const auto end = i + plan.run;
        while (i < end) {
            // A buffer boundary can cut a selected run or leave a short tail.
            const auto next = i + std::min(plan.chunk, end - i);
            if constexpr (scalar_mask) {
                seed = sum_pair<Protect>(seed, subtotal(i, next - i));
                i = next;
            } else {
                while (i < next) {
                    if (!core::detail::where_enabled(selected[i])) {
                        ++i;
                        continue;
                    }
                    const auto first = i++;
                    while (i < next &&
                           core::detail::where_enabled(selected[i])) {
                        ++i;
                    }
                    seed = sum_pair<Protect>(seed, subtotal(first, i - first));
                    // The inner scan already consumed this false mask entry.
                    // At a chunk boundary the next entry is still unread.
                    if (i < next)
                        ++i;
                }
            }
        }
    }
    return seed;
}

// Each independent output is written once. Retain the scalar add kernel's
// unsigned modular arithmetic (or logical OR for an explicit bool dtype).
struct integer_sum_plan {};

template <bool scalar_mask, bool, std::size_t, core::integral_c Calc>
[[nodiscard]] constexpr Calc sum_row(const auto &row, const auto &mask,
                                     Calc seed, integer_sum_plan) {
    const auto n = static_cast<std::size_t>(row.extent(0));
    for (std::size_t i = 0; i < n; ++i) {
        if (scalar_mask || core::detail::where_enabled(mask(i))) {
            ufunc::add_ufunc<Calc>(row.data_handle()[i], seed, seed,
                                   std::nullopt);
        }
    }
    return seed;
}

#ifdef MDTENSOR_USE_OPENMP

[[nodiscard]] inline bool parallel_floating_sum_rows(const auto &dest) {
    // Multiple axes can contribute to one floating reduction. Count output
    // elements and skip even serialized outer teams.
    return dest.size() > 1 && omp_get_level() == 0 &&
           omp_get_max_threads() > 1 && omp_get_thread_limit() > 1;
}

template <core::Backend backend, std::size_t brank>
[[nodiscard]] inline bool parallel_sum_rows(const auto &src) {
    if (src.empty())
        return false;
    const auto count = core::extents_size(src.extents());
    const auto cols = std::size_t(src.extent(brank));
    if (count <= cols)
        return false;
    if constexpr (backend == core::Backend::OPENMP) {
        return !omp_in_parallel() && omp_get_max_threads() > 1;
    } else {
        // For small sums, waking extra workers can cost more than the
        // reduction. Keep the original first non-singleton axis in AUTO
        // until there is enough work to justify splitting more axes.
        const auto rows =
            brank == 1 || count < 1'048'576
                ? core::detail::split_count<brank>(src.extents(), 2)
                : count / cols;
        return core::detail::select_elementwise_backend(
                   backend, rows, cols, count) == core::Backend::OPENMP;
    }
}

#endif

// Worker threads can have different floating-point environments. Choose a
// kernel once per worker, outside the loop over short independent rows.
template <typename Calc, typename Src>
constexpr void dispatch_sum_rows(auto &op, auto &&run) {
    const auto invoke = [&]<bool protect>() {
        auto kernel = [&](auto &&...args) {
            op.template operator()<protect>(
                std::forward<decltype(args)>(args)...);
        };
        run(kernel);
    };
    if constexpr (core::detail::binary_float<Calc> ||
                  core::detail::binary_float<typename Src::value_type>) {
        if (core::detail::protect_subnormals())
            return invoke.template operator()<true>();
    }
    invoke.template operator()<false>();
}

template <typename Calc, core::Backend backend, std::size_t brank,
          bool integer_rows, typename Src, typename Dest, typename... Rest>
constexpr void sum_batch(auto &&op, const Src &src, const Dest &dest,
                         const Rest &...rest) {
#ifdef MDTENSOR_USE_OPENMP
    // Split only independent rows after staging. Each worker runs the
    // original sum_row, including its mask and pairwise accumulation order.
    constexpr bool direct =
        direct_sum_operand<Src> && direct_sum_operand<Dest> &&
        Dest::is_always_unique() && (direct_sum_operand<Rest> && ...);
    if constexpr (brank > 0 &&
                  ((backend == core::Backend::AUTO && integer_rows) ||
                   (backend == core::Backend::OPENMP &&
                    (integer_rows || direct)))) {
        const auto parallel = [&] {
            if constexpr (integer_rows) {
                return parallel_sum_rows<backend, brank>(src);
            } else {
                return parallel_floating_sum_rows(dest);
            }
        };
        if (!std::is_constant_evaluated() && parallel()) {
            return core::detail::split_batch<brank>(
                [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                                      const auto &...views) {
                    dispatch_sum_rows<Calc, Src>(op, [&](auto &kernel) {
                        core::detail::batch_range<Rank>(kernel, begin, end,
                                                        views...);
                    });
                },
                src, dest, rest...);
        }
    }
#endif
    // Only the eligible split above may enter OpenMP. In particular,
    // accessor exceptions must propagate on the calling thread.
    dispatch_sum_rows<Calc, Src>(op, [&](auto &kernel) {
        core::detail::batch_impl_native<brank, false>(kernel, src, dest,
                                                      rest...);
    });
}

// A value-returning accessor may perform a read just by being called.
// A masked snapshot must therefore test the mask before accessing the input.
template <typename Rows, std::size_t N>
constexpr void snapshot_sum_rows(const Rows &rows, const auto &selection,
                                 const sum_plan<N> &plan, auto &&run) {
    using value_t = typename Rows::value_type;
    using shape_t = typename Rows::extents_type;
    core::detail::with_snapshot_storage<value_t, true>(
        rows.extents(), [&](auto *p) {
            const core::mdspan<value_t, shape_t> tmp(p, rows.extents());
            const auto masks = core::broadcast_to(selection, rows.extents());
            core::detail::batch_impl<core::Backend::NATIVE, Rows::rank() - N>(
                [&](const auto &in, const auto &out, const auto &mask) {
                    const sum_slice src(in, plan);
                    const sum_slice dst(out, plan);
                    const sum_slice use(mask, plan);
                    const auto n = core::extents_size(in.extents());
                    for (std::size_t i = 0; i < n; ++i) {
                        if (core::detail::where_enabled(use[i])) {
                            dst[i] = src[i];
                        }
                    }
                },
                rows, tmp, masks);
            run(tmp);
        });
}

template <class calc_t, bool keepdims, core::Backend backend,
          core::AliasMode policy, bool fresh, std::size_t Leaf, class view_t,
          class mask_t, class initial_t>
constexpr void sum_into(auto &result, auto dims, const view_t &values,
                        const mask_t &mask, const initial_t &initial) {
    constexpr auto rank = view_t::rank();
    constexpr auto reduced = core::detail::reduction_axes<rank, true>(dims);
    using dest_t = decltype(core::to_mdspan(result));
    constexpr bool integer_rows =
        core::integral_c<calc_t> &&
        core::integral_c<typename view_t::value_type> && rank > 0 &&
        reduced.size() == 1 && reduced[0] == rank - 1 &&
        detail::direct_sum_operand<view_t> &&
        detail::direct_sum_operand<mask_t> &&
        detail::direct_sum_operand<decltype(core::to_const_mdspan(initial))> &&
        detail::direct_sum_operand<dest_t> && dest_t::is_always_unique();

    constexpr auto setup = detail::reduction_setup(backend);
    const auto reduce_slices = [&](auto &sums) {
        // Seed after staging. Empty or fully masked sums use zero.
        detail::reduce_numeric<keepdims, backend, policy>(
            [&] {
                if constexpr (core::nullopt_t_c<initial_t>) {
                    mdtensor::fill(exec::default_policy.on<setup>(), sums,
                                   calc_t{0});
                } else {
                    static_cast<void>(mdtensor::full<calc_t>(
                        exec::default_policy.on<setup>(),
                        core::to_mdspan(sums).extents(), initial,
                        mdtensor::with_alias_mode<policy>(sums)));
                }
            },
            [](const auto &value, auto &sum, const auto &selected) {
                if (core::detail::where_enabled(selected)) {
                    ufunc::add_ufunc<calc_t>(
                        static_cast<typename view_t::value_type>(value), sum,
                        sum, std::nullopt);
                }
            },
            dims, values, sums, mask);
    };

    // Keep the existing traversal for transposes and column-major input.
    // A sliced or padded view can still have contiguous rows.
    if constexpr (integer_rows && !core::is_always_c_contiguous<view_t>()) {
        if (!values.empty() && values.stride(rank - 1) != 1) {
            detail::with_accumulator<calc_t, setup>(result, reduce_slices);
            return;
        }
    }
    if constexpr (integer_rows || (core::floating_c<calc_t> && rank > 0 &&
                                   view_t::is_always_strided() &&
                                   mask_t::is_always_strided())) {
        const auto dest = core::to_mdspan(result);
        const auto seeds = core::to_const_mdspan(initial);
        constexpr bool scalar_seed = decltype(seeds)::rank() == 0;
        calc_t seed{};
        if constexpr (scalar_seed && !core::nullopt_t_c<initial_t>) {
            seed = core::detail::fp_cast<calc_t>(seeds());
        }
        constexpr bool scalar_mask = mask_t::rank() == 0;
        bool skip = values.empty();
        if constexpr (scalar_mask) {
            skip = skip || !core::detail::where_enabled(mask());
        }
        if (skip) {
            // No floating rows to reduce. Avoid a team just to copy seeds.
            constexpr bool direct =
                detail::direct_sum_operand<dest_t> &&
                detail::direct_sum_operand<decltype(seeds)> &&
                dest_t::is_always_unique();
            constexpr auto init = !direct        ? core::Backend::NATIVE
                                  : integer_rows ? backend
                                                 : setup;
            if constexpr (scalar_seed) {
                // An empty reduction axis can leave a nonempty output.
                mdtensor::fill(exec::default_policy.on<init>(), result, seed);
            } else {
                static_cast<void>(mdtensor::full<calc_t>(
                    exec::default_policy.on<init>(), dest.extents(), seeds,
                    mdtensor::with_alias_mode<policy>(dest)));
            }
            return;
        }

        // Keep the reduced axes together for batching. Pad the mask with
        // singleton axes only, keeping its snapshot proportional to the mask.
        const auto rows = detail::reduction_rows<reduced>(values);
        const auto selection = [&] {
            if constexpr (scalar_mask) {
                return core::to_const_mdspan(std::nullopt);
            } else {
                using leading = std::make_index_sequence<rank - mask_t::rank()>;
                return detail::reduction_rows<reduced>(
                    core::expand_dims(mask, leading{}));
            }
        }();
        const auto plan = [&] {
            if constexpr (integer_rows) {
                return detail::integer_sum_plan{};
            } else {
                constexpr bool convert =
                    !std::is_same_v<typename view_t::value_type, calc_t>;
                return detail::sum_plan(values, mask, reduced, convert);
            }
        }();
        const auto out_rows =
            detail::reduction_batch_view<keepdims, reduced>(dest);
        const auto run = [&](const auto &src, const auto &use) {
            const auto masks = core::broadcast_to(use, src.extents());
            constexpr auto brank = rank - reduced.size();
            if constexpr (scalar_seed) {
                detail::sum_batch<calc_t, backend, brank, integer_rows>(
                    [seed, plan]<bool protect>(const auto &row, auto &out,
                                               const auto &selected) {
                        using storage_t = typename dest_t::value_type;
                        out = core::detail::fp_cast<storage_t>(
                            detail::sum_row<scalar_mask, protect, Leaf>(
                                row, selected, seed, plan));
                    },
                    src, out_rows, masks);
            } else {
                // Stage the seed in its own shape before broadcasting. Unlike
                // the input, it is read even for completely masked rows.
                const auto seeded = [&](const auto &init, const auto &) {
                    const auto starts =
                        detail::reduction_batch_view<keepdims, reduced>(
                            core::broadcast_to(init, dest.extents()));
                    detail::sum_batch<calc_t, backend, brank, integer_rows>(
                        [plan]<bool protect>(const auto &row, auto &out,
                                             const auto &selected,
                                             const auto &start) {
                            using storage_t = typename dest_t::value_type;
                            out = core::detail::fp_cast<storage_t>(
                                detail::sum_row<scalar_mask, protect, Leaf>(
                                    row, selected,
                                    core::detail::fp_cast<calc_t>(start),
                                    plan));
                        },
                        src, out_rows, masks, starts);
                };
                core::detail::with_safe_ios<false, policy>(
                    std::integer_sequence<bool, true, false>{}, seeded, seeds,
                    dest);
            }
        };

        if constexpr (policy == core::AliasMode::NO_ALIAS ||
                      (policy == core::AliasMode::AUTO &&
                       (reduced.size() == rank || fresh))) {
            // Fresh storage or a single write following the final read.
            run(rows, selection);
        } else if constexpr (!core::detail::direct_view<decltype(rows)> &&
                             !scalar_mask) {
            const auto stage = [&](const auto &, const auto &use) {
                detail::snapshot_sum_rows(
                    rows, use, plan, [&](const auto &src) { run(src, use); });
            };
            core::detail::with_safe_ios<false, policy>(
                std::integer_sequence<bool, false, true>{}, stage, dest,
                selection);
        } else {
            const auto staged = [&](const auto &src, const auto &,
                                    const auto &use) { run(src, use); };
            core::detail::with_safe_ios<false, policy, true>(
                std::integer_sequence<bool, true, false, true>{}, staged, rows,
                dest, selection);
        }
    } else {
        detail::with_accumulator<calc_t, setup>(result, reduce_slices);
    }
}

} // namespace detail

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(P, const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::ufunc_dtype_c<dtype> &&
             core::ufunc_output_c<
                 out_t, detail::sum_accumulator_t<dtype, decltype(in)>> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t, initial_t>)
{
    using calc_t = detail::sum_accumulator_t<dtype, decltype(in)>;
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(values),
        decltype(mask), decltype(core::to_const_mdspan(initial))>;
    auto result = detail::reduction_result<calc_t, keepdims>(
        core::forward_output<out_t>(out), dims, values, mask, initial);
    if (core::to_mdspan(result).empty())
        return result;

    constexpr auto leaf = [] {
        using value_t = typename decltype(values)::value_type;
        if constexpr (core::detail::binary_float<calc_t> &&
                      std::same_as<calc_t, value_t> &&
                      detail::direct_sum_operand<decltype(values)> &&
                      core::is_always_c_contiguous<decltype(values)>() &&
                      core::nullopt_t_c<initial_t> &&
                      core::nullopt_t_c<where_t>)
            return detail::sum_leaf_size<P::accuracy>;
        else
            return detail::sum_block_size;
    }();
    // Staging a custom seed must not turn an ordered sum into a team
    // launch. Decide eligibility from the original operand.
    constexpr auto backend =
        detail::direct_sum_operand<decltype(core::to_const_mdspan(initial))>
            ? P::backend
            : core::Backend::NATIVE;
    detail::with_reduction_inputs<calc_t, false>(
        values, mask, initial,
        [&](const auto &src, const auto &use, const auto &seed) {
            detail::sum_into<calc_t, keepdims, backend, policy,
                             core::nullopt_t_c<out_t>, leaf>(result, dims, src,
                                                             use, seed);
        });
    return result;
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype>)
[[nodiscard]] constexpr auto sum(P execution,
                                 const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::sum<dtype>(execution, in, axes<>{}, std::nullopt, initial,
                                where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::ufunc_dtype_c<dtype> &&
             core::ufunc_output_c<
                 out_t, detail::sum_accumulator_t<dtype, decltype(in)>> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t, initial_t>)
{
    return mdtensor::sum<dtype, keepdims>(exec::default_policy, in, dims,
                                          std::forward<out_t>(out), initial,
                                          where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype>)
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::sum<dtype>(exec::default_policy, in, axes<>{},
                                std::nullopt, initial, where);
}

} // namespace mdtensor
