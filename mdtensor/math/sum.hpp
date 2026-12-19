/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "../manipulation/transpose.hpp"
#include "add.hpp"
#include "detail/reduction.hpp"

namespace mdtensor {
namespace detail {

// NumPy counts bools in a signed platform integer. Other integer inputs
// keep their sign and at least their own width. Explicit dtypes opt out.
template <typename dtype, typename Input> struct sum_accumulator {
    using value_t = core::calc_type_t<dtype, Input>;
    using platform_t = std::conditional_t<
        std::is_unsigned_v<value_t> && !core::bool_c<value_t>, std::uintptr_t,
        std::intptr_t>;

    using type = std::conditional_t<
        std::is_void_v<dtype> && core::integral_c<value_t> &&
            (core::bool_c<value_t> || sizeof(value_t) < sizeof(platform_t)),
        platform_t, value_t>;
};

template <typename dtype, typename Input>
using sum_accumulator_t = typename sum_accumulator<dtype, Input>::type;

inline constexpr std::size_t sum_block_size = 128;

// For each contiguous range, keep eight independent partial sums
// within each block and add the blocks in a balanced tree. This bounds the
// length of each serial chain without changing the accumulator precision.
template <core::floating_c Calc, bool single_block = false, typename T>
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC)
__attribute__((optimize("no-associative-math")))
#endif
[[nodiscard]] constexpr Calc pairwise_sum(const T *data, std::size_t n) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    if constexpr (!single_block) {
        if (n > sum_block_size) {
            const std::size_t mid = n / 2 / 8 * 8;
            return pairwise_sum<Calc>(data, mid) +
                   pairwise_sum<Calc>(data + mid, n - mid);
        }
    }
    std::size_t i = 0;
    // A negative-zero initial and only negative zeros must retain the sign.
    Calc total = -Calc{0};
    if (n >= 8) {
        std::array<Calc, 8> part{};
        part.fill(-Calc{0});
        for (; i + part.size() <= n; i += part.size()) {
            for (std::size_t j = 0; j < part.size(); ++j) {
                part[j] += static_cast<Calc>(data[i + j]);
            }
        }
        // Reassociation can overflow intermediate sums even if each
        // pair and the final result are finite. Preserve the tree order.
        total = ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
    }
    for (; i < n; ++i) {
        total += static_cast<Calc>(data[i]);
    }
    return total;
}

// Move the reduced axes to the end of a view.
template <auto Reduced, typename View>
[[nodiscard]] constexpr auto sum_rows(const View &view) {
    constexpr auto rank = View::rank();
    constexpr auto order = [&] {
        std::array<std::size_t, rank> axes{};
        std::size_t n = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            if (!core::detail::contains(Reduced, i)) {
                axes[n++] = i;
            }
        }
        for (auto axis : Reduced) {
            axes[n++] = axis;
        }
        return axes;
    }();
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (((order[I] == I) && ...)) {
            return view;
        } else {
            return transpose(view, std::index_sequence<order[I]...>{});
        }
    }(std::make_index_sequence<rank>{});
}

// Count the axes outside the longest contiguous suffix of a reduced slice.
// The original strides define its summation tree even if an alias snapshot
// later packs the slice. Singleton dimensions do not break a run.
template <std::size_t Reduced, typename Rows>
[[nodiscard]] constexpr std::size_t sum_outer_axes(const Rows &rows) {
    std::size_t stride = 1;
    for (std::size_t i = Reduced; i > 0; --i) {
        const auto axis = Rows::rank() - Reduced + i - 1;
        const auto n = static_cast<std::size_t>(rows.extent(axis));
        if (n > 1 && static_cast<std::size_t>(rows.stride(axis)) != stride) {
            return i;
        }
        stride *= n;
    }
    return 0;
}

template <bool scalar_mask, typename Row, typename Calc>
[[nodiscard]] constexpr Calc sum_row(const Row &row, const auto &mask,
                                      Calc seed, std::size_t outer) {
    if constexpr (Row::rank() > 1) {
        if (outer > 0 && outer < Row::rank()) {
            core::detail::batch_impl_native<1, false>(
                [&](const auto &part, const auto &selected) {
                    seed = sum_row<scalar_mask>(part, selected, seed, outer - 1);
                }, row, mask);
            return seed;
        }
    }
    if (outer != 0) {
        // Strided inputs still use logical order, including broadcast axes.
        core::detail::batch_impl_native<Row::rank(), false>(
            [&](const auto &x, const auto &use) {
                if (core::detail::where_enabled(use)) {
                    seed += static_cast<Calc>(x);
                }
            }, row, mask);
    } else if constexpr (scalar_mask) {
        seed += pairwise_sum<Calc>(row.data_handle(),
                                   core::extents_size(row.extents()));
    } else {
        // Sum each selected run without packing the data or reading any
        // unselected values. The mask may have repeated or strided axes.
        // A run cannot exceed the static slice, even with a dynamic mask.
        // Keep the recursive path out of small fixed-size reductions.
        using E = typename Row::extents_type;
        constexpr bool small = E::rank_dynamic() == 0 &&
                               core::extents_size(E{}) <= sum_block_size;
        std::size_t first = 0, i = 0;
        const auto flush = [&] {
            if (i > first) {
                seed += pairwise_sum<Calc, small>(row.data_handle() + first,
                                                  i - first);
            }
        };
        core::detail::batch_impl_native<Row::rank(), false>(
            [&](const auto &use) {
                if (!core::detail::where_enabled(use)) {
                    flush();
                    first = i + 1;
                }
                ++i;
            }, mask);
        flush();
    }
    return seed;
}

} // namespace detail

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::reduction_input_c<decltype(in), sizeof...(axes)> &&
             core::ufunc_dtype_c<dtype> &&
             core::ufunc_optional_input_c<initial_t> &&
             core::ufunc_optional_input_c<where_t> &&
             core::ufunc_output_c<out_t,
                                  detail::sum_accumulator_t<dtype, decltype(in)>>)
{
    using calc_t = detail::sum_accumulator_t<dtype, decltype(in)>;
    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    detail::validate_reduction<calc_t, false>(values, mask, initial);

    auto result = core::resolve_reduced_output<calc_t, keepdims>(
        core::forward_output<out_t>(out), dims, core::extents<std::uint8_t>{},
        values);
    using view_t = decltype(values);
    constexpr auto rank = view_t::rank();
    constexpr auto reduced = core::detail::reduction_axes<rank, true>(dims);
    if constexpr (core::floating_c<calc_t> && rank > 0 &&
                  decltype(core::to_const_mdspan(initial))::rank() == 0 &&
                  core::detail::direct_view<view_t> &&
                  core::detail::direct_view<decltype(mask)> &&
                  (!keepdims || core::detail::direct_view<
                                    decltype(core::to_mdspan(result))>)) {
        // Capture scalar arguments before writing a possibly overlapping out.
        calc_t seed{};
        if constexpr (!core::nullopt_t_c<initial_t>) {
            seed = static_cast<calc_t>(core::to_const_mdspan(initial)());
        }
        constexpr bool scalar_mask = decltype(mask)::rank() == 0;
        bool skip = values.empty();
        if constexpr (scalar_mask) {
            skip = skip || !core::detail::where_enabled(mask());
        }
        if (skip) {
            fill<backend>(result, seed);
            return result;
        }

        // Permute before staging so that a packed copy preserves every
        // contiguous suffix. Pad the mask with singleton axes only, keeping
        // its snapshot proportional to the mask rather than the input.
        const auto rows = detail::sum_rows<reduced>(values);
        const auto outer = detail::sum_outer_axes<reduced.size()>(rows);
        const auto selection = [&] {
            if constexpr (scalar_mask) {
                return mask;
            } else {
                using leading =
                    std::make_index_sequence<rank - decltype(mask)::rank()>;
                return detail::sum_rows<reduced>(
                    core::expand_dims(mask, leading{}));
            }
        }();
        const auto run = [&](const auto &src, const auto &dst, const auto &use) {
            const auto masks = core::broadcast_to(use, src.extents());
            const auto out_rows = [&] {
                if constexpr (keepdims) {
                    return detail::sum_rows<reduced>(dst);
                } else {
                    return dst;
                }
            }();
            core::detail::batch_impl<backend, rank - reduced.size()>(
                [seed, outer](const auto &row, auto &&out, const auto &selected) {
                    const auto sum = detail::sum_row<scalar_mask>(
                        row, selected, seed, outer);
                    if constexpr (keepdims) {
                        fill<core::Backend::NATIVE>(out, sum);
                    } else {
                        out = sum;
                    }
                }, src, out_rows, masks);
        };

        const auto dest = core::to_mdspan(result);
        if constexpr (reduced.size() == rank &&
                      policy != core::AliasMode::ALWAYS_COPY) {
            // The only write follows the final read, even with overlapping out.
            run(rows, dest, selection);
        } else {
            core::detail::with_safe_ios<false, policy, true>(
                std::integer_sequence<bool, true, false, true>{}, run, rows,
                dest, selection);
        }
    } else {
        detail::with_accumulator<calc_t, backend>(result, [&](auto &sums) {
            // Seed after staging. Empty or fully masked sums use zero.
            core::detail::reduce_masked<keepdims, backend, policy>(
                [&] {
                    if constexpr (core::nullopt_t_c<initial_t>) {
                        fill<backend>(sums, calc_t{0});
                    } else {
                        static_cast<void>(full<calc_t, backend, policy>(
                            core::to_mdspan(sums).extents(), initial, sums));
                    }
                },
                [](const auto &value, auto &sum, const auto &selected) {
                    ufunc::add_ufunc<calc_t>(value, sum, sum, selected);
                },
                dims, std::integer_sequence<bool, true, false, true>{}, values,
                sums, mask);
        });
    }
    return result;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype> &&
             core::ufunc_optional_input_c<initial_t> &&
             core::ufunc_optional_input_c<where_t>)
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt) {
    return sum<dtype, false, backend, mode>(in, axes<>{},
                                            std::nullopt, initial, where);
}

} // namespace mdtensor
