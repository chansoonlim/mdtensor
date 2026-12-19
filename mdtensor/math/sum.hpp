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

// For each contiguous range, keep eight independent partial sums
// within each block and add the blocks in a balanced tree. This bounds the
// length of each serial chain without changing the accumulator precision.
template <core::floating_c Calc, typename T>
[[nodiscard]] constexpr Calc pairwise_sum(const T *data, std::size_t n) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    if (n > 128) {
        const std::size_t mid = n / 2 / 8 * 8;
        return pairwise_sum<Calc>(data, mid) +
               pairwise_sum<Calc>(data + mid, n - mid);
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
        const auto pair = [](Calc a, Calc b) {
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC) && REAL_GCC >= 12
            if (!std::is_constant_evaluated()) {
                return __builtin_assoc_barrier(a + b);
            }
#endif
            return a + b;
        };
        total = pair(pair(part[0], part[1]), pair(part[2], part[3])) +
                pair(pair(part[4], part[5]), pair(part[6], part[7]));
    }
    for (; i < n; ++i) {
        total += static_cast<Calc>(data[i]);
    }
    return total;
}

// Move the reduced axes to the end of a view. Ignore singleton dimensions
// when checking the resulting slice for unit-stride storage.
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

template <bool scalar_mask, typename Row, typename Calc>
[[nodiscard]] constexpr Calc sum_row(const Row &row, const auto &mask,
                                      Calc seed) {
    if (!core::is_c_contiguous(row)) {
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
        std::size_t first = 0, i = 0;
        const auto flush = [&] {
            if (i != first) {
                seed += pairwise_sum<Calc>(row.data_handle() + first, i - first);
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
                  core::arithmetic_or_nullopt_t_c<initial_t> &&
                  core::detail::direct_view<view_t> &&
                  core::detail::direct_view<decltype(mask)> &&
                  (!keepdims || core::detail::direct_view<
                                    decltype(core::to_mdspan(result))>)) {
        // Capture scalar arguments before writing a possibly overlapping out.
        calc_t seed{};
        if constexpr (!core::nullopt_t_c<initial_t>) {
            seed = static_cast<calc_t>(initial);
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

        const auto run = [&](const auto &src, const auto &dst, const auto &use) {
            const auto rows = detail::sum_rows<reduced>(src);
            const auto masks = detail::sum_rows<reduced>(
                core::broadcast_to(use, src.extents()));
            const auto out_rows = [&] {
                if constexpr (keepdims) {
                    return detail::sum_rows<reduced>(dst);
                } else {
                    return dst;
                }
            }();
            core::detail::batch_impl<backend, rank - reduced.size()>(
                [seed](const auto &row, auto &&out, const auto &selected) {
                    const auto sum = detail::sum_row<scalar_mask>(
                        row, selected, seed);
                    if constexpr (keepdims) {
                        fill<core::Backend::NATIVE>(out, sum);
                    } else {
                        out = sum;
                    }
                }, rows, out_rows, masks);
        };

        const auto dest = core::to_mdspan(result);
        if constexpr (reduced.size() == rank &&
                      policy != core::AliasMode::ALWAYS_COPY) {
            // The only write follows the final read, even with overlapping out.
            run(values, dest, mask);
        } else {
            core::detail::with_safe_ios<false, policy, true>(
                std::integer_sequence<bool, true, false, true>{}, run, values,
                dest, mask);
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
