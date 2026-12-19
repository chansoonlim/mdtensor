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
    if (n > 128) {
        const std::size_t mid = n / 2 / 8 * 8;
        return pairwise_sum<Calc>(data, mid) +
               pairwise_sum<Calc>(data + mid, n - mid);
    }
    std::size_t i = 0;
    Calc total{};
    if (n >= 8) {
        std::array<Calc, 8> part{};
        for (; i + part.size() <= n; i += part.size()) {
            for (std::size_t j = 0; j < part.size(); ++j) {
                part[j] += static_cast<Calc>(data[i + j]);
            }
        }
        total = ((part[0] + part[1]) + (part[2] + part[3])) +
                ((part[4] + part[5]) + (part[6] + part[7]));
    }
    for (; i < n; ++i) {
        total += static_cast<Calc>(data[i]);
    }
    return total;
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
    constexpr bool full_sum = reduced.size() == rank;
    constexpr bool last = reduced.size() == 1 && reduced[0] == rank - 1;
    if constexpr (core::floating_c<calc_t> && (full_sum || last) &&
                  core::arithmetic_or_nullopt_t_c<initial_t> &&
                  core::arithmetic_or_nullopt_t_c<where_t> &&
                  core::detail::direct_view<view_t> &&
                  core::is_always_c_contiguous<view_t>()) {
        // Capture scalar arguments before writing a possibly overlapping out.
        calc_t seed{};
        if constexpr (!core::nullopt_t_c<initial_t>) {
            seed = static_cast<calc_t>(initial);
        }
        if (!core::detail::where_enabled(where)) {
            fill<backend>(result, seed);
        } else if constexpr (full_sum) {
            // The only write follows the final read, even with overlapping out.
            const auto run = [seed](const auto &input, auto &&dest) {
                const auto total = detail::pairwise_sum<calc_t>(
                    input.data_handle(), core::extents_size(input.extents()));
                fill<backend>(dest, seed + total);
            };
            if constexpr (policy == core::AliasMode::ALWAYS_COPY) {
                core::detail::with_safe_ios<false, policy>(
                    std::integer_sequence<bool, true, false>{}, run, values,
                    result);
            } else {
                run(values, result);
            }
        } else {
            // Each row is contiguous. Stage overlapping inputs before the
            // first row writes into a later row, including with keepdims.
            core::batch<backend, policy>(
                [seed](const auto &row, auto &&dest) {
                    const auto total = detail::pairwise_sum<calc_t>(
                        row.data_handle(), row.extent(0));
                    if constexpr (keepdims) {
                        dest(0) = seed + total;
                    } else {
                        dest = seed + total;
                    }
                },
                std::index_sequence<1, keepdims ? 1 : 0>{},
                std::integer_sequence<bool, true, false>{}, values, result);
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
