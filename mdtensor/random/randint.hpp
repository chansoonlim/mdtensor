/**
 * @file
 * @brief Random integer generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <random>
#include <stdexcept>
#include <tuple>

#include "../core/base/checked_cast.hpp"
#include "../creation/detail/arguments.hpp"
#include "../creation/empty.hpp"
#include "generator/generator.hpp"
#include "seed.hpp"

namespace mdtensor::random {

using default_random_engine_t = std::mt19937_64;

namespace detail {

// Store the last drawable value. Check the original bound before narrowing
// so that, for example, uint8_t can draw from [255, 256).
template <std::integral T, bool upper>
[[nodiscard]] constexpr T randint_bound(core::arithmetic_c auto x) {
    using limits = std::numeric_limits<T>;
    if constexpr (core::integral_c<decltype(x)>) {
        if constexpr (upper) {
            if (core::cmp_greater(x, limits::max()) &&
                static_cast<std::uintmax_t>(x) - 1 ==
                    static_cast<std::uintmax_t>(limits::max())) {
                return limits::max();
            }
        }
        if (core::cmp_less(x, limits::lowest()) ||
            core::cmp_greater(x, limits::max())) {
            throw std::invalid_argument("randint bound is outside dtype range");
        }
    } else {
        if constexpr (upper) {
            constexpr auto end = core::integer_limit_v<T, decltype(x)>;
            if (x >= end && x - end < 1 && (!core::bool_c<T> || x == end)) {
                return limits::max();
            }
        }
        if (!core::integer_castable<T>(x) ||
            (core::bool_c<T> && core::detail::truth(x) && x != 1)) {
            throw std::invalid_argument("Invalid floating randint bound");
        }
    }

    const T value = static_cast<T>(x);
    if constexpr (upper) {
        if (value == limits::lowest()) {
            throw std::invalid_argument("randint upper bound is too small");
        }
        return static_cast<T>(value - 1);
    } else {
        return value;
    }
}

template <std::integral T>
[[nodiscard]] constexpr auto randint_interval(const auto &low,
                                              const auto &high) {
    const auto bounds = [](auto start, auto stop) {
        return std::pair{randint_bound<T, false>(start),
                         randint_bound<T, true>(stop)};
    };
    if constexpr (core::nullopt_t_c<decltype(high)>) {
        return bounds(0, low);
    } else if constexpr (core::nullopt_t_c<decltype(low)>) {
        return bounds(std::numeric_limits<T>::lowest(), high);
    } else {
        return bounds(low, high);
    }
}

} // namespace detail

namespace ufunc {

template <typename dtype = void>
constexpr void randint_ufunc(core::integral_c auto &&out, auto &&low,
                             auto &&high, auto &&engine) {
    using calc_t =
        core::calc_type_t<dtype, decltype(out), decltype(low), decltype(high)>;

    if constexpr (core::nullopt_t_c<decltype(low)> &&
                  core::nullopt_t_c<decltype(high)>) {
        out = engine.template get<calc_t>();
    } else {
        const auto [first, last] =
            mdtensor::random::detail::randint_interval<calc_t>(low, high);
        out = engine.get_closed(first, last);
    }
}

} // namespace ufunc

namespace detail {

// NumPy 2.3.5 randint consumes the first prod(size) intervals in C
// order when broadcasting the bounds would expand an explicit size.
// Walk the grid without materializing it. Stage overlapping inputs before
// reading the prefix, including when a shifted view is the destination.
template <core::AliasMode Mode, class Grid>
constexpr void randint_prefix(auto &draw, const Grid &grid, auto out,
                              const auto &low, const auto &high) {
    const auto fill = [&](const auto &dst, const auto &lo, const auto &hi) {
        const auto a = core::broadcast_to(lo, grid);
        const auto b = core::broadcast_to(hi, grid);
        std::array<typename Grid::index_type, Grid::rank()> pos{};
        core::batch(
            [&](auto &&value) {
                std::apply([&](auto... i) { draw(value, a(i...), b(i...)); },
                           pos);
                for (auto d = Grid::rank(); d-- > 0;) {
                    if (++pos[d] < grid.extent(d)) {
                        break;
                    }
                    pos[d] = 0;
                }
            },
            dst);
    };
    core::detail::with_safe_ios<false, Mode>(
        std::integer_sequence<bool, false, true, true>{}, fill, out, low, high);
}

template <class T>
concept optional_bound = core::nullopt_t_c<T> || core::readable_operand_c<T>;

} // namespace detail

template <std::integral value_t = int,
          typename EngineType = default_random_engine_t,
          core::shape_c shape_t = core::extents<std::uint8_t>,
          detail::optional_bound low_t = std::nullopt_t,
          detail::optional_bound high_t = std::nullopt_t,
          mdtensor::detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
randint(shape_t &&shape = shape_t{}, low_t &&low = low_t{std::nullopt},
        high_t &&high = high_t{std::nullopt}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds = core::detail::kernel_input(low);
    const auto high_mds = core::detail::kernel_input(high);

    constexpr bool bounded =
        !(core::nullopt_t_c<low_t> && core::nullopt_t_c<high_t>);
    using L = typename decltype(low_mds)::extents_type;
    using H = typename decltype(high_mds)::extents_type;
    const auto size = core::broadcast_extents(core::to_extents(shape));
    using Size = decltype(size);
    constexpr bool infer = Size::rank() == 0;
    // NumPy randint accepts an explicit empty size without inspecting
    // the interval grid. Keep output validation even on this path.
    if constexpr (!infer) {
        if (core::extents_size(size) == 0) {
            return core::resolve_output<value_t>(
                core::forward_output<out_t>(out), size);
        }
    }
    if constexpr (core::always_cannot_broadcast_extents<Size, L, H>()) {
        throw std::invalid_argument("Incompatible randint size");
    } else {
        const auto grid = core::broadcast_extents(size, low_mds.extents(),
                                                  high_mds.extents());
        const auto result = [&] {
            if constexpr (infer)
                return grid;
            else
                return size;
        }();
        if (!infer && core::extents_size(grid) == 0) {
            throw std::invalid_argument("Empty randint interval grid");
        }

        if constexpr (!core::nullopt_t_c<out_t>)
            core::assert_same_extents(core::to_mdspan(out).extents(), result);

        const auto generate = [&](const auto &lo_view, const auto &hi_view) {
            // Validate the broadcast grid before writing any output.
            if constexpr (bounded) {
                const auto valid = [](const auto &lo, const auto &hi) {
                    const auto [first, last] =
                        detail::randint_interval<value_t>(lo, hi);
                    return first <= last;
                };
                if (!core::batch_while(valid, lo_view, hi_view)) {
                    throw std::invalid_argument("randint requires low < high");
                }
            }

            auto out_md = core::resolve_output<value_t>(
                core::forward_output<out_t>(out), result);
            auto engine = generator::EngineWrapper<EngineType>{seed.value};
            const auto draw = [&](auto &&...elems) {
                ufunc::randint_ufunc<value_t>(
                    std::forward<decltype(elems)>(elems)..., engine);
            };
            constexpr auto mode = core::alias_mode_v<out_t>;
            if constexpr (!core::is_always_different_extents<
                              decltype(result), decltype(grid)>()) {
                if (core::is_same_extents(result, grid)) {
                    core::elementwise_batch<core::Backend::NATIVE, mode>(
                        draw, std::integer_sequence<bool, false, true, true>{},
                        out_md, lo_view, hi_view);
                    return out_md;
                }
            }
            if constexpr (!infer && (L::rank() != 0 || H::rank() != 0)) {
                detail::randint_prefix<mode>(
                    draw, grid, core::to_mdspan(out_md), lo_view, hi_view);
            }
            return out_md;
        };
        return core::detail::with_stable_inputs(low_mds, high_mds, generate);
    }
}

} // namespace mdtensor::random
