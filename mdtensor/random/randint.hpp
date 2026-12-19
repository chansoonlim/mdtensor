/**
 * @file
 * @brief Random integer generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <random>
#include <stdexcept>

#include "../core/base/checked_cast.hpp"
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
            (core::bool_c<T> && x != 0 && x != 1)) {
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

template <std::integral value_t = int,
          typename EngineType = default_random_engine_t,
          typename shape_t = core::extents<std::uint8_t>,
          typename low_t = std::nullopt_t, typename high_t = std::nullopt_t,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
randint(shape_t &&shape = shape_t{}, low_t &&low = low_t{std::nullopt},
        high_t &&high = high_t{std::nullopt}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds =
        core::to_const_mdspan(std::forward<decltype(low)>(low));
    const auto high_mds =
        core::to_const_mdspan(std::forward<decltype(high)>(high));

    // Validate the broadcast interval grid once before writing any output.
    if constexpr (!(core::nullopt_t_c<low_t> && core::nullopt_t_c<high_t>)) {
        const auto valid = [](const auto &lo, const auto &hi) {
            const auto [first, last] =
                detail::randint_interval<value_t>(lo, hi);
            return first <= last;
        };
        if (!core::batch_while(valid, low_mds, high_mds)) {
            throw std::invalid_argument("randint requires low < high");
        }
    }

    auto out_md = core::resolve_output<value_t>(
        core::forward_output<out_t>(out),
        core::get_broadcast_extents(
            std::index_sequence<0, 0, 0>{},
            core::to_extents(std::forward<decltype(shape)>(shape)),
            low_mds.extents(), high_mds.extents()));

    auto engine = generator::EngineWrapper<EngineType>{seed.value};

    core::elementwise_batch<core::Backend::NATIVE, core::alias_mode_v<out_t>>(
        [&](auto &&...elems) {
            ufunc::randint_ufunc<value_t>(
                std::forward<decltype(elems)>(elems)..., engine);
        },
        std::integer_sequence<bool, false, true, true>{}, out_md, low_mds,
        high_mds);

    return out_md;
}

} // namespace mdtensor::random
