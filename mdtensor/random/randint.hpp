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

#include "../creation/empty.hpp"
#include "generator/generator.hpp"
#include "seed.hpp"

namespace mdtensor::random {

using default_random_engine_t = std::mt19937_64;

namespace ufunc {

template <typename dtype = void>
constexpr void randint_ufunc(core::integral_c auto &&out, auto &&low,
                             auto &&high, auto &&engine) {
    using calc_t =
        core::calc_type_t<dtype, decltype(out), decltype(low), decltype(high)>;

    static_assert(std::is_integral_v<calc_t>,
                  "randint_ufunc requires integral calculation type.");

    constexpr bool has_low =
        !core::nullopt_t_c<std::remove_cvref_t<decltype(low)>>;
    constexpr bool has_high =
        !core::nullopt_t_c<std::remove_cvref_t<decltype(high)>>;

    const auto draw = [&](const auto &first, const auto &last) {
        if constexpr (core::bool_c<calc_t>) {
            return core::cmp_equal(first, 1) ||
                   (core::cmp_equal(last, 2) && engine.template get<bool>());

        } else {
            return engine.template get_bounded<calc_t>(
                static_cast<calc_t>(first), static_cast<calc_t>(last));
        }
    };

    if constexpr (has_low && has_high) {
        out = draw(low, high);

    } else if constexpr (has_low) {
        out = draw(0, low);

    } else if constexpr (has_high) {
        out = draw(std::numeric_limits<calc_t>::lowest(), high);

    } else {
        out = engine.template get<calc_t>();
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

    if constexpr (core::bool_c<value_t> &&
                  !(core::nullopt_t_c<low_t> && core::nullopt_t_c<high_t>)) {
        const auto valid = [](const auto &lo, const auto &hi) {
            const auto is_upper = [](const auto &x) {
                return core::cmp_equal(x, 1) || core::cmp_equal(x, 2);
            };

            if constexpr (core::nullopt_t_c<decltype(lo)>) {
                return is_upper(hi);

            } else if constexpr (core::nullopt_t_c<decltype(hi)>) {
                return is_upper(lo);

            } else {
                return (core::cmp_equal(lo, 0) && is_upper(hi)) ||
                       (core::cmp_equal(lo, 1) && core::cmp_equal(hi, 2));
            }
        };

        if (!core::batch_while(valid, low_mds, high_mds)) {
            throw std::invalid_argument(
                "randint<bool> requires integer bounds 0 <= low < high <= 2");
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
