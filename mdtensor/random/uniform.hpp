/**
 * @file
 * @brief Uniform random distribution utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../core/base/checked_cast.hpp"
#include "rand.hpp"

namespace mdtensor::random {
namespace ufunc {

template <typename dtype = void>
constexpr void uniform_ufunc(core::arithmetic_c auto &&out,
                             core::arithmetic_c auto &&low,
                             core::arithmetic_c auto &&high, auto &&engine) {
    using calc_t = core::floating_calc_type_t<dtype, decltype(out),
                                              decltype(low), decltype(high)>;

    // Either bound can be the output element itself.
    calc_t sample{};
    rand_ufunc<calc_t>(sample, std::forward<decltype(engine)>(engine));
    out = static_cast<calc_t>(low) +
          (static_cast<calc_t>(high) - static_cast<calc_t>(low)) * sample;
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          typename shape_t = core::extents<std::uint8_t>,
          typename low_t = value_t, typename high_t = value_t,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
uniform(shape_t &&shape = shape_t{}, low_t &&low = low_t{0},
        high_t &&high = high_t{1}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds =
        core::to_const_mdspan(std::forward<decltype(low)>(low));
    const auto high_mds =
        core::to_const_mdspan(std::forward<decltype(high)>(high));

    // Rank zero is the existing omitted-size sentinel. An explicit
    // size must be the output shape, even along singleton dimensions.
    const auto size = core::to_extents(shape);
    const auto grid = core::broadcast_extents(size, low_mds.extents(),
                                              high_mds.extents());
    if constexpr (decltype(size)::rank() != 0) {
        if (!core::is_same_extents(size, grid)) {
            throw std::invalid_argument("uniform bounds expand the size");
        }
    }

    // A finite pair can still have a nonrepresentable interval width.
    const auto valid = [](const auto &lo, const auto &hi) {
        const auto fits = [](auto x) {
            if constexpr (core::floating_c<decltype(x)>) {
                using limits = std::numeric_limits<value_t>;
                return core::is_finite_value(x) && x >= limits::lowest() &&
                       x <= limits::max();
            } else {
                return true;
            }
        };
        if (!fits(lo) || !fits(hi) || core::cmp_greater(lo, hi)) {
            return false;
        }
        const auto a = static_cast<value_t>(lo);
        const auto b = static_cast<value_t>(hi);
        return core::is_finite_value(static_cast<value_t>(b - a));
    };
    if (!core::batch_while(valid, low_mds, high_mds)) {
        throw std::invalid_argument(
            "uniform requires a finite nonnegative range");
    }

    auto out_md = core::resolve_output<value_t>(
        core::forward_output<out_t>(out), grid);

    auto engine = generator::EngineWrapper<EngineType>{seed.value};

    core::elementwise_batch<core::Backend::NATIVE, core::alias_mode_v<out_t>>(
        [&](auto &&...elems) {
            ufunc::uniform_ufunc<value_t>(
                std::forward<decltype(elems)>(elems)..., engine);
        },
        std::integer_sequence<bool, false, true, true>{}, out_md, low_mds,
        high_mds);

    return out_md;
}

} // namespace mdtensor::random
