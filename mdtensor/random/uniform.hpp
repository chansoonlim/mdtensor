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

namespace detail {

// Scalar bounds are shared by all draws. Choose the arithmetic once
// for the interval, and keep the ordinary generator loop branch-free.
template <std::floating_point F>
constexpr void with_uniform_interval(auto low, auto high, auto run) {
    const auto a = core::detail::fp_cast<F>(low);
    const auto b = core::detail::fp_cast<F>(high);
    if constexpr (core::detail::binary_float<F>) {
        // Nonzero draws have at most digits bits after the binary point.
        constexpr auto limit = std::numeric_limits<F>::min() * F{0x1p64};
        using core::detail::fp_magnitude;
        if (!std::is_constant_evaluated() &&
            fp_magnitude(a) < fp_magnitude(limit) &&
            (core::detail::subnormal(a) ||
             fp_magnitude(b) < fp_magnitude(limit))) {
            const auto width = core::detail::fp_sum(b, -a);
            run([=](F sample) {
                return core::detail::fp_sum(
                    a, core::detail::fp_product(width, sample));
            });
            return;
        }
    }
    const auto width = b - a;
    run([=](F sample) { return a + width * sample; });
}

template <std::floating_point F>
constexpr void uniform_draw(auto &&out, auto &engine, const auto &interval) {
    F sample{};
    rand_ufunc<F>(sample, engine);
    using dst_t = std::remove_cvref_t<decltype(out)>;
    out = core::detail::fp_cast<dst_t>(interval(sample));
}

} // namespace detail

template <typename dtype = void>
constexpr void uniform_ufunc(core::arithmetic_c auto &&out,
                             core::arithmetic_c auto &&low,
                             core::arithmetic_c auto &&high, auto &&engine) {
    using calc_t = core::floating_calc_type_t<dtype, decltype(out),
                                              decltype(low), decltype(high)>;

    // Either bound can be the output element itself.
    detail::with_uniform_interval<calc_t>(low, high, [&](auto interval) {
        detail::uniform_draw<calc_t>(out, engine, interval);
    });
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          core::shape_c shape_t = core::extents<std::uint8_t>,
          core::readable_operand_c low_t = value_t,
          core::readable_operand_c high_t = value_t,
          mdtensor::detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
uniform(shape_t &&shape = shape_t{}, low_t &&low = low_t{0},
        high_t &&high = high_t{1}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds = core::detail::kernel_input(low);
    const auto high_mds = core::detail::kernel_input(high);

    // Rank zero is the existing omitted-size sentinel. An explicit
    // size must be the output shape, even along singleton dimensions.
    const auto size = core::to_extents(shape);
    const auto grid =
        core::broadcast_extents(size, low_mds.extents(), high_mds.extents());
    if constexpr (decltype(size)::rank() != 0) {
        if (!core::is_same_extents(size, grid)) {
            throw std::invalid_argument("uniform bounds expand the size");
        }
    }

    // The validated size fixes singleton axes even when a dynamic
    // bound can broadcast. Retain stronger static information from the
    // grid for dynamic size axes, as well as its widened index type.
    const auto result = [&] {
        using Size = decltype(size);
        using Grid = decltype(grid);
        if constexpr (Size::rank() == 0) {
            return grid;
        } else if constexpr (Size::rank() != Grid::rank()) {
            // A higher-rank bound has already failed the size check.
            return size;
        } else {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return core::extents<typename Grid::index_type,
                                     (Size::static_extent(I) == core::dyn
                                          ? Grid::static_extent(I)
                                          : Size::static_extent(I))...>{
                    size.extent(I)...};
            }(std::make_index_sequence<Size::rank()>{});
        }
    }();
    if constexpr (!core::nullopt_t_c<out_t>)
        core::assert_same_extents(core::to_mdspan(out).extents(), result);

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
        const auto a = core::detail::fp_cast<value_t>(lo);
        const auto b = core::detail::fp_cast<value_t>(hi);
        return core::is_finite_value(static_cast<value_t>(b - a));
    };
    const auto generate = [&](const auto &first_view, const auto &last_view) {
        if (!core::batch_while(valid, first_view, last_view)) {
            throw std::invalid_argument(
                "uniform requires a finite nonnegative range");
        }

        auto out_md = core::resolve_output<value_t>(
            core::forward_output<out_t>(out), result);

        // A statically expanding bound has already failed the size check.
        if constexpr (!core::is_always_different_extents<decltype(result),
                                                         decltype(grid)>()) {
            auto engine = generator::EngineWrapper<EngineType>{seed.value};
            if constexpr (decltype(low_mds)::rank() == 0 &&
                          decltype(high_mds)::rank() == 0) {
                ufunc::detail::with_uniform_interval<value_t>(
                    first_view(), last_view(), [&](auto interval) {
                        core::batch(
                            [&](auto &dst) {
                                ufunc::detail::uniform_draw<value_t>(
                                    dst, engine, interval);
                            },
                            out_md);
                    });
            } else {
                constexpr auto mode = core::alias_mode_v<out_t>;
                core::elementwise_batch<core::Backend::NATIVE, mode>(
                    [&](auto &&...elems) {
                        ufunc::uniform_ufunc<value_t>(
                            std::forward<decltype(elems)>(elems)..., engine);
                    },
                    std::integer_sequence<bool, false, true, true>{}, out_md,
                    first_view, last_view);
            }
        }
        return out_md;
    };
    return core::detail::with_stable_inputs(low_mds, high_mds, generate);
}

} // namespace mdtensor::random
