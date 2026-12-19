/**
 * @file
 * @brief Shared extreme reductions with optional NaN filtering.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../../logic/all.hpp"
#include "../maximum.hpp"
#include "../minimum.hpp"
#include "reduction.hpp"

namespace mdtensor::detail {

template <bool maximum, bool ignore_nan, typename Calc>
constexpr bool update_extreme(const auto &value, auto &best, bool ready,
                              const auto &selected) {
    if (!core::detail::where_enabled(selected)) {
        return ready;
    }
    if constexpr (ignore_nan) {
        // A selected NaN can initialize a floating slice, never an integer.
        if (is_nan(value)) {
            if constexpr (core::floating_c<Calc>) {
                if (!ready) {
                    best = static_cast<Calc>(value);
                }
                return true;
            }
            return ready;
        }
    }

    const auto x = static_cast<Calc>(value);
    if (!ready) {
        best = x;
    } else if constexpr (ignore_nan) {
        // nanmin/nanmax retain the first equal value, including signed zero.
        if (is_nan(best) || (maximum ? x > static_cast<Calc>(best)
                                     : x < static_cast<Calc>(best))) {
            best = x;
        }
    } else if constexpr (maximum) {
        ufunc::maximum_ufunc<Calc>(best, x, best, std::nullopt);
    } else {
        ufunc::minimum_ufunc<Calc>(best, x, best, std::nullopt);
    }
    return true;
}

template <bool maximum, bool ignore_nan, typename Calc>
[[nodiscard]] constexpr Calc extreme_identity() {
    using limits = std::numeric_limits<Calc>;
    if constexpr (core::floating_c<Calc> && ignore_nan) {
        return limits::quiet_NaN();
    } else if constexpr (limits::has_infinity) {
        return maximum ? -limits::infinity() : limits::infinity();
    } else {
        return maximum ? limits::lowest() : limits::max();
    }
}

template <bool maximum, bool ignore_nan, typename dtype, bool keepdims,
          core::Backend backend, core::AliasMode mode, typename Axes,
          typename out_t, typename initial_t, typename where_t>
[[nodiscard]] constexpr auto reduce_extreme(const auto &in, Axes axes,
                                            out_t &&out,
                                            const initial_t &initial,
                                            const where_t &where) {
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    using value_t = typename decltype(values)::value_type;
    using calc_t = core::calc_type_t<dtype, decltype(values)>;
    constexpr bool seeded = !core::nullopt_t_c<initial_t>;
    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    validate_reduction<calc_t, ignore_nan>(values, mask, initial);

    // An empty reduced axis needs a seed, even if there are no output
    // elements. An empty batch of nonempty slices is fine.
    if constexpr (!seeded) {
        constexpr auto reduced =
            core::detail::reduction_axes<decltype(values)::rank(), true>(axes);
        if (std::any_of(reduced.begin(), reduced.end(),
                        [&](auto axis) { return values.extent(axis) == 0; })) {
            throw std::runtime_error("Empty reduction axis without initial.");
        }
    }

    auto result = core::resolve_reduced_output<calc_t, keepdims>(
        core::forward_output<out_t>(out), axes, core::extents<std::uint8_t>{},
        values);

    // Only unseeded masks and all-NaN slices with integer output need a
    // readiness flag. Otherwise an identity replaces the entire flag array.
    constexpr bool can_skip_all = ignore_nan && core::integral_c<calc_t> &&
                                  core::floating_tensor_c<decltype(values)>;
    constexpr bool needs_flags =
        !seeded && (can_skip_all || !core::nullopt_t_c<where_t>);
    // A rejected slice must leave every supplied output unchanged. Reuse
    // the per-slice flag storage for a preflight instead of staging a full
    // output. Owned results can check their flags after a single pass.
    constexpr bool preflight = needs_flags && !core::nullopt_t_c<out_t> &&
                               decltype(core::to_mdspan(result))::rank() != 0;
    const auto check_slices = [](const auto &ready) {
        if (!all(ready)) {
            throw std::runtime_error(
                "No value for a reduction slice without initial.");
        }
    };
    if constexpr (preflight) {
        auto ready = full_like<bool, backend>(result, false);
        core::detail::reduce_masked<keepdims, backend, core::AliasMode::NO_ALIAS>(
            [] {},
            [](const auto &x, auto &seen, const auto &use) {
                if (seen || !core::detail::where_enabled(use)) {
                    return;
                }
                if constexpr (can_skip_all) {
                    if (is_nan(static_cast<value_t>(x))) {
                        return;
                    }
                }
                seen = true;
            },
            axes, std::integer_sequence<bool, true, false, true>{}, values,
            ready, mask);
        check_slices(ready);
    }

    with_accumulator<calc_t, backend>(result, [&](auto &acc) {
        if constexpr (!needs_flags || preflight) {
            core::detail::reduce_masked<keepdims, backend, policy>(
                [&] {
                    if constexpr (seeded) {
                        static_cast<void>(full<calc_t, backend, policy>(
                            core::to_mdspan(acc).extents(), initial, acc));
                    } else {
                        fill<backend>(
                            acc, extreme_identity<maximum, ignore_nan, calc_t>());
                    }
                },
                [](const auto &x, auto &best, const auto &use) {
                    update_extreme<maximum, ignore_nan, calc_t>(
                        static_cast<value_t>(x), best, true, use);
                },
                axes, std::integer_sequence<bool, true, false, true>{}, values,
                acc, mask);
        } else {
            auto initialized = full_like<bool, backend>(acc, false);
            core::detail::reduce_masked<keepdims, backend, policy>(
                [] {},
                [](const auto &x, auto &best, auto &ready, const auto &use) {
                    ready = update_extreme<maximum, ignore_nan, calc_t>(
                        static_cast<value_t>(x), best, ready, use);
                },
                axes, std::integer_sequence<bool, true, false, false, true>{},
                values, acc, core::detail::scratch_output{initialized}, mask);
            check_slices(initialized);
        }
    });
    return result;
}

} // namespace mdtensor::detail
