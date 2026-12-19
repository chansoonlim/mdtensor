/**
 * @file
 * @brief Shared NaN-aware maximum and minimum reduction.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

#include "../../creation/full_like.hpp"
#include "../../logic/all.hpp"
#include "../../logic/isnan.hpp"
#include "../../util/fill.hpp"

namespace mdtensor::detail {

// Return whether the slice has a representable result. Check the mask
// before reading value, which can be indeterminate in a masked position.
template <bool maximum, typename calc_t>
constexpr bool update_nan_extreme(const auto &value, auto &best, bool ready,
                                  const auto &selected) {
    if constexpr (!core::nullopt_t_c<decltype(selected)>) {
        if (!static_cast<bool>(selected)) {
            return ready;
        }
    }

    if (is_nan(value)) {
        if constexpr (core::floating_c<calc_t>) {
            if (!ready) {
                best = static_cast<calc_t>(value);
                return true;
            }
        }
        return ready;
    }

    const auto x = static_cast<calc_t>(value);
    if (!ready || is_nan(best) ||
        (maximum ? x > static_cast<calc_t>(best)
                 : x < static_cast<calc_t>(best))) {
        best = x;
    }
    return true;
}

template <bool maximum, typename dtype, bool keepdims, core::Backend backend,
          core::AliasMode mode, typename Axes, typename out_t,
          typename initial_t, typename where_t>
[[nodiscard]] constexpr auto nan_extreme(const auto &in, Axes axes, out_t &&out,
                                         const initial_t &initial,
                                         const where_t &where) {
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    static_cast<void>(core::broadcast_to(mask, values.extents()));

    using calc_t = core::calc_type_t<dtype, decltype(values)>;
    constexpr bool seeded = !core::nullopt_t_c<initial_t>;
    constexpr auto policy = core::alias_mode_v<out_t, mode>;

    // A zero-length reduced axis needs an initial. An empty batch of
    // nonempty slices, e.g. (0, 3) reduced on axis 1, is valid.
    constexpr auto rank = decltype(values)::rank();
    if constexpr (!seeded && rank > 0) {
        constexpr auto reduced =
            core::get_sorted_axes<rank>(Axes{}, std::less<>{});
        if ((Axes::size() == 0 && values.size() == 0) ||
            std::any_of(reduced.begin(), reduced.end(),
                        [&](auto axis) { return values.extent(axis) == 0; })) {
            throw std::runtime_error("Empty reduction axis without initial.");
        }
    }

    if constexpr (seeded && core::integral_c<calc_t> &&
                  core::floating_tensor_c<initial_t>) {
        if (!core::batch_while([](const auto &v) { return !is_nan(v); },
                               std::integer_sequence<bool, true>{}, initial)) {
            throw std::invalid_argument(
                "NaN initial cannot be represented by an integer.");
        }
    }

    auto result = core::resolve_reduced_output<calc_t, keepdims>(
        core::forward_output<out_t>(out), axes, core::extents<std::uint8_t>{},
        values);

    if constexpr (seeded ||
                  (core::floating_c<calc_t> && core::nullopt_t_c<where_t>)) {
        // Each slice has a seed or at least one selected floating result.
        // Initialize the output only after staging overlapping inputs.
        core::detail::reduce_masked<keepdims, backend, policy>(
            [&] {
                if constexpr (seeded) {
                    static_cast<void>(full<calc_t, backend, policy>(
                        core::to_mdspan(result).extents(), initial, result));
                } else {
                    constexpr auto nan =
                        std::numeric_limits<calc_t>::quiet_NaN();
                    fill<backend>(result, nan);
                }
            },
            [](const auto &x, auto &best, const auto &use) {
                update_nan_extreme<maximum, calc_t>(x, best, true, use);
            },
            axes, std::integer_sequence<bool, true, false, true>{}, values,
            result, mask);
    } else {
        // An unseeded mask can select no values. An integral result cannot
        // use NaN as a sentinel, even when the floating input is unmasked.
        auto initialized = full_like<bool, backend>(result, false);
        core::detail::reduce_masked<keepdims, backend, policy>(
            [] {},
            [](const auto &x, auto &best, auto &ready, const auto &use) {
                ready =
                    update_nan_extreme<maximum, calc_t>(x, best, ready, use);
            },
            axes, std::integer_sequence<bool, true, false, false, true>{},
            values, result, core::detail::scratch_output{initialized}, mask);
        if (!all(initialized)) {
            throw std::runtime_error(
                maximum ? "mdtensor::nanmax: no value for a reduction slice."
                        : "mdtensor::nanmin: no value for a reduction slice.");
        }
    }
    return result;
}

} // namespace mdtensor::detail
