/**
 * @file
 * @brief Linspace utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../manipulation/transpose.hpp"

namespace mdtensor {
namespace detail {

template <typename calc_t, core::mdspan_c view_t>
constexpr void linspace_impl(calc_t first, calc_t last, const view_t &samples,
                             bool endpoint) {
    using index_t = typename view_t::index_type;
    const index_t num = samples.extent(0);
    if (num == 1) {
        samples(0) = first;
        return;
    }

    const index_t intervals = endpoint ? num - 1 : num;
    const calc_t divisor = static_cast<calc_t>(intervals);
    const calc_t delta = last - first;
    const calc_t step = delta / divisor;

    // Index each sample independently of previous writes and the output dtype.
    // If step underflows, scale the index before multiplying by delta.
    for (index_t i = 0; i < intervals; ++i) {
        const auto index = static_cast<calc_t>(i);
        const calc_t offset = step == 0 ? (index / divisor) * delta
                                        : index * step;
        samples(i) = first + offset;
    }
    if (endpoint) {
        samples(intervals) = last;
    }
}

} // namespace detail

template <std::int64_t axis = 0, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(auto &&shape, auto &&start, auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    static_assert(exts_t::rank() == 1,
                  "The extents for linspace must be a 1D tensor.");

    const auto start_mds =
        core::to_const_mdspan(std::forward<decltype(start)>(start));
    const auto stop_mds =
        core::to_const_mdspan(std::forward<decltype(stop)>(stop));
    const auto bexts = core::get_broadcast_extents(
        std::index_sequence<0, 0>{}, start_mds, stop_mds);

    constexpr auto rank = decltype(bexts)::rank();
    constexpr auto baxis =
        static_cast<std::size_t>(core::bounding_index(axis, rank));

    using calc_t = core::floating_calc_type_t<dtype, decltype(start_mds),
                                              decltype(stop_mds)>;

    auto out_md = core::resolve_output<calc_t>(
        core::forward_output<out_t>(out),
        core::compose_extents(core::slice_extents_from_left<baxis>(bexts), exts,
                              core::slice_extents_from_right<rank - baxis>(bexts)));

    if (out_md.size() == 0) {
        return out_md;
    }

    // Move the sample axis to the end of a view. Each batch item now writes
    // one line, without allocating tensors for the difference and step.
    const auto lines = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        if constexpr (baxis == rank) {
            return core::to_output_mdspan(out_md);
        } else {
            return mdtensor::transpose(
                out_md, std::index_sequence<(Is < baxis ? Is : Is + 1)...,
                                            baxis>{});
        }
    }(std::make_index_sequence<rank>{});

    constexpr auto policy = core::alias_mode_v<out_t>;
    core::batch<backend, policy>(
        [endpoint](const auto &a, const auto &b, const auto &line) {
            detail::linspace_impl(static_cast<calc_t>(a),
                                  static_cast<calc_t>(b), line, endpoint);
        },
        std::index_sequence<0, 0, 1>{},
        std::integer_sequence<bool, true, true, false>{}, start_mds, stop_mds,
        lines);

    return out_md;
}

template <std::size_t num, std::int64_t axis = 0, typename dtype = void,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(auto &&start, auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return linspace<axis, dtype, backend>(
        core::extents<std::size_t, num>{}, std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint,
        std::forward<decltype(out)>(out));
}

} // namespace mdtensor
