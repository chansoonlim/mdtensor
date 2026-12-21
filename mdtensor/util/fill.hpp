/**
 * @file
 * @brief Fill utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../core/base/checked_cast.hpp"
#include "../core/base/floating.hpp"
#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

constexpr void fill_ufunc(core::arithmetic_c auto &out,
                          const core::arithmetic_c auto &val) {
    using T = std::remove_cvref_t<decltype(out)>;
    if constexpr (core::bool_c<T>)
        out = core::detail::truth(val);
    else if constexpr (core::integral_c<T> && core::floating_c<decltype(val)>)
        out = core::checked_integer_cast<T>(val);
    else if constexpr (core::integral_c<T>) {
        using limits = std::numeric_limits<T>;
        if (core::cmp_less(val, limits::lowest()) ||
            core::cmp_greater(val, limits::max()))
            throw std::invalid_argument("Integer fill value out of range");
        out = static_cast<T>(val);
    } else
        out = core::detail::fp_cast<T>(val);
}

} // namespace ufunc

template <core::policy_c P>
constexpr void fill(P, core::ufunc_destination_c auto &&out,
                    const core::arithmetic_c auto val) {
    const auto out_mds =
        core::to_output_mdspan(core::forward_output<decltype(out)>(out));

    // Convert once, before any writes or parallel execution.
    typename decltype(out_mds)::value_type value{};
    ufunc::fill_ufunc(value, val);
    core::batch<P::backend>([&](auto &dst) { dst = value; }, out_mds);
}

constexpr void fill(core::ufunc_destination_c auto &&out,
                    const core::arithmetic_c auto val) {
    mdtensor::fill(exec::default_policy, std::forward<decltype(out)>(out), val);
}

} // namespace mdtensor
