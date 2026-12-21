/**
 * @file
 * @brief NaNs tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "full.hpp"

namespace mdtensor {

template <core::floating_c value_t = double, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(P policy,
                                  detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full<value_t>(policy, std::forward<decltype(shape)>(shape),
                                   std::numeric_limits<value_t>::quiet_NaN(),
                                   std::forward<out_t>(out));
}

template <core::floating_c value_t = double,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::nans<value_t>(exec::default_policy,
                                   std::forward<decltype(shape)>(shape),
                                   std::forward<out_t>(out));
}

} // namespace mdtensor
