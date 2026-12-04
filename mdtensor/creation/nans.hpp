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

template <core::floating_point_c value_t = double,
          core::Backend backend = core::Backend::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return full<value_t, backend>(std::forward<decltype(shape)>(shape),
                                  std::numeric_limits<value_t>::quiet_NaN(),
                                  std::forward<decltype(out)>(out));
}

} // namespace mdtensor
