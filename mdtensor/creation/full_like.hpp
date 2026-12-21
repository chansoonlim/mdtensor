/**
 * @file
 * @brief Full-like creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "full.hpp"

namespace mdtensor {

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full_like(P policy,
                                       detail::creation_source_c auto &&in,
                                       detail::creation_source_c auto &&val,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return mdtensor::full<value_t>(policy, in_mds.extents(),
                                   std::forward<decltype(val)>(val),
                                   std::forward<out_t>(out));
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full_like(detail::creation_source_c auto &&in,
                                       detail::creation_source_c auto &&val,
                                       out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full_like<dtype>(exec::default_policy,
                                      std::forward<decltype(in)>(in),
                                      std::forward<decltype(val)>(val),
                                      std::forward<out_t>(out));
}

} // namespace mdtensor
