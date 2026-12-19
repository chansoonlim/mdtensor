/**
 * @file
 * @brief Make tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "extents.hpp"
#include "type/type.hpp"

namespace mdtensor::core {

// TODO: develop tensor to wrapping class and support operations, iostream, etc.
template <typename value_t, extents_c extent_t>
using tensor = std::conditional_t<
    extent_t::rank() == 0, value_t,
    std::conditional_t<
        extent_t::rank_dynamic() == 0,
        core::mdarray<value_t, extent_t, stdex::layout_right,
                      std::array<value_t, core::extents_size(extent_t{})>>,
        core::mdarray<value_t, extent_t>>>;

template <typename value_t = double, extents_c exts_t>
[[nodiscard]] constexpr auto make_tensor(exts_t &&exts) {
    using base_t = std::remove_cvref_t<decltype(exts)>;

    if constexpr (base_t::rank() == 0) {
        return tensor<value_t, base_t>{};

    } else {
        return tensor<value_t, base_t>{std::forward<exts_t>(exts)};
    }
}

template <typename T>
concept integral_tensor_c = integral_c<T> || integral_md_c<T>;

template <typename T>
concept floating_tensor_c = floating_c<T> || floating_md_c<T>;

template <typename T>
concept arithmetic_tensor_c = arithmetic_c<T> || arithmetic_md_c<T>;

} // namespace mdtensor::core
