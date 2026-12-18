/**
 * @file
 * @brief Ufunc utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <concepts>
#include <type_traits>

#include "batch.hpp"
#include "common_value_type.hpp"
#include "reduce.hpp"

namespace mdtensor::core {

// Snapshot scalar operands before any output writes (e.g. x += x(0)).
// Higher-rank tensors are read through non-owning, const mdspan views.
[[nodiscard]] constexpr auto ufunc_input(const auto &in) {
    const auto view = to_const_mdspan(in);
    return unwrap_scalar(view);
}

// Compound assignment must satisfy the same precision rule as resolve_output.
template <typename out_t, typename result_t>
concept ufunc_assignable_c =
    arithmetic_md_c<out_t> && !std::is_const_v<out_t> &&
    !std::is_const_v<typename out_t::element_type> &&
    std::same_as<promote_type_t<result_t, typename out_t::value_type>,
                 typename out_t::value_type>;

} // namespace mdtensor::core
