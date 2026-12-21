/**
 * @file
 * @brief Argument constraints shared by policy and ordinary creation calls.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/core.hpp"

namespace mdtensor::detail {

// Keep a second policy from binding as a shape, operand or destination.
// Eager creation also accepts adapters providing a view.
template <class T>
concept creation_shape_c = requires(const T &shape) { core::to_extents(shape); };

template <class T>
concept creation_source_c = core::readable_operand_c<T>;

template <class T>
concept creation_output_c = core::nullopt_t_c<T> || core::ufunc_destination_c<T>;

} // namespace mdtensor::detail
