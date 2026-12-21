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
concept creation_shape_c = core::shape_c<T>;

template <class T>
concept creation_source_c = core::readable_operand_c<T>;

template <class T>
concept creation_output_c =
    core::nullopt_t_c<T> || core::ufunc_destination_c<T>;

// Fixed-order generators also support lvalue adapters with a writable view.
// Check the view without reading a bound or invoking an engine.
template <class T>
concept generator_output_c =
    core::nullopt_t_c<T> ||
    (core::detail::borrowed_source<T &&> &&
     core::arithmetic_md_c<core::output_view_t<T>> &&
     core::writable_reference_c<core::output_view_t<T>>);

} // namespace mdtensor::detail
