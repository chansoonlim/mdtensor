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
#include <utility>

#include "../tensor/calc_type.hpp"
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

template <typename T>
concept ufunc_dtype_c = std::same_as<T, void> || std::is_arithmetic_v<T>;

template <typename T>
concept ufunc_optional_input_c = nullopt_t_c<T> || arithmetic_tensor_c<T>;

// Some APIs also accept adapters. Output tags provide a view for writes
// but must never bind as an input, shape prototype or tolerance.
template <class T>
concept readable_operand_c =
    arithmetic_tensor_c<T> ||
    (!alias_output_c<T> && requires(T &operand) {
        { operand.to_mdspan() } -> mdspan_c;
        requires arithmetic_md_c<decltype(operand.to_mdspan())>;
    });

// NumPy same_kind for the real arithmetic types supported here. Width can
// decrease within a kind. This is separate from the ufunc out constraint.
template <typename From, typename To>
concept same_kind_cast_c =
    arithmetic_c<From> && arithmetic_c<To> &&
    (bool_c<From> || floating_c<To> ||
     (integral_c<From> && !bool_c<To> &&
      (std::is_unsigned_v<From> || std::is_signed_v<To>)));

template <typename T>
concept floating_ufunc_dtype_c =
    ufunc_dtype_c<T> && (std::is_void_v<T> || floating_c<T>);

// Check each operand separately. A missing clip bound has no element type.
template <typename In, typename D>
concept ufunc_castable_input_c =
    nullopt_t_c<In> || same_kind_cast_c<calc_type_t<void, In>, D>;

template <typename D, typename... In>
concept ufunc_inputs_c =
    std::is_void_v<D> || (ufunc_castable_input_c<In, D> && ...);

// Compound assignment must satisfy the same precision rule as resolve_output.
template <typename out_t, typename result_t>
concept ufunc_assignable_c =
    arithmetic_md_c<out_t> && !std::is_const_v<out_t> &&
    writable_reference_c<out_t> &&
    std::same_as<promote_type_t<result_t, typename out_t::value_type>,
                 typename out_t::value_type>;

// Inspect the underlying view so a tagged destination has exactly the same
// element and precision requirements as an untagged one.
template <typename T>
using output_view_t = decltype(core::to_mdspan(std::declval<T>()));

template <typename T>
concept ufunc_destination_c =
    (writable_output_c<T &&> || alias_output_c<T>) &&
    arithmetic_md_c<output_view_t<T>> && writable_reference_c<output_view_t<T>>;

template <typename out_t, typename result_t>
concept ufunc_output_c =
    nullopt_t_c<out_t> || (ufunc_destination_c<out_t> &&
                           ufunc_assignable_c<output_view_t<out_t>, result_t>);

} // namespace mdtensor::core
