/**
 * @file
 * @brief Shared constraints and in-place dispatch for element-wise operators.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../tensor/calc_type.hpp"
#include "ufunc.hpp"

namespace mdtensor::operators::detail {

// At least one operand must be a tensor, even with the operators in scope.
template <typename L, typename R>
concept binary_operands_c =
    core::arithmetic_tensor_c<L> && core::arithmetic_tensor_c<R> &&
    (core::md_c<L> || core::md_c<R>);

template <typename L, typename R>
concept bitwise_operands_c =
    binary_operands_c<L, R> && core::integral_tensor_c<L> &&
    core::integral_tensor_c<R> &&
    core::integral_c<core::calc_type_t<void, L, R>>;

template <typename T>
concept unary_numeric_c =
    core::arithmetic_md_c<T> && !core::bool_c<typename T::value_type>;

template <typename L, typename R>
concept compound_assignable_c =
    core::arithmetic_md_c<L> && core::arithmetic_tensor_c<R> &&
    core::ufunc_assignable_c<L, core::calc_type_t<void, L, R>>;

// Each adapter invokes its named operation directly with an explicit output.
// Ordinary lvalues return the original object by reference. A temporary policy
// wrapper must return the operation's view by value, keeping its alias policy.
template <typename Operation>
constexpr auto compound_assignment(Operation op) {
    return [op](auto &lhs, const auto &rhs) -> decltype(auto) {
        if constexpr (core::alias_output_c<decltype(lhs)>) {
            return op(lhs.view, rhs, lhs);
        } else {
            static_cast<void>(op(lhs, rhs, lhs));
            return (lhs);
        }
    };
}

} // namespace mdtensor::operators::detail
