/**
 * @file
 * @brief Calculation type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include "../ufunc/common_value_type.hpp"

namespace mdtensor::core {
namespace detail {

template <typename dtype, typename... Ts> struct calc_type_impl;

template <typename dtype, typename... Ts>
    requires(!std::is_void_v<std::remove_cvref_t<dtype>>)
struct calc_type_impl<dtype, Ts...> {
    using type = std::remove_cvref_t<dtype>;
};

template <typename... Ts>
    requires(sizeof...(Ts) > 0)
struct calc_type_impl<void, Ts...> {
    using type = core::common_value_type_t<Ts...>;
};

} // namespace detail

template <typename dtype, typename... Ts>
using calc_type_t = detail::calc_type_impl<dtype, Ts...>::type;

template <typename dtype, typename... Ts>
using linalg_calc_type_t =
    std::conditional_t<bool_c<calc_type_t<dtype, Ts...>> ||
                           (std::is_void_v<dtype> &&
                            integral_c<calc_type_t<void, Ts...>> &&
                            (bool_c<calc_type_t<void, Ts>> || ...)),
                       double, calc_type_t<dtype, Ts...>>;

// True division uses double for integral input pairs, including small types.
template <typename dtype, typename L, typename R>
using divide_calc_type_t =
    std::conditional_t<integral_c<calc_type_t<dtype, L, R>>, double,
                       calc_type_t<dtype, L, R>>;

// Shift operations use an int8 loop for a pair of Boolean operands.
template <typename L, typename R>
using shift_calc_type_t =
    std::conditional_t<bool_c<calc_type_t<void, L, R>>, std::int8_t,
                       calc_type_t<void, L, R>>;

template <typename dtype, typename... Ts>
using signed_calc_type_t =
    promote_type_t<calc_type_t<dtype, Ts...>, std::int8_t>;

// Combine the original inputs with float. An explicit dtype bypasses those
// inputs, so the outer promotion also enforces the minimum floating type.
template <typename dtype, typename... Ts>
using floating_calc_type_t =
    promote_type_t<calc_type_t<dtype, float, Ts...>, float>;

} // namespace mdtensor::core
