/**
 * @file
 * @brief Comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <utility>

#include "type/type.hpp"

namespace mdtensor::core {

[[nodiscard]] constexpr bool cmp_equal(const arithmetic_c auto &lhs,
                                       const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_equal(+lhs, +rhs);

    } else {
        return lhs == rhs;
    }
}

[[nodiscard]] constexpr bool
cmp_not_equal(const arithmetic_c auto &lhs,
              const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_not_equal(+lhs, +rhs);

    } else {
        return lhs != rhs;
    }
}

[[nodiscard]] constexpr bool cmp_less(const arithmetic_c auto &lhs,
                                      const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_less(+lhs, +rhs);

    } else {
        return lhs < rhs;
    }
}

[[nodiscard]] constexpr bool
cmp_less_equal(const arithmetic_c auto &lhs,
               const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_less_equal(+lhs, +rhs);

    } else {
        return lhs <= rhs;
    }
}

[[nodiscard]] constexpr bool
cmp_greater(const arithmetic_c auto &lhs,
            const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_greater(+lhs, +rhs);

    } else {
        return lhs > rhs;
    }
}

[[nodiscard]] constexpr bool
cmp_greater_equal(const arithmetic_c auto &lhs,
                  const arithmetic_c auto &rhs) noexcept {
    if constexpr (integral_c<decltype(lhs)> && integral_c<decltype(rhs)>) {
        return std::cmp_greater_equal(+lhs, +rhs);

    } else {
        return lhs >= rhs;
    }
}

} // namespace mdtensor::core
