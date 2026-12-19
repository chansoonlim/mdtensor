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

// NumPy compares integer pairs without losing signedness or precision.
// A floating operand selects the promoted floating dtype for both inputs,
// including its rounding of large integers.
[[nodiscard]] constexpr bool cmp_equal(const arithmetic_c auto &in1,
                                       const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return static_cast<real_t>(in1) == static_cast<real_t>(in2);
    }
}

[[nodiscard]] constexpr bool
cmp_not_equal(const arithmetic_c auto &in1,
              const arithmetic_c auto &in2) noexcept {
    return !cmp_equal(in1, in2);
}

[[nodiscard]] constexpr bool cmp_less(const arithmetic_c auto &in1,
                                      const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return static_cast<real_t>(in1) < static_cast<real_t>(in2);
    }
}

[[nodiscard]] constexpr bool
cmp_less_equal(const arithmetic_c auto &in1,
               const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return static_cast<real_t>(in1) <= static_cast<real_t>(in2);
    }
}

[[nodiscard]] constexpr bool
cmp_greater(const arithmetic_c auto &in1,
            const arithmetic_c auto &in2) noexcept {
    return cmp_less(in2, in1);
}

[[nodiscard]] constexpr bool
cmp_greater_equal(const arithmetic_c auto &in1,
                  const arithmetic_c auto &in2) noexcept {
    return cmp_less_equal(in2, in1);
}

} // namespace mdtensor::core
