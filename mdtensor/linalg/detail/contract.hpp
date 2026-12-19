/**
 * @file
 * @brief Shared product accumulation for vector and matrix contractions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>

#include "../../math/add.hpp"
#include "../../math/multiply.hpp"

namespace mdtensor::linalg::detail {

template <core::arithmetic_c T>
constexpr void accumulate_product(T &acc, const auto &x, const auto &y) {
    if constexpr (core::integral_c<T>) {
        // The scalar kernels implement modular integer arithmetic, including
        // narrow promoted operands, and logical AND/OR for Boolean results.
        T term{};
        mdtensor::ufunc::multiply_ufunc<T>(x, y, term, std::nullopt);
        mdtensor::ufunc::add_ufunc<T>(acc, term, acc, std::nullopt);
    } else {
        acc += static_cast<T>(x) * static_cast<T>(y);
    }
}

} // namespace mdtensor::linalg::detail
