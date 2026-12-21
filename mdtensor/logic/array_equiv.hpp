/**
 * @file
 * @brief Array equivalence utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "array_equal.hpp"

namespace mdtensor {

[[nodiscard]] constexpr bool array_equiv(core::readable_operand_c auto &&in1,
                                         core::readable_operand_c auto &&in2) {
    if constexpr (core::always_cannot_broadcast(
                      std::index_sequence<0, 0>{},
                      std::integer_sequence<bool, true, true>{},
                      std::type_identity<decltype(in1)>{},
                      std::type_identity<decltype(in2)>{})) {
        return false;

    } else {
        constexpr auto ranks = std::index_sequence<0, 0>{};
        constexpr auto inputs = std::integer_sequence<bool, true, true>{};
        if (!core::can_broadcast(ranks, inputs, in1, in2))
            return false;

        // A failed element access is not a shape mismatch.
        const auto [a, b] =
            std::get<0>(core::broadcast(ranks, inputs, in1, in2));
        return array_equal(a, b);
    }
}

} // namespace mdtensor
