/**
 * @file
 * @brief Pairwise floating-point accumulation shared by reductions and norms.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <cstddef>

#include "../../core/base/floating.hpp"
#include "../../core/base/type/concept.hpp"

namespace mdtensor::detail {

inline constexpr std::size_t sum_block_size = 128;

// Dispatch on the worker's denormal mode outside the accumulation loop.
// The ordinary path retains native arithmetic and vectorizable loads.
template <bool Protect, core::floating_c T>
[[nodiscard]] constexpr T sum_pair(T a, T b) {
    if constexpr (Protect)
        return core::detail::fp_sum(a, b);
    else
        return a + b;
}

template <typename Calc, bool Protect>
[[nodiscard]] constexpr Calc sum_term(const auto &value) {
    if constexpr (Protect)
        return core::detail::fp_cast<Calc>(value);
    else
        return static_cast<Calc>(value);
}

// For each selected range, keep eight independent partial sums
// within each block and add the blocks in a balanced tree. This bounds the
// length of each serial chain without changing the accumulator precision.
template <core::floating_c Calc, bool single_block = false,
          bool Protect = false, typename T>
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC)
__attribute__((optimize("no-associative-math")))
#endif
[[nodiscard]] constexpr Calc
pairwise_sum(const T &data, std::size_t first, std::size_t n) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    if constexpr (!single_block) {
        if (n > sum_block_size) {
            const std::size_t mid = n / 2 / 8 * 8;
            const auto left = pairwise_sum<Calc, false, Protect>(
                data, first, mid);
            const auto right = pairwise_sum<Calc, false, Protect>(
                data, first + mid, n - mid);
            return sum_pair<Protect>(left, right);
        }
    }
    std::size_t i = 0;
    // A negative-zero initial and only negative zeros must retain the sign.
    Calc total = -Calc{0};
    if (n >= 8) {
        std::array<Calc, 8> part{};
        part.fill(-Calc{0});
        for (; i + part.size() <= n; i += part.size()) {
            for (std::size_t j = 0; j < part.size(); ++j) {
                part[j] = sum_pair<Protect>(
                    part[j], sum_term<Calc, Protect>(data[first + i + j]));
            }
        }
        // Reassociation can overflow intermediate sums even if each
        // pair and the final result are finite. Preserve the tree order.
        const auto add = sum_pair<Protect, Calc>;
        total = add(add(add(part[0], part[1]), add(part[2], part[3])),
                    add(add(part[4], part[5]), add(part[6], part[7])));
    }
    for (; i < n; ++i) {
        const auto value = sum_term<Calc, Protect>(data[first + i]);
        total = sum_pair<Protect>(total, value);
    }
    return total;
}

} // namespace mdtensor::detail
