/**
 * @file
 * @brief AUTO parallel thresholds for independent elementwise work.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstdint>

namespace mdtensor::core::detail {

struct ParallelThreshold {
    std::uint64_t minimum;
    std::uint64_t per_worker;

    constexpr bool operator==(const ParallelThreshold &) const = default;

    [[nodiscard]] constexpr std::uint64_t cutoff(std::uint32_t workers) const {
        return std::max(minimum, per_worker * workers);
    }

    [[nodiscard]] constexpr bool crosses(std::uint64_t first,
                                         std::uint64_t last,
                                         std::uint32_t workers) const {
        const auto n = cutoff(workers);
        return workers > 1 && first < n && n <= last;
    }
};

// Keep general dispatch conservative. Only opt in for measured unit-stride
// float32 kernels. Mirror these boundaries in tools/tuning/ranges.py.
inline constexpr ParallelThreshold general_threshold{131072, 32768};
inline constexpr ParallelThreshold arithmetic_threshold{49152, 8192};
inline constexpr ParallelThreshold sine_threshold{4096, 1024};

} // namespace mdtensor::core::detail
