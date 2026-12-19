/**
 * @file
 * @brief Deterministic, independently replayable GoogleTest cases.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>

#include "gtest.hpp"

namespace md_test {

// Recreate a failed case with case_rng(seed, index). Draws in earlier cases
// do not affect this stream. Make successive draws in separate statements
// when the order of function argument evaluation would matter.
class case_rng {
    std::mt19937_64 engine_;

  public:
    case_rng(std::uint32_t seed, std::size_t index)
        : engine_((std::uint64_t{seed} << 32) + index) {}

    // Unlike the engine, std::uniform_int_distribution can differ across
    // standard libraries. Reject the incomplete bucket before reducing.
    [[nodiscard]] int integer(int low, int high) {
        if (low > high) {
            throw std::invalid_argument("Reversed property test interval");
        }
        const auto width = std::uint64_t(high) - std::uint64_t(low) + 1;
        if (width == 0) { // Full range on a system with 64-bit int.
            return static_cast<int>(engine_());
        }
        const auto cutoff = (std::uint64_t{0} - width) % width;
        auto value = engine_();
        while (value < cutoff) {
            value = engine_();
        }
        // C++20 integral conversions are modulo 2^N, including negatives.
        return static_cast<int>(std::uint64_t(low) + value % width);
    }
};

template <class Property>
void for_cases(std::uint32_t seed, std::size_t count, Property &&property) {
    for (std::size_t i = 0; i < count; ++i) {
        SCOPED_TRACE(::testing::Message() << "seed=" << seed << " case=" << i);
        case_rng rng(seed, i);
        // Report exceptions before the trace leaves scope.
        ASSERT_NO_THROW(property(rng));
        if (::testing::Test::HasFailure()) {
            return;
        }
    }
}

} // namespace md_test
