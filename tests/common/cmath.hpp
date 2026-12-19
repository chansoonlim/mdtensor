/**
 * @file
 * @brief Test optional C++20 constant evaluation of <cmath> calls.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <type_traits>

#include "gtest.hpp"

namespace md_test {

// Probe only the standard function. A regression in the tensor implementation
// must fail the static assertion when the compiler supports this cmath call.
template <class Probe, class Check>
void check_cmath(Probe, Check check) {
    constexpr bool supported = requires {
        typename std::bool_constant<static_cast<bool>(Probe{}())>;
    };
    if constexpr (supported) {
        static_assert(Check{}());
    }

    ::testing::Test::RecordProperty(
        "cmath_evaluation", supported ? "constexpr+runtime" : "runtime");
    EXPECT_TRUE(check());
}

} // namespace md_test
