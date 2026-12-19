/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/math/rad2deg.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;

    const auto x_deg = md::rad2deg(std::numbers::pi_v<value_t> / value_t{2});

    std::cout << "x_deg: " << x_deg << std::endl;

    ASSERT_MD_ALLCLOSE(x_deg, value_t{90});
}

TEST(compile_time, 1) {
    using value_t = float;

    constexpr auto x_deg =
        md::rad2deg(std::numbers::pi_v<value_t> / value_t{2});

    std::cout << "x_deg: " << x_deg << std::endl;

    STATIC_ASSERT_MD_ALLCLOSE(x_deg, value_t{90});
}
