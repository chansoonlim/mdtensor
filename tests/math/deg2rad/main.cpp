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
#include "mdtensor/math/deg2rad.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;

    const auto x_rad = md::deg2rad(180);

    std::cout << "x_rad: " << x_rad << std::endl;

    ASSERT_MD_ALLCLOSE(x_rad, std::numbers::pi_v<value_t>);
}

TEST(compile_time, 1) {
    using value_t = float;

    constexpr auto x_rad = md::deg2rad(180);

    std::cout << "x_rad: " << x_rad << std::endl;

    STATIC_ASSERT_MD_ALLCLOSE(x_rad, std::numbers::pi_v<value_t>);
}
