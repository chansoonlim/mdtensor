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
#include "mdtensor/core/core.hpp"
#include "mdtensor/math/deg2rad.hpp"
#include "mdtensor/math/sin.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    ASSERT_EQ(md::sin(std::numbers::pi_v<value_t> / value_t{2}), 1);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::deg2rad(
        md::tensor<value_t, md::dims<1>>{{0, 30, 45, 60, 90}, md::dims<1>{5}});
    const auto x_sin = md::sin(x);

    std::cout << "x_sin: " << md::to_string(x_sin) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0.5, 0.70710678, 0.8660254, 1}};
    ASSERT_MD_ALLCLOSE(x_sin, expected);
}

#ifdef REAL_GCC

TEST(compile_time, 1) {
    using value_t = double;

    static_assert(md::sin(std::numbers::pi_v<value_t> / value_t{2}) == 1);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::deg2rad(
        md::tensor<value_t, md::extents<index_t, 5>>{{0, 30, 45, 60, 90}});
    constexpr auto x_sin = md::sin(x);

    std::cout << "x_sin: " << md::to_string(x_sin) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0.5, 0.70710678, 0.8660254, 1}};
    STATIC_ASSERT_MD_ALLCLOSE(x_sin, expected);
}

#endif
