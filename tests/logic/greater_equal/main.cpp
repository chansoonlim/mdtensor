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
#include "mdtensor/logic/greater_equal.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using namespace md::operators;
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{{4, 2, 1}, md::dims<1>{3}};
    const auto b = md::tensor<value_t, md::dims<1>>{{2, 2, 2}, md::dims<1>{3}};
    const auto c = md::greater_equal(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected{
        {true, true, false}};
    EXPECT_MD_EQ(c, expected);
    EXPECT_MD_EQ(a >= b, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3>>{{4, 2, 1}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 3>>{{2, 2, 2}};
    constexpr auto c = md::greater_equal(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected{
        {true, true, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}
