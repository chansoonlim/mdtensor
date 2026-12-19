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
#include "mdtensor/creation/zeros.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto out = md::zeros(5);

    static_assert(std::is_same_v<typename decltype(out)::value_type, value_t>);

    const md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::zeros<value_t>(5);

    static_assert(std::is_same_v<typename decltype(out)::value_type, value_t>);

    const md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto out = md::zeros(md::dims<2>{2, 1});

    const md::tensor<value_t, md::extents<index_t, 2, 1>> expected{{0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(run_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    const auto out = md::zeros(md::dims<2>{2, 2});

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {0, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out = md::zeros(md::extents<index_t, 5>{});

    static_assert(std::is_same_v<typename decltype(out)::value_type, value_t>);

    constexpr md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto out = md::zeros<value_t>(md::extents<index_t, 5>{});

    static_assert(std::is_same_v<typename decltype(out)::value_type, value_t>);

    constexpr md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out = md::zeros(md::extents<index_t, 2, 1>{});

    constexpr md::tensor<value_t, md::extents<index_t, 2, 1>> expected{{0, 0}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out = md::zeros(md::extents<index_t, 2, 2>{2, 2});

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(out, expected);
}
