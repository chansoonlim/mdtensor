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
#include "mdtensor/core/manipulation/expand_dims.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims<0>(x);

    const md::core::tensor<value_t, md::core::extents<index_t, 1, 2>> expected{
        {1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims<1>(x);

    const md::core::tensor<value_t, md::core::extents<index_t, 2, 1>> expected{
        {1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims<0, 1>(x);

    const auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 1, 2>>{{1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims<2, 0>(x);

    const auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2, 1>>{{1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    EXPECT_MD_EQ(md::core::expand_dims<1>(x), md::core::expand_dims<-1>(x));
    EXPECT_MD_EQ(md::core::expand_dims<0>(x), md::core::expand_dims<-2>(x));

    EXPECT_MD_EQ(
        (md::core::expand_dims<0, 2>(x)), (md::core::expand_dims<2, 0>(x)));
    EXPECT_MD_EQ(
        (md::core::expand_dims<0, 2>(x)), (md::core::expand_dims<0, -1>(x)));
}

TEST(run_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    const value_t x = 1;

    const md::core::tensor<value_t, md::core::extents<index_t, 1>> expected{
        {1}};
    EXPECT_MD_EQ(md::core::expand_dims<0>(x), expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2>>{{1, 2}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<0>(x), expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 2, 1>>{{1, 2}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<1>(x), expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 1, 2>>{{1, 2}};
    STATIC_ASSERT_MD_EQ((md::core::expand_dims<0, 1>(x)), expected);
}

TEST(compile_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2, 1>>{{1, 2}};
    STATIC_ASSERT_MD_EQ((md::core::expand_dims<2, 0>(x)), expected);
}

TEST(compile_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    STATIC_ASSERT_MD_EQ(
        md::core::expand_dims<1>(x), md::core::expand_dims<-1>(x));
    STATIC_ASSERT_MD_EQ(
        md::core::expand_dims<0>(x), md::core::expand_dims<-2>(x));

    STATIC_ASSERT_MD_EQ(
        (md::core::expand_dims<0, 2>(x)), (md::core::expand_dims<2, 0>(x)));
    STATIC_ASSERT_MD_EQ(
        (md::core::expand_dims<0, 2>(x)), (md::core::expand_dims<0, -1>(x)));
}

TEST(compile_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr value_t x = 1;

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1>>{{1}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<0>(x), expected);
}
