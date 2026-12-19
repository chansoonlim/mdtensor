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
#include "mdtensor/core/manipulation/reshape.hpp"
#include "mdtensor/creation/arange.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(6);

    const md::core::tensor<value_t, md::extents<index_t, 3, 2>> expected{
        {0, 1, 2, 3, 4, 5}};
    EXPECT_MD_EQ(md::core::reshape(a, md::extents<index_t, 3, 2>{}), expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(6);

    const md::core::tensor<value_t, md::extents<index_t, 2, 3>> expected{
        {0, 1, 2, 3, 4, 5}};
    EXPECT_MD_EQ(md::core::reshape(a, md::extents<index_t, 2, 3>{}), expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::core::tensor<value_t, md::extents<index_t, 2, 3>>{
        {1, 2, 3, 4, 5, 6}};

    const md::core::tensor<value_t, md::extents<index_t, 6>> expected{
        {1, 2, 3, 4, 5, 6}};
    EXPECT_MD_EQ(md::core::reshape(a, 6), expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<6>();

    constexpr md::core::tensor<value_t, md::extents<index_t, 3, 2>> expected{
        {0, 1, 2, 3, 4, 5}};
    STATIC_ASSERT_MD_EQ(
        md::core::reshape(a, md::extents<index_t, 3, 2>{}), expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<6>();

    constexpr md::core::tensor<value_t, md::extents<index_t, 2, 3>> expected{
        {0, 1, 2, 3, 4, 5}};
    STATIC_ASSERT_MD_EQ(
        md::core::reshape(a, md::extents<index_t, 2, 3>{}), expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::core::tensor<value_t, md::extents<index_t, 2, 3>>{
        {1, 2, 3, 4, 5, 6}};

    constexpr md::core::tensor<value_t, md::extents<index_t, 6>> expected{
        {1, 2, 3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(md::core::reshape(a, 6), expected);
}
