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
#include "mdtensor/creation/eye.hpp"
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/matmul.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    const auto [a_inv, valid] = md::linalg::inv(a);

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {-2, 1, 1.5, -0.5}};
    EXPECT_MD_ALLCLOSE(a_inv, expected);

    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a, a_inv), md::eye<value_t>(2));

    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a_inv, a), md::eye<value_t>(2));
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 2, 2, 2>>{
        {1, 2, 3, 4, 1, 3, 3, 5}};
    const auto [a_inv, valid] = md::linalg::inv(a);

    const md::tensor<value_t, md::extents<index_t, 2, 2, 2>> expected{
        {-2, 1, 1.5, -0.5, -1.25, 0.75, 0.75, -0.25}};
    EXPECT_MD_ALLCLOSE(a_inv, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {2, 4, 6, 2, 0, 2, 6, 8, 14}};
    // Column 3 is exactly the sum of columns 1 and 2.
    EXPECT_FALSE(md::linalg::inv(a).second);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    constexpr auto a_inv = std::get<0>(md::linalg::inv(a));

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {-2, 1, 1.5, -0.5}};
    STATIC_ASSERT_MD_ALLCLOSE(a_inv, expected);

    STATIC_ASSERT_MD_ALLCLOSE(
        md::linalg::matmul(a, a_inv), (md::eye<2, value_t>()));

    STATIC_ASSERT_MD_ALLCLOSE(
        md::linalg::matmul(a_inv, a), (md::eye<2, value_t>()));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2, 2>>{
        {1, 2, 3, 4, 1, 3, 3, 5}};
    constexpr auto a_inv = std::get<0>(md::linalg::inv(a));

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2, 2>> expected{
        {-2, 1, 1.5, -0.5, -1.25, 0.75, 0.75, -0.25}};
    STATIC_ASSERT_MD_ALLCLOSE(a_inv, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {2, 4, 6, 2, 0, 2, 6, 8, 14}};
    static_assert(!md::linalg::inv(a).second);
}
