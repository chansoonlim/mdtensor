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
#include "mdtensor/linalg/matvec.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {0, 1, 0, -1, 0, 0, 0, 0, 1}};
    const auto v = md::tensor<value_t, md::extents<index_t, 4, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 6, 8}};

    const auto c = md::linalg::matvec(a, v);

    const md::tensor<value_t, md::extents<index_t, 4, 3>> expected{
        {0, -1, 0, 1, 0, 0, 0, 0, 1, 6, 0, 8}};
    EXPECT_MD_ALLCLOSE(c, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {0, 1, 0, -1, 0, 0, 0, 0, 1}};
    constexpr auto v = md::tensor<value_t, md::extents<index_t, 4, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 6, 8}};

    constexpr auto c = md::linalg::matvec(a, v);

    constexpr md::tensor<value_t, md::extents<index_t, 4, 3>> expected{
        {0, -1, 0, 1, 0, 0, 0, 0, 1, 6, 0, 8}};
    STATIC_ASSERT_MD_ALLCLOSE(c, expected);
}
