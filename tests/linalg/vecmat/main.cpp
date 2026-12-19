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
#include "mdtensor/linalg/vecmat.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto v = md::tensor<value_t, md::extents<index_t, 3>>{{0, 4, 2}};
    const auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 0}};

    const auto c = md::linalg::vecmat(v, a);

    const md::tensor<value_t, md::extents<index_t, 3>> expected{{0, 4, 0}};
    EXPECT_MD_ALLCLOSE(c, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto v = md::tensor<value_t, md::extents<index_t, 3>>{{0, 4, 2}};
    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 0}};

    constexpr auto c = md::linalg::vecmat(v, a);

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{{0, 4, 0}};
    STATIC_ASSERT_MD_ALLCLOSE(c, expected);
}
