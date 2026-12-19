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
#include "mdtensor/creation/empty.hpp"
#include "mdtensor/util/fill.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};

    md::fill(a, 0);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 0}};
    EXPECT_MD_EQ(a, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    auto a = md::empty<value_t>(2);

    md::fill(a, 1);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 1}};
    EXPECT_MD_EQ(a, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = [] {
        auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
        md::fill(a, 0);
        return a;
    }();

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 0}};
    STATIC_ASSERT_MD_EQ(a, expected);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = [] {
        auto a = md::empty<value_t>(md::extents<index_t, 2>{});
        md::fill(a, 1);
        return a;
    }();

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 1}};
    STATIC_ASSERT_MD_EQ(a, expected);
}
