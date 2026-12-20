/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <limits>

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

TEST(FillDtype, RejectUnrepresentableFloatsBeforeWriting) {
    // NumPy 2.3.5 ndarray.fill on int8 rejects float64(200.25).
    md::tensor<std::int8_t, md::extents<std::size_t, 2>> out{{7, 8}};
    for (double bad : {200.25, -129., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        EXPECT_THROW(md::fill(out, bad), std::invalid_argument);
        EXPECT_EQ(out(0), 7);
        EXPECT_EQ(out(1), 8);
    }
    md::fill(out, -128.9);
    EXPECT_MD_EQ(out, -128);
    md::fill(out, 127.5);
    EXPECT_MD_EQ(out, 127);
    std::uint32_t u = 1;
    md::fill(u, -0.5);
    EXPECT_EQ(u, 0u);
}
