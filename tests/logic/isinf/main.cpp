/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/isinf.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    EXPECT_TRUE(md::isinf(std::numeric_limits<value_t>::infinity()));
}

TEST(run_time, 2) {
    using value_t = double;

    EXPECT_FALSE(md::isinf(std::numeric_limits<value_t>::quiet_NaN()));
}

TEST(run_time, 3) {
    using value_t = double;

    EXPECT_TRUE(md::isinf(-std::numeric_limits<value_t>::infinity()));
}

TEST(run_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {std::numeric_limits<value_t>::infinity(),
         -std::numeric_limits<value_t>::infinity(), 1.0,
         std::numeric_limits<value_t>::quiet_NaN()},
        md::dims<1>{4}};

    EXPECT_TRUE(md::array_equal(
        md::isinf(a),
        md::tensor<bool, md::extents<index_t, 4>>{{true, true, false, false}}));
}

TEST(compile_time, 1) {
    using value_t = double;

    static_assert(md::isinf(std::numeric_limits<value_t>::infinity()));
}

TEST(compile_time, 2) {
    using value_t = double;

    static_assert(!md::isinf(std::numeric_limits<value_t>::quiet_NaN()));
}

TEST(compile_time, 3) {
    using value_t = double;

    static_assert(md::isinf(-std::numeric_limits<value_t>::infinity()));
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 4>>{
        {std::numeric_limits<value_t>::infinity(),
         -std::numeric_limits<value_t>::infinity(), 1.0,
         std::numeric_limits<value_t>::quiet_NaN()}};

    static_assert(md::array_equal(
        md::isinf(a),
        md::tensor<bool, md::extents<index_t, 4>>{{true, true, false, false}}));
}
