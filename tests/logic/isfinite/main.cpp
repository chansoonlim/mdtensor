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
#include "mdtensor/logic/isfinite.hpp"
#include "mdtensor/math/log.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) { EXPECT_TRUE(md::isfinite(1)); }

TEST(run_time, 2) { EXPECT_TRUE(md::isfinite(0)); }

TEST(run_time, 3) {
    using value_t = double;

    EXPECT_FALSE(md::isfinite(std::numeric_limits<value_t>::quiet_NaN()));
}

TEST(run_time, 4) {
    using value_t = double;

    EXPECT_FALSE(md::isfinite(std::numeric_limits<value_t>::infinity()));
}

TEST(run_time, 5) {
    using value_t = double;

    EXPECT_FALSE(md::isfinite(-std::numeric_limits<value_t>::infinity()));
}

TEST(run_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {md::log(-1.0), 1.0, md::log(0.0)}, md::dims<1>{3}};

    EXPECT_TRUE(md::array_equal(
        md::isfinite(a),
        md::tensor<bool, md::extents<index_t, 3>>{{false, true, false}}));
}

TEST(compile_time, 1) { static_assert(md::isfinite(1)); }

TEST(compile_time, 2) { static_assert(md::isfinite(0)); }

TEST(compile_time, 3) {
    using value_t = double;

    static_assert(!md::isfinite(std::numeric_limits<value_t>::quiet_NaN()));
}

TEST(compile_time, 4) {
    using value_t = double;

    static_assert(!md::isfinite(std::numeric_limits<value_t>::infinity()));
}

TEST(compile_time, 5) {
    using value_t = double;

    static_assert(!md::isfinite(-std::numeric_limits<value_t>::infinity()));
}

TEST(compile_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3>>{
        {md::log(-1.0), 1.0, md::log(0.0)}};

    static_assert(md::array_equal(
        md::isfinite(a),
        md::tensor<bool, md::extents<index_t, 3>>{{false, true, false}}));
}
