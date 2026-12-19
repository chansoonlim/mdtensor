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
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    const auto x =
        md::full(md::dims<2>{2, 2}, std::numeric_limits<value_t>::infinity());

    std::cout << "x: " << md::to_string(x) << std::endl;

    EXPECT_TRUE(
        md::array_equal(x, md::tensor<value_t, md::extents<index_t, 2, 2>>{
                               {std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity()}}));
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x = md::full(md::dims<2>{2, 2}, 10);

    std::cout << "x: " << md::to_string(x) << std::endl;

    EXPECT_TRUE(md::array_equal(
        x, md::tensor<value_t, md::extents<index_t, 2, 2>>{{10, 10, 10, 10}}));
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::full(md::dims<2>{2, 2},
                 md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}});

    std::cout << "x: " << md::to_string(x) << std::endl;

    EXPECT_TRUE(md::array_equal(
        x, md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 1, 2}}));
}

TEST(compile_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    constexpr auto x = md::full(md::extents<index_t, 2, 2>{},
                                std::numeric_limits<value_t>::infinity());

    std::cout << "x: " << md::to_string(x) << std::endl;

    static_assert(
        md::array_equal(x, md::tensor<value_t, md::extents<index_t, 2, 2>>{
                               {std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity(),
                                std::numeric_limits<value_t>::infinity()}}));
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x = md::full(md::extents<index_t, 2, 2>{}, 10);

    std::cout << "x: " << md::to_string(x) << std::endl;

    static_assert(md::array_equal(
        x, md::tensor<value_t, md::extents<index_t, 2, 2>>{{10, 10, 10, 10}}));
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::full(md::extents<index_t, 2, 2>{},
                 md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}});

    std::cout << "x: " << md::to_string(x) << std::endl;

    static_assert(md::array_equal(
        x, md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 1, 2}}));
}

TEST(FullDtype, CastsToRequestedTypeBeforeWiderOutput) {
    const md::tensor<double, md::dims<1>> values{{-2.75, 1.75}, 2};
    auto out = md::zeros<double>(2);
    static_cast<void>(md::full<int>(out.extents(), values, out));
    EXPECT_EQ(out(0), -2.);
    EXPECT_EQ(out(1), 1.);
    static_cast<void>(md::full<float>(out.extents(), 16777217., out));
    EXPECT_EQ(out(0), 16777216.);
    EXPECT_EQ(out(1), 16777216.);
}
