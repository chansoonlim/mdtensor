/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/copy.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    const auto out = md::arange<int>(0, 5, 0.5);

    EXPECT_TRUE(
        md::array_equal(out, md::tensor<int, md::extents<std::size_t, 10>>{
                                 {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 2) {
    const auto out = md::arange<int>(-3, 3, 0.5);

    EXPECT_TRUE(
        md::array_equal(out, md::tensor<int, md::extents<std::size_t, 12>>{
                                 {-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 3) {
    const auto out = md::arange(3);

    static_assert(std::integral<typename decltype(out)::value_type>);

    EXPECT_TRUE(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 3>>{{0, 1, 2}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 4) {
    const auto out = md::arange(3.0);

    static_assert(std::floating_point<typename decltype(out)::value_type>);

    EXPECT_TRUE(md::array_equal(
        out, md::tensor<float, md::extents<std::uint8_t, 3>>{{0, 1, 2}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 5) {
    const auto out = md::arange(3, 7);

    EXPECT_TRUE(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 4>>{{3, 4, 5, 6}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 6) {
    const auto out = md::arange(3, 7, 2);

    EXPECT_TRUE(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 2>>{{3, 5}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 1) {
    constexpr auto out = md::arange<10, int>(0, 0.5);

    static_assert(
        md::array_equal(out, md::tensor<int, md::extents<std::size_t, 10>>{
                                 {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 2) {
    constexpr auto out = md::arange<12, int>(-3, 0.5);

    static_assert(
        md::array_equal(out, md::tensor<int, md::extents<std::size_t, 12>>{
                                 {-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 3) {
    constexpr auto out = md::arange<3>();

    static_assert(std::integral<typename decltype(out)::value_type>);

    static_assert(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 3>>{{0, 1, 2}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 4) {
    constexpr auto out = md::arange<3>(0.0);

    static_assert(std::floating_point<typename decltype(out)::value_type>);

    static_assert(md::array_equal(
        out, md::tensor<float, md::extents<std::uint8_t, 3>>{{0, 1, 2}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 5) {
    constexpr auto out = md::arange<4>(3);

    static_assert(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 4>>{{3, 4, 5, 6}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 6) {
    constexpr auto out = md::arange<2>(3, 2);

    static_assert(md::array_equal(
        out, md::tensor<int, md::extents<std::uint8_t, 2>>{{3, 5}}));

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(ArangeLength, FloatingBoundsKeepTheInputPrecision) {
    auto out = md::zeros<bool>(3);
    const auto values = md::arange(0., 0.9, 0.3);
    const auto flags = md::arange<bool>(0., 0.9, 0.3, out);
    EXPECT_EQ(flags.size(), 3u);
    EXPECT_TRUE(md::array_equal(flags, md::copy<bool>(values)));
    EXPECT_EQ(md::arange<bool>(0., 1., 1. / 3.).size(), 3u);
    EXPECT_EQ(md::arange<bool>(0.f, 0.9f, 0.3f).size(), 3u);
    const auto zero = md::arange<bool>(-1., 1., 0.1);
    EXPECT_FALSE(zero(10));
}

TEST(ArangeLength, IntegerCeilingAndMixedDirections) {
    const auto x = md::arange(0, 5, 2);
    EXPECT_TRUE(md::array_equal(x, md::arange<3>(0, 2)));
    EXPECT_TRUE(md::array_equal(md::arange<bool>(0, 5, 2), md::copy<bool>(x)));
    const auto down = md::arange(5u, 0u, -2);
    EXPECT_TRUE(md::array_equal(down, md::arange<3>(5, -2)));
    EXPECT_EQ(md::arange<bool>(5u, 0u, -2).size(), down.size());
    EXPECT_EQ(md::arange(2, 2, -1).size(), 0u);
}

TEST(ArangeLength, IntegralExtremes) {
    using I = std::numeric_limits<std::int64_t>;
    using U = std::numeric_limits<std::uint64_t>;
    constexpr auto near = md::arange<2, bool>(I::max(), 1 - I::max());
    static_assert(near(0) && near(1));
    constexpr auto exact = md::arange<2, bool>(I::max(), -I::max());
    static_assert(exact(0) && !exact(1));
    const auto large = md::arange(I::min(), I::max(), I::max());
    ASSERT_EQ(large.size(), 3u);
    EXPECT_EQ(large(0), I::min());
    EXPECT_EQ(large(1), -1);
    EXPECT_EQ(large(2), I::max() - 1);
    EXPECT_EQ(md::arange<bool>(I::min(), U::max(), I::max()).size(), 4u);
    EXPECT_EQ(md::arange<bool>(I::max(), I::min(), I::min()).size(), 2u);
}

TEST(ArangeLength, RejectsInvalidLengthBeforeAllocation) {
    EXPECT_THROW(static_cast<void>(md::arange(0, 3, 0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(0, 3, 0.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange(0u, 3u, -1)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(
                     0., 1., std::numeric_limits<double>::infinity())),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange(0., 1.e30, 1.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(
                     0, std::numeric_limits<std::uint64_t>::max(), 1)),
                 std::invalid_argument);
}
