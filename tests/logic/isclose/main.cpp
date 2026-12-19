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

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/isclose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-7}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-8}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-9}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.0001e10, 1e-9}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, true}}));
}

TEST(run_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(run_time, 5) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 1e-08, std::nullopt, true);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(run_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-8, 1e-7}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(run_time, 7) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-100, 1e-7}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 0);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, false}}));
}

TEST(run_time, 8) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-10, 1e-10}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{1e-20, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(run_time, 9) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-10, 1e-10}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1e-20, 0.999999e-10}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 0);

    EXPECT_TRUE(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, true}}));
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-7}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-8}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-9}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.0001e10, 1e-9}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, true}}));
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(compile_time, 5) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto c = md::isclose(a, b, 1e-05, 1e-08, std::nullopt, true);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(compile_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-8, 1e-7}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{0, 0}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, false}}));
}

TEST(compile_time, 7) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-100, 1e-7}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{0, 0}};
    constexpr auto c = md::isclose(a, b, 1e-05, 0);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, false}}));
}

TEST(compile_time, 8) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-10, 1e-10}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1e-20, 0}};
    constexpr auto c = md::isclose(a, b);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{true, true}}));
}

TEST(compile_time, 9) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-10, 1e-10}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-20, 0.999999e-10}};
    constexpr auto c = md::isclose(a, b, 1e-05, 0);

    static_assert(md::array_equal(
        c, md::tensor<bool, md::extents<index_t, 2>>{{false, true}}));
}

TEST(IsCloseInteger, BooleanToleranceAndOverlappingOutput) {
    static_assert(md::isclose(false, true, 0u, 1u));
    static_assert(md::isclose(true, false, 0u, 1u));
    static_assert(!md::isclose(false, true, 0u, 0u));

    auto x = md::zeros<bool>(2);
    const auto y = md::ones<bool>(2);
    static_cast<void>(md::isclose(x, y, 0u, 1u, x));
    EXPECT_TRUE(md::array_equal(x, y));
}

TEST(IsCloseInteger, MixedSignsAndExtremeValues) {
    constexpr auto hi = std::numeric_limits<std::uint64_t>::max();
    constexpr auto lo = std::numeric_limits<std::int64_t>::lowest();
    static_assert(!md::isclose(std::numeric_limits<unsigned>::max(), -1));
    static_assert(!md::isclose(hi, hi - 1, 0., 0.));
    static_assert(md::isclose(hi, hi - 1, 0., 1.));
    static_assert(!md::isclose(lo, hi, 0u, hi));
    static_assert(md::isclose(lo, hi, 2u, 0u));
    static_assert(md::isclose(hi, lo, 3u, 0u));
    static_assert(!md::isclose(hi, lo, 2u, 0u));
}
