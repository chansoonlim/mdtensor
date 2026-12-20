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
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/full_like.hpp"
#include "mdtensor/creation/zeros.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    const auto x = md::arange<int>(6);

    const md::tensor<int, md::extents<std::size_t, 6>> ones{{1, 1, 1, 1, 1, 1}};
    EXPECT_MD_EQ(md::full_like(x, 1), ones);

    const md::tensor<int, md::extents<std::size_t, 6>> zeros{
        {0, 0, 0, 0, 0, 0}};
    EXPECT_MD_EQ(md::full_like(x, 0.1), zeros);

    const md::tensor<double, md::extents<std::size_t, 6>> fractional{
        {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}};
    EXPECT_MD_EQ(md::full_like<double>(x, 0.1), fractional);

    const md::tensor<double, md::extents<std::size_t, 6>> nans{
        {std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN()}};
    EXPECT_MD_EQ_NAN(
        md::full_like<double>(x, std::numeric_limits<double>::quiet_NaN()),
        nans);
}

TEST(run_time, 2) {
    using value_t = double;

    const auto y = md::arange<value_t>(6);
    const auto z = md::full_like(y, 0.1);

    const md::tensor<value_t, md::extents<std::size_t, 6>> expected{
        {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}};
    EXPECT_MD_EQ(z, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto y = md::zeros<value_t>(md::extents<index_t, 2, 2, 3>{});
    const auto z = md::full_like(
        y, md::tensor<value_t, md::extents<index_t, 3>>{{0, 0, 255}});

    const md::tensor<value_t, md::extents<index_t, 2, 2, 3>> expected{
        {0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255}};
    EXPECT_MD_EQ(z, expected);
}

TEST(compile_time, 1) {
    constexpr auto x = md::arange<6, int>();

    constexpr md::tensor<int, md::extents<std::size_t, 6>> ones{
        {1, 1, 1, 1, 1, 1}};
    STATIC_ASSERT_MD_EQ(md::full_like(x, 1), ones);

    constexpr md::tensor<int, md::extents<std::size_t, 6>> zeros{
        {0, 0, 0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(md::full_like(x, 0.1), zeros);

    constexpr md::tensor<double, md::extents<std::size_t, 6>> fractional{
        {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}};
    STATIC_ASSERT_MD_EQ(md::full_like<double>(x, 0.1), fractional);

    constexpr md::tensor<double, md::extents<std::size_t, 6>> nans{
        {std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN(),
         std::numeric_limits<double>::quiet_NaN()}};
    STATIC_ASSERT_MD_EQ_NAN(
        md::full_like<double>(x, std::numeric_limits<double>::quiet_NaN()),
        nans);
}

TEST(compile_time, 2) {
    using value_t = double;

    constexpr auto y = md::arange<6, value_t>();
    constexpr auto z = md::full_like(y, 0.1);

    constexpr md::tensor<value_t, md::extents<std::size_t, 6>> expected{
        {0.1, 0.1, 0.1, 0.1, 0.1, 0.1}};
    STATIC_ASSERT_MD_EQ(z, expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto y = md::zeros<value_t>(md::extents<index_t, 2, 2, 3>{});
    constexpr auto z = md::full_like(
        y, md::tensor<value_t, md::extents<index_t, 3>>{{0, 0, 255}});

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2, 3>> expected{
        {0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 255}};
    STATIC_ASSERT_MD_EQ(z, expected);
}

TEST(FullLike, IntegralNarrowingAndLeadingSingletons) {
    // NumPy 2.3.5 full_like(int8, float64(200.25)) returns -56.
    using E = md::extents<std::size_t, 3>;
    constexpr md::tensor<std::int8_t, E> base{{1, 2, 3}};
    constexpr md::tensor<double, md::extents<std::size_t, 1, 1, 3>> row{
        {200.25, -129.9, -2.5}};
    constexpr auto x = md::full_like(base, row);
    static_assert(x(0) == -56 && x(1) == 127 && x(2) == -2);
    static_assert(x.static_extent(0) == 3);
    double v = 200.25;
    EXPECT_MD_EQ(md::full_like(base, v), -56);
    md::tensor<double, E> dst{{1, 2, 3}};
    EXPECT_THROW(static_cast<void>(md::full_like(
                     base, std::numeric_limits<double>::quiet_NaN(), dst)),
                 std::invalid_argument);
    EXPECT_EQ(dst(0), 1.);
    EXPECT_EQ(dst(2), 3.);
}
