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
#include "mdtensor/logic/allclose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-7}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-8}, md::dims<1>{2}};

    EXPECT_FALSE(md::allclose(a, b));
}

TEST(run_time, 2) {
    using value_t = double;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-9}, md::dims<1>{2}};

    EXPECT_TRUE(md::allclose(a, b));
}

TEST(run_time, 3) {
    using value_t = double;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.0001e10, 1e-9}, md::dims<1>{2}};

    EXPECT_FALSE(md::allclose(a, b));
}

TEST(run_time, 4) {
    using value_t = double;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};

    EXPECT_FALSE(md::allclose(a, b));
}

TEST(run_time, 5) {
    using value_t = double;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};

    EXPECT_TRUE(md::allclose(a, b, 1e-05, 1e-08, true));
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-7}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-8}};

    static_assert(!md::allclose(a, b));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-9}};

    static_assert(md::allclose(a, b));
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.0001e10, 1e-9}};

    static_assert(!md::allclose(a, b));
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};

    static_assert(!md::allclose(a, b));
}

TEST(compile_time, 5) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};

    static_assert(md::allclose(a, b, 1e-05, 1e-08, true));
}

TEST(AllCloseInteger, UnsignedToleranceAndBooleanMasks) {
    const auto x = md::zeros<bool>(3);
    const auto y = md::ones<bool>(3);
    EXPECT_TRUE(md::allclose(x, y, 0u, 1u));
    EXPECT_TRUE(md::allclose(y, x, 0u, 1u));
    EXPECT_FALSE(md::allclose(x, y, 0u, 0u));
    EXPECT_FALSE(md::allclose(std::numeric_limits<unsigned>::max(), -1));
}

TEST(AllClose, MixedIntegerAndFloatingPoint) {
    constexpr auto n = std::int64_t{1} << 53;
    const auto x = md::tensor<std::int64_t, md::dims<1>>{
        {n, n + 1}, md::dims<1>{2}};
    EXPECT_TRUE(md::allclose(x, n, 0, 0));
    EXPECT_FALSE(md::allclose(x, n + 2, 0, 0));
    EXPECT_TRUE(md::allclose(x, 0x1p53, 0., 0.));
    EXPECT_TRUE(md::allclose(0x1p53, x, 0., 0.5));
    EXPECT_TRUE(md::allclose(x, 0x1p53, 0., 1.));
    EXPECT_TRUE(md::allclose(x, 0, 0, n));
    EXPECT_TRUE(md::allclose(x, 0, 0., n));
    EXPECT_TRUE(md::allclose(x, 0, 0., 0x1p53));
}

TEST(AllClose, Float32DefaultTolerances) {
    constexpr auto a = md::tensor<float, md::extents<std::size_t, 2>>{
        {25.176f, 25.176252f}};
    static_assert(md::allclose(a, 25.176f));
    static_assert(!md::allclose(a, 25.176f, 1e-5, 1e-8));
}

TEST(AllClose, ConstexprOverflow) {
    constexpr auto hi = std::numeric_limits<double>::max();
    constexpr auto x = md::tensor<double, md::extents<std::size_t, 2>>{
        {hi, -hi}};
    static_assert(!md::allclose(x, hi, 0., 0.));
    static_assert(md::allclose(x, hi, 1.5, 0.));
}

TEST(AllClose, MdspanAdapters) {
    struct adapter {
        float data;
        auto to_mdspan() { return md::to_mdspan(data); }
    };
    adapter b{25.176f}, r{0.f}, t{1.f};
    const auto x = md::tensor<float, md::extents<std::size_t, 2>>{
        {25.176f, 25.176252f}};
    EXPECT_TRUE(md::allclose(x, b));
    EXPECT_FALSE(md::allclose(x, b, r));
    EXPECT_TRUE(md::allclose(x, b, r, t));
}
