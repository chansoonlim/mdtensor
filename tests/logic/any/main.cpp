/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <array>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = bool;

    const auto a = md::tensor<value_t, md::dims<2>>{{true, false, true, true},
                                                    md::dims<2>{2, 2}};

    EXPECT_TRUE(md::any(a));
}

TEST(run_time, 2) {
    using value_t = bool;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<2>>{
        {true, false, true, false, false, false}, md::dims<2>{2, 3}};

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {true, false, true}};
    EXPECT_MD_EQ(md::any(a, md::axes<0>{}), expected);
}

TEST(run_time, 3) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{-1, 0, 5}, md::dims<1>{3}};

    EXPECT_TRUE(md::any(a));
}

TEST(run_time, 4) {
    using value_t = double;

    const auto a = md::tensor<value_t, md::dims<2>>{
        {std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()},
        md::dims<2>{2, 1}};

    const md::tensor<bool, md::dims<2>> expected{{true, true},
                                                 md::dims<2>{2, 1}};
    EXPECT_MD_EQ(md::any<true>(a, md::axes<1>{}), expected);
}

TEST(run_time, 5) {
    using value_t = bool;

    const auto a = md::tensor<value_t, md::dims<2>>{{true, false, false, false},
                                                    md::dims<2>{2, 2}};

    const auto where =
        md::tensor<bool, md::dims<2>>{{false, true}, md::dims<2>{2, 1}};

    EXPECT_FALSE(md::any(a, where));
}

TEST(run_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<2>>{{1, 0, 0, 0, 0, 1, 0, 0, 0},
                                                    md::dims<2>{3, 3}};

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected_axis0{
        {true, false, true}};
    EXPECT_MD_EQ(md::any(a, md::axes<0>{}), expected_axis0);
    constexpr md::tensor<bool, md::extents<index_t, 3>> expected_axis1{
        {true, true, false}};
    EXPECT_MD_EQ(md::any(a, md::axes<1>{}), expected_axis1);
}

TEST(compile_time, 1) {
    using value_t = bool;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2>>{
        {true, false, true, true}};

    static_assert(md::any(a));
}

TEST(compile_time, 2) {
    using value_t = bool;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 3>>{
        {true, false, true, false, false, false}};

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {true, false, true}};
    STATIC_ASSERT_MD_EQ(md::any(a, md::axes<0>{}), expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3>>{{-1, 0, 5}};

    static_assert(md::any(a));
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 1>>{
        {std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()}};

    std::cout << "a: " << md::to_string(a) << std::endl;
    std::cout << "any: " << md::to_string(md::any<true>(a, md::axes<0>{}))
              << std::endl;

    constexpr md::tensor<bool, md::extents<index_t, 2, 1>> expected{
        {true, true}};
    STATIC_ASSERT_MD_EQ(md::any<true>(a, md::axes<1>{}), expected);
}

TEST(compile_time, 5) {
    using value_t = bool;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2>>{
        {true, false, false, false}};

    constexpr auto where =
        md::tensor<bool, md::extents<index_t, 2, 1>>{{false, true}};

    static_assert(!md::any(a, where));
}

TEST(compile_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {1, 0, 0, 0, 0, 1, 0, 0, 0}};

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected_axis0{
        {true, false, true}};
    STATIC_ASSERT_MD_EQ(md::any(a, md::axes<0>{}), expected_axis0);
    constexpr md::tensor<bool, md::extents<index_t, 3>> expected_axis1{
        {true, true, false}};
    STATIC_ASSERT_MD_EQ(md::any(a, md::axes<1>{}), expected_axis1);
}

namespace {
#ifdef MDTENSOR_USE_OPENMP
constexpr auto backend = md::Backend::OPENMP;
#else
constexpr auto backend = md::Backend::AUTO;
#endif

TEST(AnyColumns, StridedViewsAndBroadcastRowMask) {
    using Layout = md::core::stdex::layout_stride;
    using Input = md::mdspan<int, md::dims<2>, Layout>;
    using Output = md::mdspan<int, md::extents<std::size_t, 5>, Layout>;
    std::array<int, 30> values{0, 9, -1, 9, 0, 9, 0, 9, 0, 9, 1, 9, 1, 9, 1,
                               9, 1, 9,  1, 9, 0, 9, 0, 9, 2, 9, 0, 9, 3, 9};
    std::array<int, 10> result;
    result.fill(7);
    const Input x(values.data(),
                  Input::mapping_type{md::dims<2>{3, 5}, std::array{10, 2}});
    Output out(result.data(), Output::mapping_type{{}, std::array{2}});
    constexpr md::tensor<bool, md::extents<std::size_t, 3, 1>> where{
        {true, false, true}};
    static_cast<void>(md::any<false, backend>(x, md::axes<0>{}, out, where));
    EXPECT_EQ(result, (std::array{0, 7, 1, 7, 1, 7, 0, 7, 1, 7}));

    const md::tensor<int, md::dims<2>> empty{md::dims<2>{0, 5}};
    static_cast<void>(md::any<false, backend>(empty, md::axes<0>{}, out));
    EXPECT_EQ(result, (std::array{0, 7, 0, 7, 0, 7, 0, 7, 0, 7}));
}

TEST(AnyColumns, MultipleAxesPreserveStaticShape) {
    constexpr md::tensor<int, md::extents<std::size_t, 2, 3, 2>> x{
        {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0}};
    constexpr auto axes = md::axes<-1, 0>{};
    constexpr auto expected = md::any<true, backend>(x, axes);
    static_assert(decltype(expected)::static_extent(0) == 1);
    static_assert(decltype(expected)::static_extent(1) == 3);
    static_assert(decltype(expected)::static_extent(2) == 1);
    static_assert(!expected(0, 0, 0) && expected(0, 1, 0) && expected(0, 2, 0));
    EXPECT_MD_EQ((md::any<true, backend>(x, axes)), expected);
}
} // namespace
