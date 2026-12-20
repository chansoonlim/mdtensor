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
#include "mdtensor/logic/all.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = bool;

    const auto a = md::tensor<value_t, md::dims<2>>{{true, false, true, true},
                                                    md::dims<2>{2, 2}};

    EXPECT_FALSE(md::all(a));
}

TEST(run_time, 2) {
    using value_t = bool;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<2>>{{true, false, true, true},
                                                    md::dims<2>{2, 2}};

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{
        {true, false}};
    EXPECT_MD_EQ(md::all(a, md::axes<0>{}), expected);
}

TEST(run_time, 3) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{-1, 4, 5}, md::dims<1>{3}};

    EXPECT_TRUE(md::all(a));
}

TEST(run_time, 4) {
    using value_t = double;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};

    EXPECT_TRUE(md::all(a));
}

TEST(compile_time, 1) {
    using value_t = bool;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2>>{
        {true, false, true, true}};

    static_assert(!md::all(a));
}

TEST(compile_time, 2) {
    using value_t = bool;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2>>{
        {true, false, true, true}};

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{
        {true, false}};
    STATIC_ASSERT_MD_EQ(md::all(a, md::axes<0>{}), expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3>>{{-1, 4, 5}};

    static_assert(md::all(a));
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};

    static_assert(md::all(a));
}

namespace {
#ifdef MDTENSOR_USE_OPENMP
constexpr auto backend = md::Backend::OPENMP;
#else
constexpr auto backend = md::Backend::AUTO;
#endif

TEST(AllColumns, StagesOverlappingInputAndBroadcastMask) {
    using Row = md::extents<std::size_t, 5>;
    md::tensor<int, md::extents<std::size_t, 3, 5>> x{
        {1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1}};
    auto out = md::submdspan(x, 2, md::full_extent);
    // The mask [1, 0, 1, 0, 1] starts one element before the output.
    // Both views must be staged before any worker initializes its columns.
    const md::mdspan<const int, Row> where(out.data_handle() - 1);
    static_cast<void>(md::all<false, backend>(x, md::axes<0>{}, out, where));
    EXPECT_MD_EQ(out, (md::tensor<int, Row>{{0, 1, 0, 1, 0}}));
}

TEST(AllColumns, EmptyAxisInitializesOnlyExistingColumns) {
    using Matrix = md::tensor<bool, md::dims<2>>;
    const Matrix no_rows{md::dims<2>{0, 5}};
    const Matrix no_columns{md::dims<2>{5, 0}};
    md::tensor<bool, md::extents<std::size_t, 5>> out{};
    static_cast<void>(md::all<false, backend>(no_rows, md::axes<0>{}, out));
    EXPECT_MD_ALL(out);
    const auto empty = md::all<false, backend>(no_columns, md::axes<0>{});
    EXPECT_EQ(empty.size(), 0u);
}
} // namespace
