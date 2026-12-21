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

#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/manipulation/concatenate.hpp"
#include "mdtensor/manipulation/flatten.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4}, md::dims<2>{2, 2}};
    const auto b = md::tensor<value_t, md::dims<2>>{{5, 6}, md::dims<2>{1, 2}};

    const md::tensor<value_t, md::extents<index_t, 3, 2>> rows{
        {1, 2, 3, 4, 5, 6}};
    EXPECT_MD_EQ(md::concatenate<0>(a, b), rows);

    const md::tensor<value_t, md::extents<index_t, 2, 3>> columns{
        {1, 2, 5, 3, 4, 6}};
    EXPECT_MD_EQ(md::concatenate<1>(a, md::transpose(b)), columns);

    const md::tensor<value_t, md::extents<index_t, 6>> flat{{1, 2, 3, 4, 5, 6}};
    EXPECT_MD_EQ(md::concatenate(md::flatten(a), md::flatten(b)), flat);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 1, 2>>{{5, 6}};

    constexpr md::tensor<value_t, md::extents<index_t, 3, 2>> rows{
        {1, 2, 3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(md::concatenate<0>(a, b), rows);

    constexpr md::tensor<value_t, md::extents<index_t, 2, 3>> columns{
        {1, 2, 5, 3, 4, 6}};
    STATIC_ASSERT_MD_EQ(md::concatenate<1>(a, md::transpose(b)), columns);

    constexpr md::tensor<value_t, md::extents<index_t, 6>> flat{
        {1, 2, 3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(md::concatenate(md::flatten(a), md::flatten(b)), flat);
}

TEST(ConcatenateDtype, AcceptsOwnedTensorsAndMixedViews) {
    const md::tensor<int, md::dims<1>> a{{0, 2}, 2};
    const auto view = md::core::to_const_mdspan(a);
    const auto owned = md::concatenate<0, bool>(a, a);
    const auto mixed = md::concatenate<0, bool>(a, view);
    const auto views = md::concatenate<0, bool>(view, view);
    static_assert(std::is_same_v<typename decltype(owned)::value_type, bool>);
    static_assert(std::is_same_v<typename decltype(mixed)::value_type, bool>);
    EXPECT_MD_EQ(owned, views);
    EXPECT_MD_EQ(mixed, views);
    EXPECT_FALSE(owned(0));
    EXPECT_TRUE(owned(1));
    EXPECT_EQ(md::sum(owned), 2);

    constexpr md::tensor<bool, md::extents<std::size_t, 2>> mask{{true, false}};
    constexpr auto ints = md::concatenate<0, int>(mask, mask);
    static_assert(std::is_same_v<typename decltype(ints)::value_type, int>);
    static_assert(ints(0) == 1 && ints(1) == 0 && ints(2) == 1 && ints(3) == 0);
}

TEST(ConcatenateShape, RejectsBroadcastingOutsideTheSelectedAxis) {
    const md::tensor<int, md::dims<2>> matrix{{1, 2, 3, 4}, 2, 2};
    const md::tensor<int, md::dims<2>> single{{5}, 1, 1};
    const md::tensor<int, md::extents<std::size_t, 1, 2>> row{{6, 7}};

    EXPECT_THROW((void)md::concatenate(matrix, single), std::invalid_argument);
    EXPECT_THROW((void)md::concatenate(single, matrix), std::invalid_argument);
    EXPECT_THROW((void)md::concatenate(matrix, row, single),
                 std::invalid_argument);
    EXPECT_THROW((void)md::concatenate<-1>(matrix, row), std::invalid_argument);
}

TEST(ConcatenateShape, KeepsKnownExtentsWithDynamicInputs) {
    const md::tensor<int, md::extents<std::size_t, 1, 2>> row{{1, 2}};
    const md::tensor<int, md::dims<2>> matrix{{3, 4, 5, 6}, 2, 2};
    const md::tensor<int, md::dims<2>> empty{md::dims<2>{0, 2}};
    const auto rows = md::concatenate(row, empty, matrix);
    static_assert(decltype(rows)::static_extent(1) == 2);
    const md::tensor<int, md::extents<std::size_t, 3, 2>> expected{
        {1, 2, 3, 4, 5, 6}};
    EXPECT_MD_EQ(rows, expected);
}

TEST(ConcatenateDtype, ExplicitIntegerCast) {
    constexpr md::tensor<double, md::extents<std::size_t, 2>> row{
        {200.25, -2.5}};
    constexpr auto joined = md::concatenate<0, std::int8_t>(row, row);
    static_assert(joined(0) == -56 && joined(3) == -2);
    auto bad = row;
    bad(1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(static_cast<void>(md::concatenate<0, int>(row, bad)),
                 std::invalid_argument);
}
