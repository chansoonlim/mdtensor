/**
 * @file
 * @brief Dense result dimensions must fit both the mapping and its container.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/gtest.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/full.hpp"
#include "mdtensor/manipulation/concatenate.hpp"
#include "mdtensor/math/add.hpp"
#endif

namespace {
namespace md = mdtensor;
using Small = md::dims<2, std::uint8_t>;

TEST(ShapeRange, BroadcastWidensDenseResult) {
    const auto a = md::full<int>(Small{20, 1}, 2);
    const auto b = md::full<int>(Small{1, 20}, 3);
    const auto c = md::add(a, b);
    EXPECT_EQ(c.size(), 400u);
    EXPECT_EQ(c.container().size(), 400u);
    EXPECT_EQ(c(19, 19), 5);

    constexpr auto x = md::full<int>(md::extents<std::uint8_t, 20, 1>{}, 1);
    constexpr auto y = md::full<int>(md::extents<std::uint8_t, 1, 20>{}, 2);
    constexpr auto z = md::add(x, y);
    static_assert(decltype(z)::rank_dynamic() == 0 && z.size() == 400);
    static_assert(z(19, 19) == 3);
}

TEST(ShapeRange, ConcatenationPreservesAllElements) {
    using E = md::dims<1, std::uint8_t>;
    const auto a = md::full<int>(E{200}, 1);
    const auto b = md::full<int>(E{100}, 2);
    const auto c = md::concatenate(a, b);
    EXPECT_EQ(c.size(), 300u);
    EXPECT_EQ(c(199), 1);
    EXPECT_EQ(c(200), 2);
    EXPECT_EQ(c(299), 2);
}

TEST(ShapeRange, RejectsUnrepresentableExplicitSizesBeforeAllocation) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    using Narrow = md::tensor<int, Small>;
    using Wide = md::tensor<int, md::dims<2>>;
    EXPECT_THROW(static_cast<void>(Wide(-1, 0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::empty<int>(Small{20, 20})),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(20, 20)), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(1, 300)), std::length_error);
    EXPECT_THROW(static_cast<void>(md::empty<int>(md::dims<2>{limit, 2})),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(md::detail::concatenate_extents<0>(
                     md::dims<1>{limit}, md::dims<1>{1})),
                 std::length_error);
    EXPECT_EQ(md::empty<int>(Small{20, 0}).size(), 0u);
}
} // namespace
