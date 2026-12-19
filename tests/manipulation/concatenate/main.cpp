/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/array_equal.hpp"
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

    EXPECT_TRUE(md::array_equal(
        md::concatenate<0>(a, b),
        md::tensor<value_t, md::extents<index_t, 3, 2>>{{1, 2, 3, 4, 5, 6}}));

    EXPECT_TRUE(md::array_equal(
        md::concatenate<1>(a, md::transpose(b)),
        md::tensor<value_t, md::extents<index_t, 2, 3>>{{1, 2, 5, 3, 4, 6}}));

    EXPECT_TRUE(md::array_equal(
        md::concatenate(md::flatten(a), md::flatten(b)),
        md::tensor<value_t, md::extents<index_t, 6>>{{1, 2, 3, 4, 5, 6}}));
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 1, 2>>{{5, 6}};

    static_assert(md::array_equal(
        md::concatenate<0>(a, b),
        md::tensor<value_t, md::extents<index_t, 3, 2>>{{1, 2, 3, 4, 5, 6}}));

    static_assert(md::array_equal(
        md::concatenate<1>(a, md::transpose(b)),
        md::tensor<value_t, md::extents<index_t, 2, 3>>{{1, 2, 5, 3, 4, 6}}));

    static_assert(md::array_equal(
        md::concatenate(md::flatten(a), md::flatten(b)),
        md::tensor<value_t, md::extents<index_t, 6>>{{1, 2, 3, 4, 5, 6}}));
}

TEST(ConcatenateDtype, AcceptsOwnedTensorsAndMixedViews) {
    const md::tensor<int, md::dims<1>> a{{0, 2}, 2};
    const auto view = md::core::to_const_mdspan(a);
    const auto owned = md::concatenate<0, bool>(a, a);
    const auto mixed = md::concatenate<0, bool>(a, view);
    const auto views = md::concatenate<0, bool>(view, view);
    static_assert(std::is_same_v<typename decltype(owned)::value_type, bool>);
    static_assert(std::is_same_v<typename decltype(mixed)::value_type, bool>);
    EXPECT_TRUE(md::array_equal(owned, views));
    EXPECT_TRUE(md::array_equal(mixed, views));
    EXPECT_FALSE(owned(0));
    EXPECT_TRUE(owned(1));
    EXPECT_EQ(md::sum(owned), 2);

    constexpr md::tensor<bool, md::extents<std::size_t, 2>> mask{{true, false}};
    constexpr auto ints = md::concatenate<0, int>(mask, mask);
    static_assert(std::is_same_v<typename decltype(ints)::value_type, int>);
    static_assert(ints(0) == 1 && ints(1) == 0 && ints(2) == 1 && ints(3) == 0);
}
