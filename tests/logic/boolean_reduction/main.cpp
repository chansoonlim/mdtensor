/**
 * @file
 * @brief Logical reductions with empty or fully masked slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/logic/allclose.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/logic/array_equal.hpp"
#endif

namespace {
namespace md = mdtensor;
using Row = md::tensor<bool, md::extents<std::size_t, 2>>;
using Matrix = md::tensor<bool, md::extents<std::size_t, 2, 2>>;
constexpr auto along_rows = std::index_sequence<0>{};
constexpr auto along_cols = std::index_sequence<1>{};

TEST(BooleanReduction, EmptyInputsAndScalarMasks) {
    constexpr md::tensor<double, md::extents<std::size_t, 0>> empty{};
    static_assert(md::all(empty) && !md::any(empty));
    static_assert(md::allclose(empty, empty));
    constexpr Row x{{true, false}};
    static_assert(md::all(x, false) && !md::any(x, false));

    const auto a = md::zeros<bool>(md::dims<1>{0});
    EXPECT_TRUE(md::all(a));
    EXPECT_FALSE(md::any(a));
    EXPECT_TRUE(md::allclose(a, a));
    const auto mask = md::zeros<bool>(md::dims<1>{2});
    EXPECT_TRUE(md::all(x, mask));
    EXPECT_FALSE(md::any(x, mask));
}

TEST(BooleanReduction, EmptyReducedAndRetainedAxes) {
    const auto a = md::ones<int>(md::dims<2>{0, 2});
    EXPECT_TRUE(md::array_equal(md::all(a, along_rows), Row{{true, true}}));
    EXPECT_TRUE(md::array_equal(md::any(a, along_rows), Row{{false, false}}));
    EXPECT_EQ(md::all(a, along_cols).size(), 0u);
    EXPECT_EQ(md::any(a, along_cols).size(), 0u);
}

TEST(BooleanReduction, MaskedRowsWithOutAndKeepdims) {
    constexpr Matrix a{{false, true, false, true}};
    constexpr Matrix mask{{false, false, true, true}};
    constexpr auto both = md::all<true>(a, along_cols, std::nullopt, mask);
    constexpr auto either = md::any<true>(a, along_cols, std::nullopt, mask);
    static_assert(both.extent(1) == 1 && both(0, 0) && !both(1, 0));
    static_assert(either.extent(1) == 1 && !either(0, 0) && either(1, 0));

    auto out = md::full<int>(md::dims<1>{2}, 7);
    static_cast<void>(md::all(a, along_cols, md::noalias(out), mask));
    EXPECT_EQ(out(0), 1);
    EXPECT_EQ(out(1), 0);
    static_cast<void>(md::any(a, along_cols, md::always_copy(out), mask));
    EXPECT_EQ(out(0), 0);
    EXPECT_EQ(out(1), 1);
}

TEST(BooleanReduction, OutputOverlapsBroadcastMask) {
    const Matrix a{{false, false, true, true}};
    Row mask{{false, true}};
    static_cast<void>(md::all(a, along_rows, mask, mask));
    EXPECT_TRUE(md::array_equal(mask, Row{{true, false}}));
    static_cast<void>(md::any(a, along_rows, mask, mask));
    EXPECT_TRUE(md::array_equal(mask, Row{{true, false}}));
}
} // namespace
