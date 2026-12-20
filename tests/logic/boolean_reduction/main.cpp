/**
 * @file
 * @brief Logical reductions over columns, empty inputs and masked slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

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
#endif

namespace {
namespace md = mdtensor;
using Row = md::tensor<bool, md::extents<std::size_t, 2>>;
using Matrix = md::tensor<bool, md::extents<std::size_t, 2, 2>>;
constexpr auto along_rows = md::axes<0>{};
constexpr auto along_cols = md::axes<1>{};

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
    EXPECT_MD_EQ(md::all(a, along_rows), (Row{{true, true}}));
    EXPECT_MD_EQ(md::any(a, along_rows), (Row{{false, false}}));
    EXPECT_EQ(md::all(a, along_cols).size(), 0u);
    EXPECT_EQ(md::any(a, along_cols).size(), 0u);
}

TEST(BooleanReduction, MiddleAndLastRowsDecideColumns) {
#ifdef MDTENSOR_USE_OPENMP
    constexpr auto backend = md::Backend::OPENMP;
#else
    constexpr auto backend = md::Backend::AUTO;
#endif
    constexpr md::tensor<bool, md::extents<std::size_t, 3, 1>> where{
        {true, false, true}};
    for (int width : {1, 7, 31, 32, 33, 37, 67}) {
        SCOPED_TRACE(width);
        md::tensor<int, md::dims<2>> x{md::dims<2>{3, width}};
        // Cycle through all three-bit columns. End with 001 and then 110
        // so the last row decides any() and all() at the tail, even at width 1.
        for (int flip : {0, 7}) {
            SCOPED_TRACE(flip);
            for (int j = 0; j < width; ++j) {
                const int bits = (width - j) ^ flip;
                x(0, j) = bits & 4;
                x(1, j) = bits & 2;
                x(2, j) = bits & 1;
            }
            const auto all_rows = md::all<false, backend>(x, along_rows);
            const auto any_row = md::any<false, backend>(x, along_rows);
            // A broadcast mask forces the general slice path.
            const auto masked_all =
                md::all<false, backend>(x, along_rows, std::nullopt, where);
            const auto masked_any =
                md::any<false, backend>(x, along_rows, std::nullopt, where);
            for (int j = 0; j < width; ++j) {
                SCOPED_TRACE(j);
                EXPECT_EQ(all_rows(j), x(0, j) && x(1, j) && x(2, j));
                EXPECT_EQ(any_row(j), x(0, j) || x(1, j) || x(2, j));
                EXPECT_EQ(masked_all(j), x(0, j) && x(2, j));
                EXPECT_EQ(masked_any(j), x(0, j) || x(2, j));
            }
        }
    }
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
    EXPECT_MD_EQ(mask, (Row{{true, false}}));
    static_cast<void>(md::any(a, along_rows, mask, mask));
    EXPECT_MD_EQ(mask, (Row{{true, false}}));
}
} // namespace
