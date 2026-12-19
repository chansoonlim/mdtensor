/**
 * @file
 * @brief Boolean range generation and fills with wider output types.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/full_like.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;

using Shape = md::extents<std::size_t, 2>;
using Mask = md::tensor<bool, Shape>;
using Row = md::tensor<int, Shape>;

TEST(BooleanCreation, ConvertsEachNumericRangeElement) {
    constexpr auto descending = md::arange<2, bool>(1, -1);
    static_assert(descending(0) && !descending(1));
    EXPECT_TRUE(md::array_equal(md::arange<bool>(1, -1, -1), descending));
    EXPECT_TRUE(md::array_equal(md::arange<bool>(-0.5, 0.5, 0.5), descending));
    EXPECT_TRUE(md::array_equal(md::arange<bool>(3, 0, -2), Mask{{true, true}}));
    EXPECT_EQ(md::arange<bool>(0).size(), 0u);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(0, 2, 0)),
                 std::invalid_argument);
}

TEST(BooleanCreation, CastsBeforeWritingRangeToWiderOutput) {
    Row out{{-2, 2}};
    static_cast<void>(md::arange<2, bool>(out(0), out(1), out));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 0}}));
    static_cast<void>(md::arange<bool>(0, 4, 2, out));
    EXPECT_TRUE(md::array_equal(out, Row{{0, 1}}));
}

TEST(BooleanCreation, NormalizesFillValuesWithWiderOutput) {
    Row out{};
    static_cast<void>(md::full<bool>(Shape{}, 2, out));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 1}}));
    static_cast<void>(md::full_like(Mask{}, Row{{-3, 0}}, out));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 0}}));
}

TEST(BooleanCreation, NormalizesInitialEvenOnFullyMaskedSlices) {
    const auto x = md::zeros<bool>(md::dims<2>{2, 2});
    const md::tensor<bool, md::dims<2>> mask{{false, false, true, false}, 2, 2};
    const auto axis = std::index_sequence<1>{};
    Row out{};
    static_cast<void>(md::sum<bool>(x, axis, out, 2, mask));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 1}}));
    static_cast<void>(md::max<bool>(x, axis, out, -3, mask));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 1}}));
    static_cast<void>(md::min<bool>(x, axis, out, 2, mask));
    EXPECT_TRUE(md::array_equal(out, Row{{1, 0}}));
}
} // namespace
