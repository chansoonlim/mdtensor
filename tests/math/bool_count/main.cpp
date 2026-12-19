/**
 * @file
 * @brief Boolean counting and explicit accumulator types for sum.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;
using Count = std::intptr_t;
constexpr auto axis = std::index_sequence<1>{};

TEST(BoolCount, ScalarAndStaticDynamicParity) {
    static_assert(std::is_same_v<decltype(md::sum(true)), Count>);
    static_assert(md::sum(true) == 1 && md::sum(false) == 0);
    constexpr md::tensor<bool, md::extents<std::size_t, 4>> fixed{
        {true, false, true, true}};
    static_assert(std::is_same_v<decltype(md::sum(fixed)), Count>);
    static_assert(md::sum(fixed) == 3);

    const auto mask = md::ones<bool>(md::dims<1>{256});
    static_assert(std::is_same_v<decltype(md::sum(mask)), Count>);
    EXPECT_EQ(md::sum(mask), 256);
    EXPECT_EQ(md::sum(md::zeros<bool>(0)), 0);
}

TEST(BoolCount, MaskedAxesInitialAndKeepdims) {
    const md::tensor<bool, md::extents<std::size_t, md::dyn, 3>> mask{
        {true, false, true, true, true, true}, 2};
    const md::tensor<bool, md::dims<2>> where{
        {false, false, false, true, true, false}, md::dims<2>{2, 3}};

    const auto counts = md::sum<void, true>(mask, axis, std::nullopt,
                                            std::nullopt, where);
    static_assert(std::is_same_v<typename decltype(counts)::value_type, Count>);
    EXPECT_EQ(counts.extent(1), 1u);
    EXPECT_EQ(counts(0, 0), 0);
    EXPECT_EQ(counts(1, 0), 2);

    auto out = md::zeros<Count>(2);
    const auto view = md::sum(mask, axis, md::noalias(out), 4, where);
    EXPECT_EQ(view.data_handle(), out.data());
    EXPECT_EQ(out(0), 4);
    EXPECT_EQ(out(1), 6);
}

TEST(BoolCount, ExplicitDtypeOverridesIntegerPromotion) {
    const md::tensor<bool, md::dims<2>> mask{
        {false, false, true, true}, md::dims<2>{2, 2}};
    static_assert(std::is_same_v<decltype(md::sum<bool>(mask)), bool>);
    static_assert(std::is_same_v<decltype(md::sum<int>(mask)), int>);
    EXPECT_EQ(md::sum<int>(mask), 2);
    auto flags = md::zeros<bool>(2);
    static_cast<void>(md::sum<bool>(mask, axis, flags));
    EXPECT_FALSE(flags(0));
    EXPECT_TRUE(flags(1));

    const auto bytes = md::ones<std::int8_t>(128);
    static_assert(std::is_same_v<decltype(md::sum(bytes)), Count>);
    EXPECT_EQ(md::sum(bytes), 128);
    static_assert(std::is_same_v<decltype(md::sum<std::int8_t>(bytes)),
                                 std::int8_t>);
    EXPECT_EQ(md::sum<std::int8_t>(bytes), -128);
}

TEST(BoolCount, InitialUsesAccumulatorTypeBeforeWidening) {
    const auto x = md::ones<bool>(md::dims<2>{2, 2});
    const md::tensor<bool, md::dims<2>> where{{false, false, false, true}, 2, 2};
    auto out = md::full<double>(2, -9.);
    const auto ref = md::sum(x, axis, std::nullopt, 0.75, where);
    static_cast<void>(md::sum(x, axis, out, 0.75, where));
    EXPECT_MD_EQ(ref, out);
    EXPECT_EQ(out(0), 0.);
    EXPECT_EQ(out(1), 1.);

    const auto empty = md::zeros<bool>(md::dims<2>{2, 0});
    static_cast<void>(md::sum(empty, axis, md::noalias(out), -1.75));
    EXPECT_EQ(out(0), -1.);
    EXPECT_EQ(out(1), -1.);
    static_cast<void>(md::sum<double>(x, axis, out, 0.75, where));
    EXPECT_EQ(out(0), 0.75);
    EXPECT_EQ(out(1), 1.75);
}
} // namespace
