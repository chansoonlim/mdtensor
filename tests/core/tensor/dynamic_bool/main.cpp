/**
 * @file
 * @brief Boolean storage and expression semantics for runtime extents.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/mdtensor.hpp"
#endif

namespace {
namespace md = mdtensor;
using namespace md::operators;

using Shape = md::dims<1>;
using Mask = md::tensor<bool, Shape>;
using Bytes = md::tensor<std::int8_t, Shape>;
using Mixed = md::tensor<bool, md::extents<std::size_t, md::dyn, 2>>;

template <typename T> concept CanNegate = requires(const T &x) { -x; };
template <typename T> concept CanPositive = requires(const T &x) { +x; };
template <typename T> concept CanSubtract = requires(const T &x) { x - x; };

static_assert(std::is_same_v<Mask::value_type, bool>);
static_assert(std::is_same_v<Mixed::value_type, bool>);
static_assert(std::is_same_v<decltype(std::declval<Mask &>().data()), bool *>);
static_assert(std::is_same_v<decltype(std::declval<const Mask &>().data()),
                             const bool *>);
static_assert(std::is_same_v<Mask::reference, bool &>);
static_assert(std::is_same_v<Mask::const_reference, const bool &>);
static_assert(!std::is_same_v<Mask, Bytes>);
static_assert(!CanNegate<Mask> && !CanPositive<Mask> && !CanSubtract<Mask>);
static_assert(CanNegate<Bytes> && CanPositive<Bytes> && CanSubtract<Bytes>);

constexpr bool check_storage() {
    Mask a{Shape{3}};
    if (a(0) || a(1) || a(2)) {
        return false;
    }
    auto view = a.to_mdspan();
    view(1) = true;
    const auto b = a;
    a(1) = false;
    if (!b(1) || b.data() == a.data()) {
        return false;
    }

    a = b;
    if (view.data_handle() != a.data() || !view(1)) {
        return false;
    }
    Mask c{Shape{1}};
    c = b;
    auto *storage = c.data();
    auto d = std::move(c);
    a = std::move(d);
    return a.data() == storage && &a(2) == storage + 2 && a.extent(0) == 3 &&
           !a(0) && a(1) && !a(2);
}

TEST(DynamicBool, ContiguousStorageAndValueSemantics) {
    static_assert(check_storage());
    EXPECT_TRUE(check_storage());
    Mask a{Shape{0}};
    const Mask b = a;
    EXPECT_EQ(b.size(), 0u);
    EXPECT_EQ(b.to_mdspan().size(), 0u);
}

TEST(DynamicBool, ConvertsInputValuesToBool) {
    const Mask expected{{true, false, true}, Shape{3}};
    const Mask bytes{std::vector<std::int8_t>{-1, 0, 2}, Shape{3}};
    const Mask bits{std::vector<bool>{true, false, true}, Shape{3}};
    EXPECT_TRUE(md::array_equal(bytes, expected));
    EXPECT_TRUE(md::array_equal(bits, expected));
    EXPECT_TRUE(md::array_equal(md::full<bool>(Shape{3}, 2),
                                Mask{{true, true, true}, Shape{3}}));
}

TEST(DynamicBool, InvertedComparisonSelectsOnlyFalseElements) {
    const md::tensor<int, Shape> x{{1, 0, 2}, Shape{3}};
    const auto mask = x > 0;
    static_assert(std::is_same_v<typename decltype(mask)::value_type, bool>);
    EXPECT_TRUE(md::array_equal(~mask, !mask));
    auto dst = md::zeros<int>(Shape{3});
    md::copyto(dst, 9, ~mask);
    EXPECT_TRUE(
        md::array_equal(dst, md::tensor<int, Shape>{{0, 9, 0}, Shape{3}}));
}

TEST(DynamicBool, AdditionAndInPlaceAdditionPreserveBooleanValues) {
    const Mask expected{{true, false, true}, Shape{3}};
    auto m = expected;
    EXPECT_TRUE(md::array_equal(m + m, expected));
    m += m;
    EXPECT_TRUE(md::array_equal(m, expected));
    static_cast<void>(md::invert(m, m));
    EXPECT_TRUE(md::array_equal(m, !expected));

    const auto bytes = md::ones<std::int8_t>(Shape{3});
    EXPECT_EQ((bytes + bytes)(0), 2);
    EXPECT_EQ((~bytes)(0), -2);
}

TEST(DynamicBool, ReductionMatchesStaticStorage) {
    const auto m = md::ones<bool>(Shape{256});
    const auto fixed = md::ones<bool>(md::extents<std::size_t, 256>{});
    static_assert(
        std::is_same_v<decltype(md::sum(m)), decltype(md::sum(fixed))>);
    EXPECT_EQ(md::sum(m), md::sum(fixed));
    EXPECT_EQ(md::sum<int>(m), 256);

    const Mixed rows{{true, true, true, false}, 2};
    const auto valid = md::all(rows, std::index_sequence<1>{});
    static_assert(std::is_same_v<typename decltype(valid)::value_type, bool>);
    EXPECT_TRUE(md::array_equal(~valid, Mask{{false, true}, Shape{2}}));
}

TEST(DynamicBool, MixedIntegerPromotionUsesBooleanInputType) {
    const auto mask = md::ones<bool>(Shape{3});
    const auto bytes = md::full<std::uint8_t>(Shape{3}, 255);
    const auto result = mask + bytes;
    static_assert(
        std::is_same_v<typename decltype(result)::value_type, std::uint8_t>);
    EXPECT_EQ(result(0), 0);
}

TEST(DynamicBool, InverseValidityCanBeInverted) {
    using Batch = md::extents<std::size_t, md::dyn, 1, 1>;
    const md::tensor<double, Batch> matrices{{1.0, 0.0}, Batch{2}};
    const auto valid = md::linalg::inv(matrices).second;
    static_assert(std::is_same_v<typename decltype(valid)::value_type, bool>);
    EXPECT_TRUE(md::array_equal(~valid, Mask{{false, true}, Shape{2}}));
    EXPECT_FALSE(md::all(~valid));
}

TEST(DynamicBool, OverlapPreservesOriginalMask) {
    Mask m{{true, true, false, false}, Shape{4}};
    auto src = md::submdspan(m, md::slice<0, 3>{});
    auto dst = md::submdspan(m, md::slice<1, 4>{});
    static_cast<void>(md::invert(src, dst));
    EXPECT_TRUE(md::array_equal(m, Mask{{true, false, false, true}, Shape{4}}));
}
} // namespace
