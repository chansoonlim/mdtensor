// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <cstdint>
#include <limits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/expression_ir.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace lazy = mdtensor::lazy;
using View = md::mdspan<float, md::dims<1>>;
template <class L, class R>
using Plus = decltype(lazy::add(std::declval<L &>(), std::declval<R &>()));
using Pair = Plus<View, View>;
using Left = Plus<Pair, View>;
using Right = Plus<View, Pair>;

constexpr auto one = lazy::expression_ir<Pair>();
constexpr auto left = lazy::expression_ir<const Left &>();
constexpr auto right = lazy::expression_ir<Right>();
constexpr auto balanced = lazy::expression_ir<Plus<Pair, Pair>>();
static_assert(one.key == 0b1100 && one.operations == 1 && !one.fusable);
static_assert(!one.prefer_fused(0, 1));
static_assert(left.saturated && left.fusable && left.operations == 2);
static_assert(right.saturated && right.fusable && right.operations == 2);
static_assert(left.key == 0b111000 && right.key == 0b110100);
static_assert(balanced.key == 0b11100100 && balanced.fusable);
static_assert(balanced.nodes > balanced.classes);
static_assert(!left.prefer_fused(0, 0) && !left.prefer_fused(10, 0));
static_assert(!left.prefer_fused(10, 10) && !left.prefer_fused(9, 10));
static_assert(left.prefer_fused(0, 10) && left.prefer_fused(11, 10));

template <unsigned N> struct Chain {
    using type = Plus<typename Chain<N - 1>::type, View>;
};
template <> struct Chain<0> {
    using type = View;
};

constexpr auto max_tree = lazy::expression_ir<Chain<31>::type>();
constexpr auto too_big = lazy::expression_ir<Chain<32>::type>();
static_assert(max_tree.key == 0xffffffff00000000ULL && max_tree.fusable);
static_assert(!too_big.key && !too_big.saturated && !too_big.fusable);
static_assert(too_big.operations == 32 && !too_big.prefer_fused(0, 1));

TEST(ExpressionIR, RestoresCongruenceWithoutCommutingChildren) {
    using namespace lazy::detail::ir;
    Graph<16> g;
    const auto a = g.intern({Op::input, 0});
    const auto b = g.intern({Op::input, 1});
    const auto sum = g.intern({Op::add, a, b});
    const auto read = g.intern({Op::at, sum});
    const auto x = g.intern({Op::at, a});
    const auto y = g.intern({Op::at, b});
    const auto body = g.intern({Op::plus, x, y});
    const auto materialized = g.intern({Op::plus, read, y});
    const auto scalar = g.intern({Op::plus, body, y});
    const auto swapped = g.intern({Op::plus, y, body});
    EXPECT_NE(g.find(materialized), g.find(scalar));
    EXPECT_FALSE(g.has_scalar_map(sum));
    ASSERT_TRUE(g.saturate());
    EXPECT_TRUE(g.has_scalar_map(sum));
    EXPECT_EQ(g.find(read), g.find(body));
    EXPECT_EQ(g.find(materialized), g.find(scalar));
    EXPECT_NE(g.find(scalar), g.find(swapped));
    EXPECT_EQ(g.intern({Op::plus, read, y}), g.find(scalar));
    const auto nodes = g.size(), classes = g.classes();
    ASSERT_TRUE(g.saturate());
    EXPECT_EQ(g.size(), nodes);
    EXPECT_EQ(g.classes(), classes);
}

TEST(ExpressionIR, IncompleteProofRejectsFusion) {
    using namespace lazy::detail::ir;
    Graph<3> g;
    const auto a = g.intern({Op::input, 0});
    const auto b = g.intern({Op::input, 1});
    const auto sum = g.intern({Op::add, a, b});
    EXPECT_FALSE(g.saturate());
    EXPECT_FALSE(g.has_scalar_map(sum));
}

TEST(ExpressionIR, GroupingMattersForFloat32) {
    float x[]{0x1p30f}, y[]{-0x1p30f}, z[]{1.0f}, result[1]{};
    View a{x, 1}, b{y, 1}, c{z, 1}, out{result, 1};
    const auto lhs = lazy::add(lazy::add(a, b), c);
    const auto rhs = lazy::add(a, lazy::add(b, c));
    EXPECT_NE(lazy::expression_ir<decltype(lhs)>().key,
              lazy::expression_ir<decltype(rhs)>().key);
    lazy::eval(lhs, out);
    EXPECT_EQ(result[0], 1.0f);
    lazy::eval(rhs, out);
    EXPECT_EQ(result[0], 0.0f);
}

TEST(ExpressionIR, ExtractionUsesExactUnsignedCosts) {
    volatile auto measured = std::numeric_limits<std::uint64_t>::max();
    const auto cost = measured;
    EXPECT_TRUE(balanced.prefer_fused(cost, cost - 1));
    EXPECT_FALSE(balanced.prefer_fused(cost - 1, cost));
}
} // namespace
