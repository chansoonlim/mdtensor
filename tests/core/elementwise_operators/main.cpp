/**
 * @file
 * @brief Operator eligibility and ordinary and tagged assignment contracts.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <concepts>
#include <cstdint>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/mdtensor.hpp"
#endif

namespace {
namespace md = mdtensor;
template <typename T> using Row = md::tensor<T, md::extents<std::size_t, 3>>;

template <typename T>
concept implicit_plus = requires(T x) { x + 1; };
static_assert(!implicit_plus<Row<int>>);

using namespace md::operators;

template <typename L, typename R>
concept has_plus = requires(L x, R y) { md::operators::operator+(x, y); };
template <typename L, typename R>
concept has_bit_and = requires(L x, R y) { x & y; };
template <typename L, typename R>
concept has_add_assign = requires(L x, R y) { x += y; };
template <typename T>
concept has_div_assign = requires(T x) { x /= 2.; };
template <typename T>
concept has_sub_assign = requires(T x) { x -= true; };
template <typename T>
concept has_shift_assign = requires(T x) { x <<= true; };

TEST(ElementwiseOperators, Constraints) {
    static_assert(!md::operators::detail::binary_operands_c<int, double>);
    static_assert(std::same_as<decltype(1 + 2.), double>);
    static_assert(has_plus<int, Row<int>> && has_plus<Row<int>, double>);
    static_assert(has_bit_and<Row<int>, int>);
    static_assert(!has_bit_and<Row<int>, double>);
    static_assert(!has_bit_and<Row<std::int64_t>, std::uint64_t>);

    using View = md::mdspan<const int, md::extents<std::size_t, 3>>;
    using Tagged = decltype(md::noalias(std::declval<Row<int> &>()));
    static_assert(!has_add_assign<const Row<int>, int>);
    static_assert(!has_add_assign<View, int>);
    static_assert(has_add_assign<Tagged, int>);
    static_assert(!has_add_assign<Row<int>, double>);
    static_assert(!has_add_assign<Tagged, double>);
    static_assert(!has_div_assign<Row<int>> && !has_div_assign<Tagged>);
    static_assert(has_div_assign<Row<double>>);
    static_assert(!has_sub_assign<Row<bool>>);
    static_assert(!has_shift_assign<Row<bool>>);
}

constexpr bool assignments() {
    Row<int> a{{2, 3, 4}};
    auto *p = &((a += a(0)) *= 2);
    if (p != &a || a(0) != 8 || a(1) != 10 || a(2) != 12) {
        return false;
    }
    auto v = md::to_mdspan(a);
    auto &r = (v -= 1);
    if (&r != &v) {
        return false;
    }
    const auto mod = (md::noalias(a) %= 5);
    static_assert(md::mdspan_c<decltype(mod)>);
    if (mod.data_handle() != a.data() || mod(0) != 2 || mod(1) != 4 ||
        mod(2) != 1) {
        return false;
    }
    Row<double> d{{2., 4., 6.}};
    const auto divided = (md::always_copy(d) /= 2.);
    return divided.data_handle() == d.data() && d(0) == 1. && d(2) == 3.;
}

TEST(ElementwiseOperators, ReturnTypesAndScalarSnapshot) {
    static_assert(assignments());
    EXPECT_TRUE(assignments());
}

TEST(ElementwiseOperators, BitwiseAndComparison) {
    Row<int> a{{1, 2, 3}};
    auto &r = (((a |= 4) &= 7) ^= 1);
    EXPECT_EQ(&r, &a);
    const auto shifted = (md::noalias(a) <<= 1);
    EXPECT_EQ(shifted.data_handle(), a.data());
    EXPECT_MD_EQ(a, (Row<int>{{8, 14, 12}}));
    static_cast<void>(md::always_copy(a) >>= 1);
    EXPECT_MD_EQ(a, (Row<int>{{4, 7, 6}}));
    EXPECT_MD_EQ(5 < a, (Row<bool>{{false, true, true}}));
    EXPECT_MD_EQ(a == 6, (Row<bool>{{false, false, true}}));
}

TEST(ElementwiseOperators, OverlapPreservesOriginalInput) {
    int values[]{1, 2, 3, 4};
    using View = md::mdspan<int, md::extents<std::size_t, 3>>;
    View source(values), target(values + 1);
    auto &assigned = (target += source);
    EXPECT_EQ(&assigned, &target);
    EXPECT_MD_EQ(target, (Row<int>{{3, 5, 7}}));
    const auto copied = (md::always_copy(target) += source);
    EXPECT_EQ(copied.data_handle(), values + 1);
    EXPECT_MD_EQ(target, (Row<int>{{4, 8, 12}}));
}
} // namespace
