/**
 * @file
 * @brief Stateful input accessors must survive view changes and snapshots.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/linalg.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;
using Layout = md::core::stdex::layout_right;

// A subview folds the shift into the pointer and switches accessor type.
template <typename T> struct Shift {
    using element_type = T;
    using data_handle_type = T *;
    using reference = T &;
    using offset_policy = md::core::stdex::default_accessor<T>;

    std::size_t start;
    constexpr explicit Shift(std::size_t n) : start(n) {}
    constexpr operator offset_policy() const { return {}; }

    constexpr T &access(T *p, std::size_t i) const { return p[start + i]; }
    constexpr T *offset(T *p, std::size_t i) const { return p + start + i; }
};

template <typename T, typename E> constexpr auto shifted(T *p, E shape) {
    return md::mdspan<T, E, Layout, Shift<T>>(p, Layout::mapping<E>{shape},
                                              Shift<T>{1});
}

constexpr bool check_views() {
    int data[] = {9, 1, 2, 3, 4};
    const auto x = shifted(data, md::dims<2>{2, 2});
    const auto in = md::to_const_mdspan(x);
    const auto row = md::submdspan(in, 1, md::full_extent);
    static_assert(std::same_as<decltype(in(0, 0)), const int &>);
    static_assert(std::same_as<decltype(row(0)), const int &>);

    const auto scalar = shifted(data, md::extents<std::size_t>{});
    const auto b = md::broadcast_to(scalar, md::dims<1>{3});
    const auto t = md::transpose(x);
    t(1, 0) = 7;
    return row(0) == 3 && row(1) == 4 && b(2) == 1 && data[0] == 9 &&
           in(0, 1) == 7 && data[2] == 7;
}

TEST(AccessorAlias, ConstViewsAndSubviewsRetainState) {
    static_assert(check_views());
    EXPECT_TRUE(check_views());
}

template <typename T> void check_reduction() {
    int data[] = {9, 1, 2, 3, 4};
    const auto in = shifted<T>(data, md::dims<2>{2, 2});
    constexpr auto rows = md::axes<0>{};
    const auto sum = md::sum(in, rows);
    EXPECT_EQ(sum(0), 4);
    EXPECT_EQ(sum(1), 6);

    using Row = md::extents<std::size_t, 2>;
    md::tensor<int, Row> out{};
    static_cast<void>(md::sum<int>(in, rows, md::noalias(out)));
    EXPECT_EQ(out(0), 4);
    EXPECT_EQ(out(1), 6);

    md::mdspan<int, Row> last(data + 3, Row{});
    static_cast<void>(md::sum<int>(in, rows, last));
    EXPECT_EQ(last(0), 4);
    EXPECT_EQ(last(1), 6);
}

TEST(AccessorAlias, DynamicReductionWithAndWithoutOverlap) {
    check_reduction<int>();
    check_reduction<const int>();
}

TEST(AccessorAlias, MatrixProductSnapshotsLogicalValues) {
    using E = md::extents<std::size_t, 2, 2>;
    double data[] = {9, 1, 2, 3, 4};
    const auto in = shifted(data, E{});
    const md::tensor<double, E> id{{1, 0, 0, 1}};
    md::mdspan<double, E> out(data + 1, E{});
    static_cast<void>(md::matmul(in, id, md::always_copy(out)));
    const md::tensor<double, E> expected{{1, 2, 3, 4}};
    EXPECT_MD_EQ(out, expected);
}
using Row3 = md::extents<std::size_t, 3>;
constexpr auto split = [](int x, int &plus, int &minus) {
    plus = x;
    minus = -x;
};
constexpr auto roles = std::integer_sequence<bool, true, false, false>{};

constexpr bool check_split() {
    const int src[] = {1, 2, 3};
    int data[7]{};
    const auto a = shifted(data, Row3{});
    md::mdspan<int, Row3> b(data + 4, Row3{});
    md::core::batch(split, roles, md::mdspan<const int, Row3>(src, Row3{}), a,
                    b);
    return data[0] == 0 && data[1] == 1 && data[2] == 2 && data[3] == 3 &&
           data[4] == -1 && data[5] == -2 && data[6] == -3;
}

TEST(AccessorAlias, DisjointWritableReferencesAreAccepted) {
    static_assert(check_split());
    EXPECT_TRUE(check_split());
}

TEST(AccessorAlias, HiddenOutputOverlapIsRejectedBeforeWriting) {
    const int src[] = {1, 2, 3};
    const md::mdspan<const int, Row3> in(src, Row3{});
    std::array<int, 6> data{9, 8, 7, 6, 5, 4};
    const auto before = data;
    const auto a = shifted(data.data(), Row3{});
    md::mdspan<int, Row3> b(data.data() + 3, Row3{});
    EXPECT_THROW(md::core::batch(split, roles, in, a, b),
                 std::invalid_argument);
    EXPECT_EQ(data, before);
    EXPECT_THROW(md::core::batch(split, roles, in, a, md::always_copy(b)),
                 std::invalid_argument);
    EXPECT_EQ(data, before);
}
} // namespace
