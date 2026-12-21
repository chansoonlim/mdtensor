/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <array>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/manipulation/expand_dims.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/expand_dims.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims(x, md::axes<0>{});

    const md::core::tensor<value_t, md::core::extents<index_t, 1, 2>> expected{
        {1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims(x, md::axes<1>{});

    const md::core::tensor<value_t, md::core::extents<index_t, 2, 1>> expected{
        {1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims(x, md::axes<0, 1>{});

    const auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 1, 2>>{{1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};
    const auto y = md::core::expand_dims(x, md::axes<2, 0>{});

    const auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2, 1>>{{1, 2}};
    EXPECT_MD_EQ(y, expected);
}

TEST(run_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    EXPECT_MD_EQ(md::core::expand_dims<1>(x), md::core::expand_dims<-1>(x));
    EXPECT_MD_EQ(md::core::expand_dims<0>(x), md::core::expand_dims<-2>(x));

    EXPECT_MD_EQ((md::core::expand_dims<0, 2>(x)),
                 (md::core::expand_dims<2, 0>(x)));
    EXPECT_MD_EQ((md::core::expand_dims<0, 2>(x)),
                 (md::core::expand_dims<0, -1>(x)));
}

TEST(run_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    const value_t x = 1;

    const md::core::tensor<value_t, md::core::extents<index_t, 1>> expected{
        {1}};
    EXPECT_MD_EQ(md::core::expand_dims<0>(x), expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2>>{{1, 2}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<0>(x), expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 2, 1>>{{1, 2}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<1>(x), expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 1, 2>>{{1, 2}};
    STATIC_ASSERT_MD_EQ((md::core::expand_dims<0, 1>(x)), expected);
}

TEST(compile_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1, 2, 1>>{{1, 2}};
    STATIC_ASSERT_MD_EQ((md::core::expand_dims<2, 0>(x)), expected);
}

TEST(compile_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::core::tensor<value_t, md::core::extents<index_t, 2>>{{1, 2}};

    STATIC_ASSERT_MD_EQ(md::core::expand_dims<1>(x),
                        md::core::expand_dims<-1>(x));
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<0>(x),
                        md::core::expand_dims<-2>(x));

    STATIC_ASSERT_MD_EQ((md::core::expand_dims<0, 2>(x)),
                        (md::core::expand_dims<2, 0>(x)));
    STATIC_ASSERT_MD_EQ((md::core::expand_dims<0, 2>(x)),
                        (md::core::expand_dims<0, -1>(x)));
}

TEST(compile_time, 6) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr value_t x = 1;

    constexpr auto expected =
        md::core::tensor<value_t, md::core::extents<index_t, 1>>{{1}};
    STATIC_ASSERT_MD_EQ(md::core::expand_dims<0>(x), expected);
}

namespace {
namespace ex = md::core::stdex;
using Matrix = md::tensor<int, md::extents<std::size_t, 2, 3>>;

template <typename T>
concept CanExpand = requires(T &&x) { md::expand_dims<0>(std::forward<T>(x)); };

template <typename T>
concept CanExpandSequence =
    requires(T &&x) { md::expand_dims(std::forward<T>(x), md::axes<0>{}); };

static_assert(CanExpand<Matrix &> && CanExpandSequence<const Matrix &>);
static_assert(!CanExpand<Matrix> && !CanExpandSequence<Matrix>);
static_assert(!CanExpand<int> && !CanExpandSequence<int>);

constexpr bool expand_transpose() {
    // NumPy 2.3.5: np.expand_dims(x.T, axis=(-1, 0)) for int32 x of shape
    // (2,3).
    Matrix x{{1, 2, 3, 4, 5, 6}};
    auto y = md::expand_dims(md::transpose(x), md::axes<-1, 0>{});
    using shape = md::extents<std::size_t, 1, 3, 2, 1>;
    static_assert(std::is_same_v<typename decltype(y)::extents_type, shape>);
    y(0, 2, 1, 0) = 42;
    return y.stride(1) == 1 && y.stride(2) == 3 && x(1, 2) == 42 &&
           &y(0, 0, 1, 0) == &x(1, 0);
}

TEST(ExpandDims, EmptyAxesPreserveView) {
    Matrix x{{1, 2, 3, 4, 5, 6}};
    const auto y = md::expand_dims(x, md::axes<>{});
    static_assert(std::is_same_v<typename decltype(y)::extents_type,
                                 typename Matrix::extents_type>);
    EXPECT_EQ(&y(1, 2), &x(1, 2));
}

TEST(ExpandDims, TransposeSharesStorage) {
    static_assert(expand_transpose());
    EXPECT_TRUE(expand_transpose());
}

TEST(ExpandDims, StridedColumnRetainsDynamicExtent) {
    md::tensor<int, md::dims<2>> x{{1, 2, 3, 4, 5, 6}, 2, 3};
    const auto col = md::submdspan(x, md::full_extent, 1);
    auto y = md::expand_dims(col, md::axes<-1, 0>{});
    using shape = md::extents<std::size_t, 1, md::dyn, 1>;
    static_assert(std::is_same_v<typename decltype(y)::extents_type, shape>);
    EXPECT_EQ(y.extent(1), 2u);
    EXPECT_EQ(y.stride(1), 3u);
    EXPECT_EQ(&y(0, 1, 0), &x(1, 1));
    x(0, 1) = 42;
    EXPECT_EQ(y(0, 0, 0), 42);
}

TEST(ExpandDims, PreservesContiguousLayoutAndReadOnlyElements) {
    using E = md::extents<std::size_t, 2, 3>;
    const int data[]{1, 2, 3, 4, 5, 6};
    const auto a = md::expand_dims<1>(md::mdspan<const int, E>{data});
    const auto b =
        md::expand_dims<1>(md::mdspan<const int, E, ex::layout_left>{data});
    static_assert(
        std::is_same_v<typename decltype(a)::layout_type, ex::layout_right>);
    static_assert(
        std::is_same_v<typename decltype(b)::layout_type, ex::layout_left>);
    static_assert(std::is_const_v<typename decltype(b)::element_type>);
    EXPECT_EQ(&a(1, 0, 0), data + 3);
    EXPECT_EQ(&b(1, 0, 0), data + 1);
}

TEST(ExpandDims, BroadcastAndEmptyViews) {
    const md::tensor<int, md::extents<std::size_t, 3>> row{{1, 2, 3}};
    const auto y = md::expand_dims<1>(md::broadcast_to(row, md::dims<2>{2, 3}));
    static_assert(std::is_const_v<typename decltype(y)::element_type>);
    EXPECT_EQ(y.stride(0), 0u);
    EXPECT_EQ(&y(1, 0, 2), &row(2));

    using E = md::dims<2>;
    constexpr md::mdspan<const int, E, ex::layout_stride> empty{
        nullptr, ex::layout_stride::mapping<E>{
                     E{0, 3}, std::array<std::size_t, 2>{7, 2}}};
    constexpr auto z = md::expand_dims<0>(empty);
    static_assert(z.data_handle() == nullptr && z.size() == 0);
    static_assert(z.extent(0) == 1 && z.extent(1) == 0 && z.extent(2) == 3);
    static_assert(z.stride(1) == 7 && z.stride(2) == 2);
}

struct Shift {
    using element_type = int;
    using data_handle_type = int *;
    using reference = int &;
    using offset_policy = ex::default_accessor<int>;

    std::size_t start;
    constexpr operator offset_policy() const { return {}; }
    constexpr int &access(int *p, std::size_t i) const { return p[start + i]; }
    constexpr int *offset(int *p, std::size_t i) const { return p + start + i; }
};

TEST(ExpandDims, PreservesStatefulAccessor) {
    int data[6]{};
    using E = md::extents<std::size_t, 3>;
    const md::mdspan<int, E, ex::layout_stride, Shift> x{
        data, ex::layout_stride::mapping<E>{E{}, std::array<std::size_t, 1>{2}},
        Shift{1}};
    const auto y = md::expand_dims<1>(x);
    EXPECT_EQ(y.accessor().start, 1u);
    EXPECT_EQ(&y(2, 0), &data[5]);
}

} // namespace
