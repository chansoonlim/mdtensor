/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/manipulation/broadcast.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/expand_dims.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4}, md::dims<2>{2, 2}};

    const auto a_t = md::transpose(a);

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 3, 2, 4}};
    EXPECT_MD_EQ(a_t, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1, 2, 3, 4}, md::dims<1>{4}};
    const auto a_t = md::transpose(a);

    const md::tensor<value_t, md::extents<index_t, 4>> expected{{1, 2, 3, 4}};
    EXPECT_MD_EQ(a_t, expected);
}

TEST(run_time, 3) {
    using index_t = std::size_t;

    const auto a = md::ones(md::dims<3>{1, 2, 3});
    const auto a_t = md::transpose(a, md::axes<1, 0, 2>{});

    EXPECT_TRUE(
        md::is_same_extents(a_t.extents(), md::extents<index_t, 2, 1, 3>{}));
}

TEST(run_time, 4) {
    using index_t = std::size_t;

    const auto a = md::ones(md::dims<4>{2, 3, 4, 5});
    const auto a_t = md::transpose(a);

    EXPECT_TRUE(
        md::is_same_extents(a_t.extents(), md::extents<index_t, 5, 4, 3, 2>{}));
}

TEST(run_time, 5) {
    using index_t = std::size_t;

    const auto a = md::reshape(md::arange(3 * 4 * 5), md::dims<3>{3, 4, 5});
    const auto a_t = md::transpose(a, md::axes<-1, 0, -2>{});

    EXPECT_TRUE(
        md::is_same_extents(a_t.extents(), md::extents<index_t, 5, 3, 4>{}));
}

TEST(TransposeAxes, PreservesOrderAndDefaultReversal) {
    constexpr md::tensor<int, md::extents<std::size_t, 2, 1, 3>> x{
        {1, 2, 3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(md::transpose(x, md::axes<-1, 0, -2>{}),
                        (md::transpose<2, 0, 1>(x)));
    STATIC_ASSERT_MD_EQ(md::transpose(x, md::axes<>{}), md::transpose(x));

    const auto y = md::transpose(x, md::axes<-1, 0, -2>{});
    EXPECT_EQ(&y(2, 1, 0), &x(1, 0, 2));
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 3, 2, 4}};
    STATIC_ASSERT_MD_EQ(md::transpose(a), expected);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 4>>{{1, 2, 3, 4}};

    constexpr md::tensor<value_t, md::extents<index_t, 4>> expected{
        {1, 2, 3, 4}};
    STATIC_ASSERT_MD_EQ(md::transpose(a), expected);
}

TEST(compile_time, 3) {
    using index_t = std::size_t;

    constexpr auto a = md::ones(md::extents<index_t, 1, 2, 3>{});

    static_assert(md::is_same_extents(md::transpose<1, 0, 2>(a).extents(),
                                      md::extents<index_t, 2, 1, 3>{}));
}

TEST(compile_time, 4) {
    using index_t = std::size_t;

    constexpr auto a = md::ones(md::extents<index_t, 2, 3, 4, 5>{});

    static_assert(md::is_same_extents(md::transpose(a).extents(),
                                      md::extents<index_t, 5, 4, 3, 2>{}));
}

TEST(compile_time, 5) {
    using index_t = std::size_t;

    constexpr auto a =
        md::reshape(md::arange<3 * 4 * 5>(), md::extents<index_t, 3, 4, 5>{});

    static_assert(md::is_same_extents(md::transpose<-1, 0, -2>(a).extents(),
                                      md::extents<index_t, 5, 3, 4>{}));
}

namespace {
using Shape = md::extents<std::size_t, 2>;
using Row = md::tensor<int, Shape>;

template <class T>
concept temporary_views = requires(T x) { md::to_mdspan(std::move(x)); } ||
    requires(T x) { md::to_const_mdspan(std::move(x)); } ||
    requires(T x) { md::to_output_mdspan(std::move(x)); } ||
    requires(T x) { md::transpose(std::move(x)); } ||
    requires(T x) { md::broadcast_to(std::move(x), Shape{}); } ||
    requires(T x) { md::broadcast(std::move(x), x); } ||
    requires(T x) { md::reshape<md::core::CopyMode::FALSE>(std::move(x),
                                                          Shape{}); };

template <class T>
concept temporary_slices = requires(T x) { md::submdspan(std::move(x), 0); } ||
    requires(T x) { md::submdspan_with_space(std::move(x), 0); } ||
    requires(T x) { md::submdspan_from_left(std::move(x), 0); } ||
    requires(T x) { md::submdspan_from_right(std::move(x), 0); };

TEST(ViewLifetime, RejectsTemporaryOwnersAndBorrowsTemporaryViews) {
    static_assert(!temporary_views<int> && !temporary_views<Row>);
    static_assert(!temporary_slices<Row>);
    static_assert(md::mdarray_c<decltype(md::reshape(Row{}, Shape{}))>);

    Row row{{4, 5}};
    auto t = md::transpose(md::to_output_mdspan(row));
    md::submdspan(md::to_mdspan(t), 1)() = 8;
    EXPECT_EQ(row(1), 8);
    const auto [a, b] = md::broadcast(row, md::to_const_mdspan(t));
    EXPECT_EQ(&a(0), &b(0));
}

template <class T, int... Axes>
concept transpose_sequence = requires(T &x) {
    md::transpose(x, md::axes<Axes...>{});
};

template <class T, int... Axes>
concept transpose_pack = requires(T &x) { md::transpose<Axes...>(x); };

TEST(TransposeAxes, ValidatesScalarsAndVectorsBeforeReturningIdentity) {
    static_assert(transpose_sequence<int> && !transpose_sequence<int, 0>);
    static_assert(transpose_pack<int> && !transpose_pack<int, -1>);
    static_assert(transpose_sequence<Row, 0> && transpose_pack<Row, -1>);
    static_assert(!transpose_sequence<Row, 0, 0> && !transpose_pack<Row, 1>);
    static_assert(!transpose_sequence<Row, -2> && !transpose_pack<Row, 0, -1>);
    using Matrix = md::tensor<int, md::dims<2>>;
    static_assert(!transpose_sequence<Matrix, 1, -1>);
}

TEST(TransposeAxes, EmptyDenseAndNarrowStridedSources) {
    md::tensor<int, md::dims<2>> empty(md::dims<2>{2, 0});
    const auto t = md::transpose(empty);
    EXPECT_TRUE(t.empty());
    EXPECT_GT(t.stride(1), 0u);

    using E = md::extents<std::uint8_t, 2, 3>;
    md::tensor<int, E> tiny{{1, 2, 3, 4, 5, 6}};
    const auto expanded = md::expand_dims<1>(md::transpose(tiny));
    EXPECT_EQ(&expanded(2, 0, 1), &tiny(1, 2));
}

TEST(TransposeAxes, BroadcastRepetitionsSurvivePermutationAndInsertion) {
    Row row{{4, 5}};
    const auto t = md::transpose(md::broadcast_to(row, md::dims<2>{3, 2}));
    const auto y = md::expand_dims<1>(t);
    EXPECT_FALSE(t.is_unique());
    EXPECT_FALSE(y.is_unique());
    EXPECT_EQ(t.stride(1), 0u);
    EXPECT_EQ(&y(1, 0, 2), &row(1));
}
} // namespace
