/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"
#include "tests/common/property.hpp"

#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/core/manipulation/reshape.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(6);

    const md::core::tensor<value_t, md::extents<index_t, 3, 2>> expected{
        {0, 1, 2, 3, 4, 5}};
    EXPECT_MD_EQ(md::core::reshape(a, md::extents<index_t, 3, 2>{}), expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(6);

    const md::core::tensor<value_t, md::extents<index_t, 2, 3>> expected{
        {0, 1, 2, 3, 4, 5}};
    EXPECT_MD_EQ(md::core::reshape(a, md::extents<index_t, 2, 3>{}), expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::core::tensor<value_t, md::extents<index_t, 2, 3>>{
        {1, 2, 3, 4, 5, 6}};

    const md::core::tensor<value_t, md::extents<index_t, 6>> expected{
        {1, 2, 3, 4, 5, 6}};
    EXPECT_MD_EQ(md::core::reshape(a, 6), expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<6>();

    constexpr md::core::tensor<value_t, md::extents<index_t, 3, 2>> expected{
        {0, 1, 2, 3, 4, 5}};
    STATIC_ASSERT_MD_EQ(md::core::reshape(a, md::extents<index_t, 3, 2>{}),
                        expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<6>();

    constexpr md::core::tensor<value_t, md::extents<index_t, 2, 3>> expected{
        {0, 1, 2, 3, 4, 5}};
    STATIC_ASSERT_MD_EQ(md::core::reshape(a, md::extents<index_t, 2, 3>{}),
                        expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::core::tensor<value_t, md::extents<index_t, 2, 3>>{
        {1, 2, 3, 4, 5, 6}};

    constexpr md::core::tensor<value_t, md::extents<index_t, 6>> expected{
        {1, 2, 3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(md::core::reshape(a, 6), expected);
}

TEST(ReshapeCopyMode, SameStaticShapePreservesSharingAndConstness) {
    constexpr auto check = [] {
        using shape = md::extents<std::size_t, 2, 2>;
        using md::core::CopyMode;
        md::tensor<int, shape> input{{1, 2, 3, 4}};
        const auto &source = input;
        auto view = md::reshape<CopyMode::FALSE>(input, shape{});
        auto read_only = md::reshape<CopyMode::FALSE>(source, shape{});
        auto automatic = md::reshape(input, shape{});
        auto copy = md::reshape<CopyMode::TRUE>(input, shape{});

        static_assert(md::mdspan_c<decltype(view)>);
        static_assert(md::mdspan_c<decltype(read_only)>);
        static_assert(
            std::is_const_v<typename decltype(read_only)::element_type>);
        static_assert(md::mdspan_c<decltype(automatic)>);
        static_assert(md::mdarray_c<decltype(copy)>);

        view(1, 0) = 9;
        return view.data_handle() == input.data() &&
               read_only.data_handle() == input.data() && input(1, 0) == 9 &&
               read_only(1, 0) == 9 && automatic(1, 0) == 9 && copy(1, 0) == 3;
    };
    static_assert(check());
    EXPECT_TRUE(check());
}

TEST(ReshapeCopyMode, SameDynamicShapeAndMixedExtentsShareStorage) {
    using md::core::CopyMode;
    md::tensor<int, md::dims<2>> input{{1, 2, 3, 4}, 2, 2};
    auto view = md::reshape<CopyMode::FALSE>(input, input.extents());
    auto mixed = md::reshape<CopyMode::FALSE>(
        input, md::extents<std::size_t, 2, md::dyn>{2});
    view(1, 1) = 8;
    EXPECT_EQ(input(1, 1), 8);
    EXPECT_EQ(mixed(1, 1), 8);
}

TEST(ReshapeCopyMode, RejectsNarrowTargetBeforeBuildingView) {
    md::tensor<int, md::dims<1>> values(md::dims<1>{400});
    const auto target = md::dims<2, std::uint8_t>{20, 20};
    EXPECT_THROW(static_cast<void>(
                     md::reshape<md::core::CopyMode::FALSE>(values, target)),
                 std::length_error);
}

TEST(ReshapeCopyMode, GeneratedPaddedViewsFollowLogicalOffsets) {
    namespace ex = md::core::stdex;
    using md::core::CopyMode;
    using Right =
        md::core::mdarray<int, md::dims<2>, ex::layout_right_padded<8>>;
    using Left = md::core::mdarray<int, md::dims<2>, ex::layout_left_padded<8>>;
    md_test::for_cases(0x5ab1u, 64, [](auto &rng) {
        const int n = rng.integer(1, 32);
        Right row(1, n);
        Left col(n, 1);
        const auto target = md::dims<1>{n};
        auto r = md::reshape<CopyMode::FALSE>(row, target);
        auto c = md::reshape<CopyMode::FALSE>(col, target);
        EXPECT_EQ(r.data_handle(), row.data());
        EXPECT_EQ(c.data_handle(), col.data());
        for (int i = 0; i < n; ++i) {
            r(i) = i + 1;
            c(i) = -i - 1;
            EXPECT_EQ(row(0, i), i + 1);
            EXPECT_EQ(col(i, 0), -i - 1);
        }

        Right rows(2, n);
        if (n % 8 != 0) {
            EXPECT_THROW(static_cast<void>(md::reshape<CopyMode::FALSE>(
                             rows, md::dims<1>{2 * n})),
                         std::invalid_argument);
        } else {
            auto flat = md::reshape<CopyMode::FALSE>(rows, md::dims<1>{2 * n});
            EXPECT_EQ(flat.data_handle(), rows.data());
        }
    });
}
