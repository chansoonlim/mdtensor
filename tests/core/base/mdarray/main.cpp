/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#endif

namespace md = mdtensor;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = md::core::stdex::layout_right,
          typename Container = std::vector<ElementType>>
constexpr bool assigned = requires {
    typename md::core::mdarray<ElementType, Extents, LayoutPolicy, Container>;
};

template <typename ElementType, typename Extents,
          typename LayoutPolicy = md::core::stdex::layout_right,
          typename Container = std::vector<ElementType>>
constexpr bool is_constexpr = std::is_trivially_copyable_v<
    md::core::mdarray<ElementType, Extents, LayoutPolicy, Container>>;

TEST(test, constexpr) {
    using value_t = int;
    using index_t = std::size_t;

    static_assert(
        is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_right, std::array<value_t, 4>>);
    static_assert(
        is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_left, std::array<value_t, 4>>);

    static_assert(
        is_constexpr<value_t, md::core::dextents<index_t, 2>,
                     md::core::stdex::layout_right, std::array<value_t, 4>>);
    static_assert(
        is_constexpr<value_t, md::core::dextents<index_t, 2>,
                     md::core::stdex::layout_left, std::array<value_t, 4>>);

    static_assert(
        is_constexpr<value_t, md::core::dims<2>, md::core::stdex::layout_right,
                     std::array<value_t, 4>>);
    static_assert(
        is_constexpr<value_t, md::core::dims<2>, md::core::stdex::layout_left,
                     std::array<value_t, 4>>);

    static_assert(
        is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_right, std::span<value_t>>);

    static_assert(
        is_constexpr<value_t *, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_right, std::array<value_t *, 4>>);

    static_assert(
        is_constexpr<std::array<value_t, 2>, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_right,
                     std::array<std::array<value_t, 2>, 4>>);

    static_assert(
        is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                     md::core::stdex::layout_right, std::array<value_t, 6>>);
}

TEST(test, not_constexpr) {
    using value_t = int;
    using index_t = std::size_t;

    static_assert(
        !is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                      md::core::stdex::layout_right, std::vector<value_t>>);
    static_assert(
        !is_constexpr<value_t, md::core::extents<index_t, 2, 2>,
                      md::core::stdex::layout_left, std::vector<value_t>>);
    static_assert(!is_constexpr<value_t, md::core::extents<index_t>>);
    static_assert(!is_constexpr<value_t, md::core::extents<index_t, 2, 2>>);
    static_assert(!is_constexpr<value_t, md::core::dextents<index_t, 2>>);
}

TEST(test, assigned) {
    using value_t = int;
    using index_t = std::size_t;

    static_assert(assigned<value_t, md::core::extents<index_t>>);
    static_assert(assigned<value_t, md::core::extents<index_t, 2, 2>>);
    static_assert(
        assigned<value_t, md::core::extents<index_t, md::core::dyn, 2>>);
    static_assert(assigned<value_t, md::core::dextents<index_t, 2>>);
    static_assert(assigned<value_t, md::core::dims<3>>);
}

TEST(mdarray, values_first_initialization) {
    using fixed_t = md::tensor<int, md::extents<std::size_t, 2, 2>>;
    constexpr fixed_t fixed{{1, 2, 3, 4}};
    static_assert(fixed(1, 0) == 3);

    using matrix_t = md::tensor<int, md::dims<2>>;
    std::vector<int> values{1, 2, 3, 4};
    const auto *data = values.data();
    const matrix_t copy{values, 2, 2};
    values[1] = 9;
    EXPECT_EQ(copy(0, 1), 2);

    const matrix_t moved{std::move(values), md::dims<2>{2, 2}};
    EXPECT_EQ(moved.data(), data);
    EXPECT_EQ(moved(0, 1), 9);

    const matrix_t mapped{{1, 2, 3, 4}, moved.mapping(), std::allocator<int>{}};
    EXPECT_EQ(mapped(1, 1), 4);
}
