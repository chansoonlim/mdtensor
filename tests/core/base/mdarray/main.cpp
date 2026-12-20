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
#include <stdexcept>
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

namespace {

template <typename Array, typename Source>
constexpr bool accepts_temporary_storage =
    requires { Array({Source{1, 2}}, typename Array::extents_type{}); } ||
    requires { Array({Source{1, 2}}, typename Array::mapping_type{}); } ||
    requires { Array({Source{1, 2}}, 2); } ||
    requires { Array{{Source{1, 2}}}; } ||
    std::is_constructible_v<Array, Source, typename Array::extents_type> ||
    std::is_constructible_v<Array, typename Array::extents_type, Source>;

template <typename Array>
constexpr bool accepts_temporary_c_array =
    requires { Array({{1, 2}}, typename Array::extents_type{}); };

TEST(mdarray, BorrowedValuesPreserveArgumentOrder) {
    using Span = std::span<int, 2>;
    using Array = md::core::mdarray<int, md::dims<2>,
                                    md::core::stdex::layout_right, Span>;
    static_assert([] {
        std::array<int, 2> data{1, 2}, shape{2, 1};
        const Span values(data);
        Span axes(shape);
        // A mutable span lvalue still prefers shape first. Two exact
        // spans also retain shape first, even with braced storage.
        const auto correct = [&](const Array &a) {
            return a.extent(0) == 2 && a.extent(1) == 1 &&
                   a.data() == data.data();
        };
        return correct(Array(values, shape)) &&
               correct(Array(Span(data), shape)) &&
               correct(Array(shape, values)) && correct(Array(axes, data)) &&
               correct(Array(values, axes)) &&
               correct(Array(Span(shape), values)) &&
               correct(Array({values}, Span(shape)));
    }());

    std::array<int, 2> data{1, 2}, shape{2, 1};
    const Span values(data);
    Array a(values, shape);
    a(0, 0) = 99;
    EXPECT_EQ(data[0], 99);
    EXPECT_EQ(shape[0], 2);
    shape[0] = 3;
    EXPECT_THROW(static_cast<void>(Array(values, shape)), std::length_error);
}

TEST(mdarray, BorrowedValuesCheckSourceBeforeImplicitConversion) {
    using E = md::extents<std::size_t, 2>;
    using L = md::core::stdex::layout_right;
    using Read = md::core::mdarray<const int, E, L, std::span<const int>>;
    using Fixed = md::core::mdarray<const int, E, L, std::span<const int, 2>>;
    using Dynamic =
        md::core::mdarray<const int, md::dims<1>, L, std::span<const int>>;
    using Pair = std::array<int, 2>;
    static_assert(!accepts_temporary_c_array<Read>);
    static_assert(!accepts_temporary_c_array<Fixed>);
    static_assert(!accepts_temporary_storage<Read, Pair>);
    static_assert(!accepts_temporary_storage<Read, std::vector<int>>);
    static_assert(!accepts_temporary_storage<Fixed, Pair>);
    static_assert(!accepts_temporary_storage<Dynamic, Pair>);
    static_assert(!accepts_temporary_storage<Dynamic, std::vector<int>>);

    static_assert([] {
        Pair a{1, 2};
        const Read live({a}, E{});
        const Fixed mapped({a}, Fixed::mapping_type{});
        const Dynamic sized({std::span{a}}, 2);
        return live.data() == a.data() && mapped.data() == a.data() &&
               sized.data() == a.data() && sized(1) == 2;
    }());

    std::vector<int> values{1, 2};
    const Read view({values}, E{});
    const Read counted({values.data(), 2}, E{});
    const Read range({values.begin(), values.end()}, E{});
    values[1] = 42;
    EXPECT_EQ(view(1), 42);
    EXPECT_EQ(counted(1), 42);
    EXPECT_EQ(range(1), 42);
    EXPECT_THROW(static_cast<void>(Read({values.data(), 1}, E{})),
                 std::length_error);
}

} // namespace
