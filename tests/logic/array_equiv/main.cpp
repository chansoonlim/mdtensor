/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#endif

namespace md = mdtensor;

namespace {
constexpr bool dynamic_equiv(std::size_t n, std::size_t m) {
    const int a[]{2, 2, 2};
    using View = md::mdspan<const int, md::dims<1>>;
    return md::array_equiv(View(a, n), View(a, m));
}

TEST(ArrayEquiv, NonThrowingDynamicShapeCheck) {
    static_assert(!dynamic_equiv(2, 3) && !dynamic_equiv(0, 2));
    static_assert(dynamic_equiv(0, 1) && dynamic_equiv(2, 1));
    EXPECT_FALSE(dynamic_equiv(2, 3));
    EXPECT_TRUE(dynamic_equiv(0, 1));

    static_assert([] {
        int a[]{1, 2};
        using View = md::mdspan<int, md::dims<1>>;
        constexpr auto ranks = std::index_sequence<0, 0>{};
        constexpr auto roles = std::integer_sequence<bool, false, true>{};
        return md::core::can_broadcast(ranks, roles, View(a, 2), View(a, 1)) &&
               !md::core::can_broadcast(ranks, roles, View(a, 1), View(a, 2));
    }());
}

struct FailedRead {
    using reference = int;
    using data_handle_type = const int *;
    using offset_policy = FailedRead;
    using element_type = const int;
    int access(const int *, std::size_t) const {
        throw std::runtime_error("read error");
    }
    const int *offset(const int *p, std::size_t i) const { return p + i; }
};

TEST(ArrayEquiv, PropagatesReadErrorsOnlyForCompatibleShapes) {
    using E = md::dims<1>;
    using Layout = md::core::stdex::layout_right;
    const int data[]{1, 2, 3};
    const md::mdspan<const int, E, Layout, FailedRead> input{
        data, Layout::mapping<E>{E{2}}, FailedRead{}};
    using View = md::mdspan<const int, E>;
    EXPECT_FALSE(md::array_equiv(input, View(data, 3)));
    EXPECT_THROW(static_cast<void>(md::array_equiv(input, View(data, 2))),
                 std::runtime_error);
}
} // namespace

TEST(run_time, 1) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};

    EXPECT_TRUE(md::array_equiv(a, b));
}

TEST(run_time, 2) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{1, 3}, md::dims<1>{2}};

    EXPECT_FALSE(md::array_equiv(a, b));
}

TEST(run_time, 3) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<2>>{{1, 2, 1, 2}, md::dims<2>{2, 2}};

    EXPECT_TRUE(md::array_equiv(a, b));
}

TEST(run_time, 4) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<2>>{{1, 2, 1, 2, 1, 2, 1, 2},
                                                    md::dims<2>{2, 4}};

    EXPECT_FALSE(md::array_equiv(a, b));
}

TEST(run_time, 5) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<2>>{{1, 2, 1, 3}, md::dims<2>{2, 2}};

    EXPECT_FALSE(md::array_equiv(a, b));
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};

    static_assert(md::array_equiv(a, b));
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 3}};

    static_assert(!md::array_equiv(a, b));
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 1, 2}};

    static_assert(md::array_equiv(a, b));
}

TEST(compile_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2, 4>>{
        {1, 2, 1, 2, 1, 2, 1, 2}};

    static_assert(!md::array_equiv(a, b));
}

TEST(compile_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 1, 3}};

    static_assert(!md::array_equiv(a, b));
}
