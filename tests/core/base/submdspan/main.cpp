/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/base/submdspan.hpp"
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/copy.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(test, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::core::mdarray<value_t, md::core::extents<index_t, 2, 2>,
                          md::core::stdex::layout_right,
                          std::array<value_t, 9>>{{1, 2, 3, 4, 5, 6, 7, 8, 9}};

    auto b = md::core::submdspan(a, std::pair{0, 1}, 1);

    std::cout << "a: " << md::to_string(a) << std::endl;
    std::cout << "b: " << md::to_string(b) << std::endl;
}

TEST(submdspan, static_range_and_strided_extent) {
    md::tensor<int, md::extents<std::size_t, 6>> a{{0, 1, 2, 3, 4, 5}};

    const auto range = md::core::submdspan(a, md::core::slice<1, 4>{});
    static_assert(decltype(range)::static_extent(0) == 3);
    EXPECT_EQ(range(2), 3);

    const auto view =
        md::core::submdspan(a, md::core::stdex::extent_slice{1, 3, 2});
    ASSERT_EQ(view.extent(0), 3u);
    EXPECT_EQ(view.stride(0), 2u);
    EXPECT_EQ(view(2), 5);
    view(1) = 42;
    EXPECT_EQ(a(3), 42);
}

namespace {
using md::broadcast_to;
using md::submdspan;
using md::submdspan_from_left;
using md::submdspan_from_right;
using md::submdspan_with_space;
using md::to_const_mdspan;
using md::to_mdspan;
using md::to_output_mdspan;

using Shape = md::extents<std::size_t, 2, 2>;
using Owner = md::tensor<int, Shape>;

// Include ADL candidates by deliberately calling each function unqualified.
template <typename T>
concept can_escape =
    requires { to_mdspan(std::declval<T>()); } ||
    requires { to_const_mdspan(std::declval<T>()); } ||
    requires { to_output_mdspan(std::declval<T>()); } ||
    requires { submdspan(std::declval<T>(), 0, md::full_extent); } ||
    requires { submdspan_from_left(std::declval<T>(), 0); } ||
    requires { submdspan_from_right(std::declval<T>(), 0); } ||
    requires { submdspan_with_space<0, 1>(std::declval<T>(), 0); } ||
    requires { broadcast_to(std::declval<T>(), Shape{}); };

TEST(submdspan, AdlRespectsOwnerLifetime) {
    static_assert(!can_escape<Owner> && !can_escape<const Owner>);
    static_assert([] {
        Owner a{{1, 2, 3, 4}};
        const auto &b = a;
        const auto tag = md::noalias(a);
        const auto row = submdspan(to_mdspan(a), 0, md::full_extent);
        row(1) = 8;
        return to_output_mdspan(a).data_handle() == a.data() &&
               to_mdspan(tag).data_handle() == a.data() &&
               to_const_mdspan(b)(0, 1) == 8 &&
               submdspan_from_left(a, 0)(1) == 8 &&
               submdspan_from_right(b, 1)(0) == 8 &&
               submdspan_with_space<0, 1>(a, 0)(1) == 8 &&
               broadcast_to(to_mdspan(b), Shape{})(0, 1) == 8;
    }());

    // Eager operations still read temporaries within a single expression.
    const auto copied = md::copy(Owner{{1, 2, 3, 4}});
    EXPECT_EQ(copied(1, 1), 4);
}
} // namespace
