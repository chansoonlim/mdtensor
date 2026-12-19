/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/base/submdspan.hpp"
#include "mdtensor/core/core.hpp"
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
