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
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/copy.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    auto x = md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};
    const auto y = md::to_mdspan(x);
    auto z = md::copy(x);

    x(0) = 10;

    EXPECT_EQ(x(0), y(0));
    EXPECT_NE(x(0), z(0));
}

TEST(run_time, 2) {
    using value_t = double;

    const auto x = md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};
    auto z = md::copy(x);

    static_assert(std::is_const_v<decltype(x)>);
    static_assert(!std::is_const_v<decltype(z)>);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    static_assert([] {
        auto x = md::tensor<value_t, md::extents<index_t, 3>>{{1, 2, 3}};
        const auto y = md::to_mdspan(x);
        auto z = md::copy(x);

        x(0) = 10;

        if (x(0) != y(0)) {
            return false;
        }

        if (x(0) == z(0)) {
            return false;
        }

        return true;
    }());
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{{1, 2, 3}};
    auto z = md::copy(x);

    static_assert(std::is_const_v<decltype(x)>);
    static_assert(!std::is_const_v<decltype(z)>);
}

TEST(CopyDtype, DefinedTruncationAtIntegerBoundaries) {
    using E = md::extents<std::size_t, 6>;
    constexpr md::tensor<double, E> values{
        {200.25, -129.75, -0.5, 127.5, 0x1p64, -0x1p63}};
    constexpr auto signed8 = md::copy<std::int8_t>(values);
    constexpr auto unsigned8 = md::copy<std::uint8_t>(values);
    static_assert(signed8(0) == -56 && signed8(1) == 127 && signed8(3) == 127);
    static_assert(unsigned8(1) == 127 && unsigned8(2) == 0);
    // Extreme values have defined modulo results even beyond int64 range.
    constexpr auto wide = md::copy<std::uint64_t>(values);
    static_assert(wide(4) == 0 && wide(5) == (std::uint64_t{1} << 63));
    EXPECT_EQ(md::copy<std::int8_t>(200.25), -56);
    EXPECT_EQ(md::copy<int>(std::numeric_limits<double>::max()), 0);
    EXPECT_THROW(static_cast<void>(
                     md::copy<int>(std::numeric_limits<double>::infinity())),
                 std::invalid_argument);
}

TEST(CopyDtype, WidenSubnormal) {
    volatile float input = std::numeric_limits<float>::denorm_min();
    const float tiny = input;
    EXPECT_EQ(md::copy<double>(tiny), 0x1p-149);
}
