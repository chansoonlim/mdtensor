
/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <compare>
#include <cstdint>
#include <limits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/base/comparison.hpp"
#endif

namespace md = mdtensor;

TEST(compile_time, signed_unsigned) {
    constexpr std::int32_t x = -1;
    constexpr std::uint32_t y = std::numeric_limits<std::uint32_t>::max();

    static_assert(!md::core::cmp_equal(x, y));
    static_assert(md::core::cmp_not_equal(x, y));

    static_assert(md::core::cmp_less(x, y));
    static_assert(md::core::cmp_less_equal(x, y));
    static_assert(!md::core::cmp_greater(x, y));
    static_assert(!md::core::cmp_greater_equal(x, y));

    static_assert(md::core::cmp_greater(y, x));
    static_assert(md::core::cmp_greater_equal(y, x));
}

TEST(compile_time, integer_limits) {
    constexpr auto x = std::numeric_limits<std::int64_t>::max();
    constexpr auto y = std::numeric_limits<std::uint64_t>::max();

    static_assert(!md::core::cmp_equal(x, y));
    static_assert(md::core::cmp_less(x, y));
    static_assert(md::core::cmp_greater(y, x));

    constexpr auto z = std::numeric_limits<std::int64_t>::min();

    static_assert(md::core::cmp_less(z, std::uint64_t{0}));
}

TEST(compile_time, boolean) {
    static_assert(md::core::cmp_equal(true, 1));
    static_assert(md::core::cmp_equal(false, 0));
    static_assert(md::core::cmp_not_equal(true, 0));
    static_assert(md::core::cmp_less(false, true));
}

TEST(compile_time, character) {
    static_assert(md::core::cmp_equal(char{1}, 1));
    static_assert(md::core::cmp_equal(wchar_t{1}, 1));
    static_assert(md::core::cmp_equal(char8_t{1}, 1));
    static_assert(md::core::cmp_equal(char16_t{1}, 1));
    static_assert(md::core::cmp_equal(char32_t{1}, 1));
}

TEST(compile_time, floating_point) {
    static_assert(md::core::cmp_equal(1.0, 1));
    static_assert(md::core::cmp_not_equal(1.5, 1));

    static_assert(md::core::cmp_less(1.5, 2));
    static_assert(md::core::cmp_less_equal(2.0, 2));
    static_assert(md::core::cmp_greater(2.5, 2));
    static_assert(md::core::cmp_greater_equal(2.0, 2));
}

TEST(compile_time, nan) {
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();

    static_assert(!md::core::cmp_equal(nan, nan));
    static_assert(md::core::cmp_not_equal(nan, nan));

    static_assert(!md::core::cmp_less(nan, 0.0));
    static_assert(!md::core::cmp_less_equal(nan, 0.0));
    static_assert(!md::core::cmp_greater(nan, 0.0));
    static_assert(!md::core::cmp_greater_equal(nan, 0.0));
}

TEST(compile_time, infinity) {
    constexpr auto inf = std::numeric_limits<double>::infinity();

    static_assert(md::core::cmp_equal(inf, inf));
    static_assert(md::core::cmp_equal(-inf, -inf));
    static_assert(md::core::cmp_not_equal(inf, -inf));

    static_assert(md::core::cmp_greater(inf, 0.0));
    static_assert(md::core::cmp_less(-inf, 0.0));
    static_assert(md::core::cmp_less(-inf, inf));
}

TEST(compile_time, mixed_integer_float) {
    using order = std::partial_ordering;
    constexpr auto check = [](auto a, auto b, order expected) {
        return md::core::cmp_equal(a, b) == (expected == 0) &&
               md::core::cmp_not_equal(a, b) == (expected != 0) &&
               md::core::cmp_less(a, b) == (expected < 0) &&
               md::core::cmp_less_equal(a, b) == (expected <= 0) &&
               md::core::cmp_greater(a, b) == (expected > 0) &&
               md::core::cmp_greater_equal(a, b) == (expected >= 0);
    };
    constexpr auto both = [=](auto a, auto b, order expected) {
        return check(a, b, expected) && check(b, a, 0 <=> expected);
    };

    constexpr auto lo = std::numeric_limits<std::int64_t>::lowest();
    constexpr auto hi = std::numeric_limits<std::int64_t>::max();
    constexpr auto umax = std::numeric_limits<std::uint64_t>::max();
    constexpr auto n = std::int64_t{1} << 53;

    // NumPy compares integers exactly, even for int64 and uint64.
    static_assert(both(n + 1, std::uint64_t{n}, order::greater));

    // int32 + float32 and int64 + float64 both promote to float64.
    static_assert(both(std::int32_t{16777217}, 0x1p24f, order::greater));
    static_assert(both(n + 1, 0x1p53, order::equivalent));
    static_assert(both(-n - 1, -0x1p53, order::equivalent));
    static_assert(both(n + 2, 0x1p53, order::greater));
    static_assert(both(lo, -0x1p63, order::equivalent));
    static_assert(both(hi, 0x1p63, order::equivalent));
    static_assert(both(umax, 0x1p64, order::equivalent));
    static_assert(both(0u, -0., order::equivalent));
    static_assert(both(0u, -0.5, order::greater));
    static_assert(both(-1, -1.5, order::greater));
    static_assert(both(1, 1.5, order::less));
    static_assert(both(lo, -std::numeric_limits<double>::infinity(),
                       order::greater));
    static_assert(both(umax, std::numeric_limits<double>::infinity(),
                       order::less));
    static_assert(both(hi, std::numeric_limits<double>::quiet_NaN(),
                       order::unordered));
}

TEST(run_time, mixed_nan_is_unordered) {
    volatile double input = std::numeric_limits<double>::quiet_NaN();
    const double nan = input;
    EXPECT_FALSE(md::core::cmp_equal(1, nan));
    EXPECT_TRUE(md::core::cmp_not_equal(1, nan));
    EXPECT_FALSE(md::core::cmp_less(1, nan));
    EXPECT_FALSE(md::core::cmp_less_equal(1, nan));
    EXPECT_FALSE(md::core::cmp_greater(nan, 1));
    EXPECT_FALSE(md::core::cmp_greater_equal(nan, 1));
}
