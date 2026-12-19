/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstdint>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#include "mdtensor/logic/equal.hpp"
#include "mdtensor/logic/greater.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{{0, 1, 3}, md::dims<1>{3}};
    const auto b = md::arange<value_t>(3);
    const auto c = md::equal(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected{
        {true, true, false}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = 1;
    const auto b = md::ones<value_t>(1);
    const auto c = md::equal(a, b);

    static_assert(md::md_c<decltype(c)>);
    constexpr md::tensor<bool, md::extents<index_t, 1>> expected{{true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3>>{{0, 1, 3}};
    constexpr auto b = md::arange<3, value_t>();
    constexpr auto c = md::equal(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 3>> expected{
        {true, true, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = 1;
    constexpr auto b = md::ones<value_t>(md::extents<index_t, 1>{});
    constexpr auto c = md::equal(a, b);

    static_assert(md::md_c<decltype(c)>);
    constexpr md::tensor<bool, md::extents<index_t, 1>> expected{{true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(run_time, mixed_tensor_comparisons) {
    using namespace md::operators;
    using shape = md::extents<std::size_t, 2>;
    const md::tensor<std::int32_t, shape> a{{16777216, 16777217}};
    const md::tensor<float, shape> b{{0x1p24f, 0x1p24f}};
    const md::tensor<bool, shape> expected{{true, false}};

    static_assert(md::md_c<decltype(a == b)>);
    EXPECT_MD_EQ(md::equal(a, b), expected);
    EXPECT_MD_EQ(a == b, expected);
    EXPECT_FALSE(md::array_equal(a, b));
    EXPECT_FALSE(md::array_equiv(b, a));

    const md::tensor<bool, shape> expected_greater{{false, true}};
    EXPECT_MD_EQ(md::greater(a, b), expected_greater);
    EXPECT_MD_EQ(a > b, expected_greater);
}

TEST(run_time, numpy_float64_rounding) {
    using namespace md::operators;
    using shape = md::extents<std::size_t, 2>;
    constexpr auto n = std::int64_t{1} << 53;
    const md::tensor<std::int64_t, shape> a{{n, n + 1}};
    const md::tensor<double, shape> b{{0x1p53, 0x1p53}};
    const md::tensor<bool, shape> expected{{true, true}};

    static_assert(md::md_c<decltype(b == a)>);
    EXPECT_MD_EQ(md::equal(a, b), expected);
    EXPECT_MD_EQ(b == a, expected);
    EXPECT_TRUE(md::array_equal(a, b));
    EXPECT_TRUE(md::array_equiv(0x1p53, a));

    const md::tensor<bool, shape> expected_greater{{false, false}};
    static_assert(md::md_c<decltype(a > 0x1p53)>);
    EXPECT_MD_EQ(md::greater(a, b), expected_greater);
    EXPECT_MD_EQ(a > 0x1p53, expected_greater);
}
