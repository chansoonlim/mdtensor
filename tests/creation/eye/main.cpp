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

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/eye.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<value_t>(2);

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 0, 0, 1}};
    EXPECT_MD_EQ(out, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<value_t>(3, 1);

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 0, 0, 0, 1, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<2, value_t>();

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 0, 0, 1}};
    EXPECT_MD_EQ(out, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<3, value_t>(1);

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 0, 0, 0, 1, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

namespace {
template <typename T>
concept eye_shape = requires(T shape) { md::eye(shape); };

TEST(Eye, RejectUnsupportedShapeBeforeOverloadSelection) {
    static_assert(eye_shape<unsigned> && eye_shape<md::dims<2>>);
    static_assert(!eye_shape<double> && !eye_shape<bool>);
    static_assert(!eye_shape<md::dims<1>>);
}

TEST(Eye, EmptyKernelSkipsRowsAfterShapeValidation) {
    // NumPy 2.3.5, eye(300000, 0). Neither empty axis needs a row loop.
    using E = md::extents<std::size_t, 300000, 0>;
    constexpr auto empty = md::eye(E{});
    static_assert(empty.extent(0) == 300000 && empty.extent(1) == 0);
    static_assert(md::eye(md::extents<std::size_t, 0, 300000>{}).size() == 0);
    using Batch = md::extents<std::size_t, 3, 300000, 0>;
    static_assert(md::eye(Batch{}).size() == 0);
    md::tensor<int, md::dims<2>> out(2, 0);
    EXPECT_EQ(md::eye<int>(md::dims<2>{2, 0}, 0, out).size(), 0u);
    EXPECT_THROW((void)md::eye<int>(md::dims<2>{3, 0}, 0, out),
                 std::invalid_argument);
}

TEST(Eye, OffsetRangeOnSignedAndUnsignedShapes) {
    // NumPy 2.3.5, np.eye(2, 3, k=k, dtype=np.int8).
    using E = md::extents<int, 2, 3>;
    constexpr auto lo = md::eye(E{}, std::numeric_limits<int>::min());
    constexpr auto hi = md::eye(E{}, std::numeric_limits<int>::max());
    constexpr md::tensor<std::int8_t, E> zero{{0, 0, 0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(lo, zero);
    STATIC_ASSERT_MD_EQ(hi, zero);
    constexpr md::tensor<std::int8_t, E> lower{{0, 0, 0, 1, 0, 0}};
    constexpr md::tensor<std::int8_t, E> upper{{0, 0, 1, 0, 0, 0}};
    EXPECT_MD_EQ(md::eye(md::dims<2, int>{2, 3}, -1), lower);
    EXPECT_MD_EQ(md::eye(md::dims<2>{2, 3}, 2), upper);
    EXPECT_MD_EQ(md::eye(md::dims<2>{2, 3}, -2), zero);
    EXPECT_MD_EQ(md::eye(md::dims<2, int>{2, 3}, 3), zero);
}

template <typename K>
concept eye_offset = requires(K k) {
    md::eye(2, k);
    md::eye<2>(k);
};

TEST(Eye, OffsetRetainsTheCallersIntegerWidth) {
    static_assert(eye_offset<bool> && eye_offset<int> &&
                  eye_offset<std::int64_t>);
    static_assert(!eye_offset<float> && !eye_offset<double>);
    // NumPy 2.3.5, np.eye(2, k=np.int64(2**32), dtype=np.int8).
    constexpr auto far = std::int64_t{1} << 32;
    constexpr md::tensor<std::int8_t, md::extents<std::size_t, 2, 2>> zero{};
    STATIC_ASSERT_MD_EQ(md::eye<2>(far), zero);
    STATIC_ASSERT_MD_EQ(md::eye<2>(std::numeric_limits<std::int64_t>::min()),
                        zero);
    EXPECT_MD_EQ(md::eye(2, -far), zero);
    EXPECT_MD_EQ(md::eye(2, std::numeric_limits<std::uint64_t>::max()), zero);
    EXPECT_MD_EQ(md::eye(2, std::int64_t{-1}), md::eye<2>(-1));
    md::tensor<int, md::extents<std::size_t, 2, 2>> out{{1, 1, 1, 1}};
    static_cast<void>(md::eye<int>(2, far, out));
    EXPECT_MD_EQ(out, zero);
}

TEST(Eye, StandardIntegerConstantsPreserveTheOffset) {
    using upper = std::integral_constant<int, 1>;
    using lower = std::integral_constant<int, -1>;
    using far = std::integral_constant<std::uint64_t, std::uint64_t{1} << 32>;
    struct Convertible {
        constexpr operator int() const { return 1; }
    };
    static_assert(eye_offset<upper> && eye_offset<lower> && eye_offset<far>);
    static_assert(!eye_offset<Convertible>);
    STATIC_ASSERT_MD_EQ(md::eye<2>(upper{}), md::eye<2>(1));
    STATIC_ASSERT_MD_EQ(md::eye<2>(lower{}), md::eye<2>(-1));
    EXPECT_MD_EQ(md::eye(2, far{}), md::eye<2>(2));

    md_test::for_cases(0xE9Eu, 32, [](auto &rng) {
        const int n = rng.integer(0, 16);
        const auto above = md::eye(n, upper{});
        const auto below = md::eye(n, lower{});
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                EXPECT_EQ(above(i, j), j - i == 1);
                EXPECT_EQ(below(i, j), j - i == -1);
            }
        }
    });
}

TEST(Eye, OnlyInferredSquareWidensIndex) {
    const auto out = md::eye(std::uint8_t{20}, -1);
    EXPECT_EQ(out.size(), 400u);
    EXPECT_EQ(out(19, 18), 1);
    EXPECT_EQ(out(19, 19), 0);
    EXPECT_THROW(static_cast<void>(md::eye(md::dims<2, std::uint8_t>{20, 20})),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(md::eye(-1)), std::invalid_argument);
}
} // namespace
