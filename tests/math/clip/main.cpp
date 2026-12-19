/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/math/clip.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(10);
    const auto out1 = md::clip(a, 1, 8);
    const auto out2 = md::clip(a, 8, 1);

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected1{
        {1, 1, 2, 3, 4, 5, 6, 7, 8, 8}};
    ASSERT_MD_EQ(out1, expected1);
    const md::tensor<value_t, md::extents<index_t, 10>> expected2{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    ASSERT_MD_EQ(out2, expected2);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    auto a = md::arange(10);

    static_cast<void>(md::clip(a, 3, 6, a));

    std::cout << "a: " << md::to_string(a) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 3, 3, 3, 4, 5, 6, 6, 6, 6}};
    ASSERT_MD_EQ(a, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(10);
    const auto out = md::clip(a,
                              md::tensor<value_t, md::extents<index_t, 10>>{
                                  {3, 4, 1, 1, 1, 4, 4, 4, 4, 4}},
                              8);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 4, 2, 3, 4, 5, 6, 7, 8, 8}};
    ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<10>();
    constexpr auto out1 = md::clip(a, 1, 8);
    constexpr auto out2 = md::clip(a, 8, 1);

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected1{
        {1, 1, 2, 3, 4, 5, 6, 7, 8, 8}};
    STATIC_ASSERT_MD_EQ(out1, expected1);
    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected2{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    STATIC_ASSERT_MD_EQ(out2, expected2);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    static_assert([&]() {
        auto a = md::arange<10>();

        static_cast<void>(md::clip(a, 3, 6, a));

        constexpr md::tensor<value_t, md::extents<index_t, 10>> expected{
            {3, 3, 3, 3, 4, 5, 6, 6, 6, 6}};
        return md_test::equal(a, expected);
    }());
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<10>();
    constexpr auto out = md::clip(a,
                                  md::tensor<value_t, md::extents<index_t, 10>>{
                                      {3, 4, 1, 1, 1, 4, 4, 4, 4, 4}},
                                  8);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 4, 2, 3, 4, 5, 6, 7, 8, 8}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

namespace {
template <typename T>
concept can_clip_without_bounds = requires(const T &v) { md::clip(v); };

TEST(Clip, OptionalBoundsAndBooleanLoop) {
    static_assert(!can_clip_without_bounds<bool>);
    static_assert(!can_clip_without_bounds<
                  md::tensor<bool, md::extents<std::size_t, 2>>>);
    static_assert(can_clip_without_bounds<int>);
    static_assert(md::clip<int>(true) == 1);
    static_assert(md::clip(false, true));
    static_assert(!md::clip(true, std::nullopt, false));
}

TEST(Clip, TypedInputsArePromotedTogether) {
    // NumPy 2.3.5, int16, uint16 and float32 in different argument orders.
    constexpr auto i = std::int16_t{1};
    constexpr auto u = std::uint16_t{2};
    static_assert(std::same_as<decltype(md::clip(i, u, 3.f)), float>);
    static_assert(std::same_as<decltype(md::clip(u, i, 3.f)), float>);
    static_assert(std::same_as<decltype(md::clip(i, 3.f, u)), float>);
    static_assert(std::same_as<decltype(md::clip(3.f, u, i)), float>);
    static_assert(std::same_as<decltype(md::clip(i, u, 3.)), double>);
    static_assert(std::same_as<decltype(md::clip(i, u)), std::int32_t>);
    static_assert(std::same_as<decltype(md::clip(std::int32_t{1}, u, 3.f)),
                               double>);
    float out = 0.f;
    static_cast<void>(md::clip(i, u, 3.f, out));
    EXPECT_EQ(out, 2.f);
}

TEST(Clip, SignedZeroAndNaN) {
    // NumPy 2.3.5 retains the input zero only when both limits are present.
    constexpr auto bits = [](double x) {
        return std::bit_cast<std::uint64_t>(x);
    };
    static_assert(bits(md::clip(-0., 0., 1.)) == bits(-0.));
    static_assert(bits(md::clip(0., -1., -0.)) == bits(0.));
    static_assert(bits(md::clip(-0., 0.)) == bits(0.));
    static_assert(bits(md::clip(0., std::nullopt, -0.)) == bits(-0.));
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_MD_EQ_NAN(md::clip(nan, 1., 0.), nan);
    EXPECT_MD_EQ_NAN(md::clip(1., nan, 0.), nan);
    EXPECT_MD_EQ_NAN(md::clip(1., 0., nan), nan);
}
} // namespace
