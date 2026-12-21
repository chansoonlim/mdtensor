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
#include <bit>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/copy.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(Arange, OmittedStepPreservesTypesAndRoundsTheSecondSeed) {
    const auto stop_only = md::arange(3.f);
    const auto implicit = md::arange(1.1f, 5.1f);
    const auto typed = md::arange(1.1f, 5.1f, 1.f);
    static_assert(
        std::is_same_v<typename decltype(stop_only)::value_type, float>);
    static_assert(
        std::is_same_v<typename decltype(implicit)::value_type, double>);
    static_assert(std::is_same_v<typename decltype(typed)::value_type, float>);
    ASSERT_EQ(implicit.extent(0), 4u);
    EXPECT_EQ(implicit(3), 4.0999996662139892578125);

    // In NumPy 2.3.5 the implicit unit is weak. A typed int32 unit instead
    // promotes the addition to double, changing the truncated second seed.
    const float start = 0x1.fffffep-1f;
    const auto weak = md::arange<int>(start, 5.f);
    const auto real = md::arange<int>(start, 5.f, 1.f);
    const auto integer = md::arange<int>(start, 5.f, 1);
    const auto braced = md::arange<int>(start, 5.f, {1});
    ASSERT_EQ(weak.extent(0), 4u);
    ASSERT_EQ(real.extent(0), 4u);
    ASSERT_EQ(integer.extent(0), 4u);
    ASSERT_EQ(braced.extent(0), 4u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(weak(i), 2 * i);
        EXPECT_EQ(real(i), 2 * i);
        EXPECT_EQ(integer(i), i);
        EXPECT_EQ(braced(i), i);
    }
    const auto explicit_type =
        md::arange<int, float, float, int>(0x1.fffffep-1f, 5.f);
    EXPECT_MD_EQ(explicit_type, integer);
    EXPECT_THROW((void)md::arange(0, 3, {}), std::invalid_argument);
}

TEST(run_time, 1) {
    const auto out = md::arange<int>(0, 5, 0.5);

    const md::tensor<int, md::extents<std::size_t, 10>> expected{
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 2) {
    const auto out = md::arange<int>(-3, 3, 0.5);

    const md::tensor<int, md::extents<std::size_t, 12>> expected{
        {-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 3) {
    const auto out = md::arange(3);

    static_assert(std::integral<typename decltype(out)::value_type>);

    const md::tensor<int, md::extents<std::uint8_t, 3>> expected{{0, 1, 2}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 4) {
    const auto out = md::arange(3.0);

    static_assert(std::floating_point<typename decltype(out)::value_type>);

    const md::tensor<float, md::extents<std::uint8_t, 3>> expected{{0, 1, 2}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 5) {
    const auto out = md::arange(3, 7);

    const md::tensor<int, md::extents<std::uint8_t, 4>> expected{{3, 4, 5, 6}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 6) {
    const auto out = md::arange(3, 7, 2);

    const md::tensor<int, md::extents<std::uint8_t, 2>> expected{{3, 5}};
    EXPECT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 1) {
    constexpr auto out = md::arange<10, int>(0, 0.5);

    constexpr md::tensor<int, md::extents<std::size_t, 10>> expected{
        {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 2) {
    constexpr auto out = md::arange<12, int>(-3, 0.5);

    constexpr md::tensor<int, md::extents<std::size_t, 12>> expected{
        {-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 3) {
    constexpr auto out = md::arange<3>();

    static_assert(std::integral<typename decltype(out)::value_type>);

    constexpr md::tensor<int, md::extents<std::uint8_t, 3>> expected{{0, 1, 2}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 4) {
    constexpr auto out = md::arange<3>(0.0);

    static_assert(std::floating_point<typename decltype(out)::value_type>);

    constexpr md::tensor<float, md::extents<std::uint8_t, 3>> expected{
        {0, 1, 2}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 5) {
    constexpr auto out = md::arange<4>(3);

    constexpr md::tensor<int, md::extents<std::uint8_t, 4>> expected{
        {3, 4, 5, 6}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 6) {
    constexpr auto out = md::arange<2>(3, 2);

    constexpr md::tensor<int, md::extents<std::uint8_t, 2>> expected{{3, 5}};
    STATIC_ASSERT_MD_EQ(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(ArangeLength, FloatingBoundsKeepTheInputPrecision) {
    auto out = md::zeros<bool>(3);
    const auto values = md::arange(0., 0.9, 0.3);
    const auto flags = md::arange<bool>(0., 0.9, 0.3, out);
    EXPECT_EQ(flags.size(), 3u);
    EXPECT_MD_EQ(flags, md::copy<bool>(values));
    EXPECT_EQ(md::arange<bool>(0., 1., 1. / 3.).size(), 3u);
    EXPECT_EQ(md::arange<bool>(0.f, 0.9f, 0.3f).size(), 3u);
}

TEST(ArangeValues, BooleanRangeUsesTheRequestedStepAtZero) {
    // NumPy 2.3.5 rejects bool ranges longer than two. Direct construction
    // avoids a numeric buffer and tests start against -(i * step). A numeric
    // range instead uses the rounded difference of its first two values.
    const auto flags = md::arange<bool>(-1., 1., 0.1);
    ASSERT_EQ(flags.size(), 20u);
    for (std::size_t i = 0; i < flags.size(); ++i)
        EXPECT_EQ(flags(i), i != 10);
    const auto numeric = md::arange(-1., 1., 0.1);
    EXPECT_TRUE(md::copy<bool>(numeric)(10));
}

TEST(ArangeLength, IntegerCeilingAndMixedDirections) {
    const auto x = md::arange(0, 5, 2);
    EXPECT_MD_EQ(x, md::arange<3>(0, 2));
    EXPECT_MD_EQ(md::arange<bool>(0, 5, 2), md::copy<bool>(x));
    const auto down = md::arange(5u, 0u, -2);
    EXPECT_MD_EQ(down, md::arange<3>(5, -2));
    EXPECT_EQ(md::arange<bool>(5u, 0u, -2).size(), down.size());
    EXPECT_EQ(md::arange(2, 2, -1).size(), 0u);
    EXPECT_EQ(md::arange(-3, 3u, 2).size(), 3u);
    EXPECT_EQ(md::arange(-3, 4u, 2).size(), 4u);
}

TEST(ArangeLength, OppositeDirectionIsEmpty) {
    static_assert(md::arange(-3).size() == 0);
    static_assert(md::arange(0, 3, -1).size() == 0);
    EXPECT_EQ(md::arange(5, 0).size(), 0u);
    EXPECT_EQ(md::arange(0u, 3u, -1).size(), 0u);
    EXPECT_EQ(md::arange(-3.).size(), 0u);
    static_assert(md::arange(4.f, 0.f, 1.f).size() == 0);
    EXPECT_EQ(md::arange(0., 3., -0.5).size(), 0u);

    auto empty = md::zeros<int>(0);
    EXPECT_EQ(md::arange(3, 0, 1, empty).extent(0), 0u);
    auto wrong = md::zeros<int>(1);
    EXPECT_THROW(static_cast<void>(md::arange(3, 0, 1, wrong)),
                 std::invalid_argument);
}

TEST(ArangeLength, RoundsTheQuotientBeforeTakingTheCeiling) {
    constexpr auto n = std::int64_t{1} << 53;
    static_assert(md::arange(0, n + 1, n).size() == 1);
    EXPECT_EQ(md::arange(0, n + 2, n).size(), 2u);
    EXPECT_EQ(md::arange(n + 1, 0, -n).size(), 1u);
    EXPECT_EQ(md::arange(0, n + 3, n + 2).size(), 1u);

    // Rounding start and stop before subtracting would give four elements.
    const md::tensor<std::int64_t, md::extents<std::size_t, 3>> expected{
        {n, n + 1, n + 2}};
    EXPECT_MD_EQ(md::arange(n, n + 3), expected);
}

TEST(ArangeLength, RoundsLargeLengthsWithoutAllocating) {
    if constexpr (std::numeric_limits<std::ptrdiff_t>::digits >= 54) {
        constexpr auto n = std::int64_t{1} << 53;
        EXPECT_EQ(md::detail::arange_length(0, n + 1, 2), n / 2);
        EXPECT_EQ(md::detail::arange_length(0, n + 3, 2), n / 2 + 2);
        EXPECT_EQ(md::detail::arange_length(0, n + 1, 1), n);
        EXPECT_EQ(md::detail::arange_length(0, n + 3, 1), n + 4);
        EXPECT_EQ(md::detail::arange_length(0, 2 * n + 3, 2), n + 2);
    }
}

TEST(ArangeLength, IntegralExtremes) {
    using I = std::numeric_limits<std::int64_t>;
    using U = std::numeric_limits<std::uint64_t>;
    constexpr auto near = md::arange<2, bool>(I::max(), 1 - I::max());
    static_assert(near(0) && near(1));
    constexpr auto exact = md::arange<2, bool>(I::max(), -I::max());
    static_assert(exact(0) && !exact(1));
    const auto large = md::arange(I::min(), I::max(), I::max());
    ASSERT_EQ(large.size(), 2u);
    EXPECT_EQ(large(0), I::min());
    EXPECT_EQ(large(1), -1);
    EXPECT_EQ(md::arange<bool>(I::min(), U::max(), I::max()).size(), 3u);
    EXPECT_EQ(md::arange<bool>(I::max(), I::min(), I::min()).size(), 2u);
}

TEST(ArangeLength, RejectsInvalidLengthBeforeAllocation) {
    EXPECT_THROW(static_cast<void>(md::arange(0, 3, 0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(0, 3, 0.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange(
                     std::numeric_limits<double>::infinity(), 0., 1.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange(
                     0., std::numeric_limits<double>::quiet_NaN(), 1.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(
                     0., 1., std::numeric_limits<double>::infinity())),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange(0., 1.e30, 1.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::arange<bool>(
                     0, std::numeric_limits<std::uint64_t>::max(), 1)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::detail::arange_length(
                     std::numeric_limits<std::int64_t>::min(),
                     std::numeric_limits<std::uint64_t>::max(), 1)),
                 std::invalid_argument);
}

TEST(ArangeLength, ChecksRoundedIndexLimitsBeforeClamping) {
    using Index = std::numeric_limits<std::ptrdiff_t>;
    if constexpr (Index::digits == 63) {
        constexpr auto bound = std::uint64_t{1} << 63;
        EXPECT_EQ(md::detail::arange_length(0, bound - 513, 1), bound - 1024);
        EXPECT_THROW(
            static_cast<void>(md::detail::arange_length(0, bound - 512, 1)),
            std::invalid_argument);
        EXPECT_EQ(md::arange(bound + 1024, 0, 1).size(), 0u);
        EXPECT_THROW(static_cast<void>(md::arange(bound + 1025, 0, 1)),
                     std::invalid_argument);
    }

    constexpr auto lower = static_cast<long double>(Index::min());
    EXPECT_EQ(md::arange(0.L, lower - 0.5L, 1.L).size(), 0u);
    EXPECT_THROW(static_cast<void>(md::arange(0.L, lower * 2, 1.L)),
                 std::invalid_argument);
    constexpr auto end = -lower - 0.5L;
    EXPECT_THROW(static_cast<void>(md::detail::arange_length(0.L, end, 1.L)),
                 std::invalid_argument);
}

// NumPy 2.3.5, np.arange(np.int32(2147483646), np.float64(2147483649)).
TEST(ArangeValues, StopParticipatesInDtypeInference) {
    const auto values = md::arange(std::int32_t{2147483646}, 2147483649.0);
    static_assert(
        std::is_same_v<typename decltype(values)::value_type, double>);
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(values(0), 2147483646.);
    EXPECT_EQ(values(1), 2147483647.);
    EXPECT_EQ(values(2), 2147483648.);
}

TEST(ArangeValues, UsesTheEffectiveStepInTheRequestedDtype) {
    // NumPy 2.3.5, integer inputs with dtype=float32 at the 24-bit boundary.
    constexpr auto flat = md::arange<4, float>(16777216, 1);
    static_assert(flat(0) == 16777216.f && flat(3) == flat(0));
    constexpr auto up = md::arange<4, float>(16777217, 1);
    static_assert(up(0) == 16777216.f && up(1) == 16777218.f &&
                  up(3) == 16777222.f);

    auto storage = md::zeros<double>(4);
    const auto down = md::arange<float>(16777217., 16777213., -1., storage);
    EXPECT_EQ(down(0), 16777216.);
    EXPECT_EQ(down(3), down(0));
}

TEST(ArangeValues, FloatSamplesDoNotAccumulateRoundingError) {
    // np.arange(float32(0), float32(1), float32(1e-5), dtype=float32)
    const auto values = md::arange(0.f, 1.f, 1.e-5f);
    static_assert(std::is_same_v<typename decltype(values)::value_type, float>);
    ASSERT_EQ(values.size(), 100000u);
    EXPECT_EQ(values(99999), 0.9999899864196777f);
    for (std::size_t i = 1; i < values.size(); ++i) {
        ASSERT_LT(values(i - 1), values(i));
    }
}

TEST(ArangeValues, WiderOutputOnlyChangesStorage) {
    const auto values = md::arange(0.f, 1000.f, 0.1f);
    auto storage = md::zeros<double>(values.size());
    const auto wide = md::arange(0.f, 1000.f, 0.1f, storage);
    ASSERT_EQ(wide.size(), 10000u);
    for (std::size_t i = 0; i < wide.size(); ++i) {
        ASSERT_EQ(wide(i), static_cast<double>(values(i)));
    }
}

TEST(ArangeLength, MixedPrecisionPreservesIntegerDistance) {
    // NumPy 2.3.5, typed int32 endpoints and a float32 step.
    const auto single = md::arange(16777216, 16777217, 1.f);
    ASSERT_EQ(single.size(), 1u);
    EXPECT_EQ(single(0), 16777216.);
    EXPECT_EQ(md::arange(16777216, 16777219, 1.f).size(), 3u);
    EXPECT_EQ(md::arange(0, 7, .7f).size(), 11u);
    EXPECT_EQ(md::arange(7, 0, -.7f).size(), 11u);
    EXPECT_EQ(md::arange(0.f, 7.f, .7f).size(), 10u);

    constexpr auto x = std::int64_t{1} << 53;
    static_assert(md::detail::arange_length(x, x + 1, 1.) == 1);
    static_assert(md::detail::arange_length(x + 1, x, -1.) == 1);
    static_assert(md::detail::arange_length(-2, 3u, 0.5f) == 10);
}

TEST(ArangeLength, UnderflowKeepsFirstSampleOnlyInRange) {
    EXPECT_EQ(md::arange(0., 1e-200, 1e200).size(), 1u);
    EXPECT_EQ(md::arange(0., -1e-200, -1e200).size(), 1u);
    EXPECT_EQ(md::arange(0., -1e-200, 1e200).size(), 0u);
    EXPECT_EQ(md::arange(0., 0., 1e200).size(), 0u);
    EXPECT_THROW(static_cast<void>(md::arange<int>(1.e20, 2.e20, 1.e20)),
                 std::invalid_argument);
}

TEST(ArangeLength, SubtractsEndpointsBeforePromotingForDivision) {
    // NumPy 2.3.5, float32 endpoints with a float64 step. The float32
    // difference is exactly one, the float64 difference is just above one.
    static_assert(md::arange(.1f, 1.1f, 1.).size() == 1);
    static_assert(md::arange(1.1f, .1f, -1.).size() == 1);
    const auto forward = md::arange(.1f, 1.1f, 1.);
    static_assert(
        std::is_same_v<typename decltype(forward)::value_type, double>);
    ASSERT_EQ(forward.size(), 1u);
    EXPECT_EQ(forward(0), static_cast<double>(.1f));
    const auto reverse = md::arange(1.1f, .1f, -.25);
    ASSERT_EQ(reverse.size(), 4u);
    EXPECT_EQ(reverse(3), static_cast<double>(1.1f) - .75);
}

TEST(ArangeLength, MixedSignEndpointsPromoteBeforeDivision) {
    // NumPy 2.3.5, int16 and uint16 endpoints, float32 step.
    constexpr std::int16_t lo = 0;
    constexpr std::uint16_t hi = 7;
    static_assert(md::arange<float>(lo, hi, .7f).size() == 11);
    static_assert(md::arange<float>(hi, lo, -.7f).size() == 11);
    const auto forward = md::arange<float>(lo, hi, .7f);
    const auto reverse = md::arange<float>(hi, lo, -.7f);
    ASSERT_EQ(forward.size(), 11u);
    ASSERT_EQ(reverse.size(), 11u);
    EXPECT_FLOAT_EQ(forward(10), 7.f);
    EXPECT_EQ(md::arange<float>(lo, std::int16_t{7}, .7f).size(), 10u);

    // NumPy defaults to float64 here. Keep the C++ sample type independent
    // of the wider arithmetic used to calculate the length.
    const auto inferred = md::arange(lo, hi, .7f);
    static_assert(
        std::is_same_v<typename decltype(inferred)::value_type, float>);
    EXPECT_MD_EQ(inferred, forward);
    EXPECT_EQ(md::arange<double>(lo, hi, .7f)(10), 6.9999998807907104);
}

TEST(ArangeLength, CrossingZeroRoundsTheDistanceOnce) {
    // NumPy 2.3.5, int64 endpoints and float64 step. Each start rounds
    // to a power of two, but the distance is one representable step larger.
    constexpr std::int64_t start = 9007199254740993LL;
    static_assert(md::arange(-start, std::int64_t{1}, 0x1p53).size() == 2);
    static_assert(md::arange(start, std::int64_t{-1}, -0x1p53).size() == 2);

    md_test::for_cases(0xA2A9u, 64, [](auto &rng) {
        const int exponent = rng.integer(53, 62);
        const auto base = std::int64_t{1} << exponent;
        const auto half = std::int64_t{1} << (exponent - 53);
        const auto step = static_cast<double>(base);
        for (int sign : {-1, 1}) {
            const auto range =
                md::arange(-sign * (base + half), sign * half, sign * step);
            ASSERT_EQ(range.size(), 2u);
            EXPECT_EQ(range(0), -sign * step);
            EXPECT_EQ(range(1), 0.);
        }
    });
}

TEST(ArangeLength, MixedEndpointsRetainTheCarryAndTheHalfUlp) {
    // NumPy 2.3.5 with Python integer endpoints and a float64 step. Mixed
    // np.int64 / np.uint64 scalars would promote before subtraction. Keep
    // the exact C++ integer distance instead. Binary64 spacing is 4096.
    constexpr auto lo = std::numeric_limits<std::int64_t>::min();
    constexpr auto hi = std::uint64_t{1} << 63;
    static_assert(md::arange(lo, hi + 2048, 0x1p64).size() == 1);
    static_assert(md::arange(lo, hi + 2049, 0x1p64).size() == 2);
    // An odd significand rounds up on a tie.
    constexpr auto next = 0x1.0000000000001p64;
    static_assert(md::arange(lo, hi + 6143, next).size() == 1);
    static_assert(md::arange(lo, hi + 6144, next).size() == 2);
    md_test::for_cases(0x65B1u, 64, [=](auto &rng) {
        const auto extra = rng.integer(0, 4096);
        const auto expected = extra > 2048 ? 2u : 1u;
        EXPECT_EQ(md::arange(lo, hi + extra, 0x1p64).size(), expected);
        EXPECT_EQ(md::arange(hi + extra, lo, -0x1p64).size(), expected);
    });
}

TEST(ArangeValues, RoundsOffsetsBeforeAddingTheFirstSample) {
    // NumPy 2.3.5 with explicitly typed float32 and float64 inputs and
    // matching dtype gives exactly zero at index five in both ranges.
    constexpr auto single = md::arange<10>(-19.f, 3.8f);
    constexpr auto wide = md::arange<10>(-9., 1.8);
    static_assert(single(5) == 0.f && wide(5) == 0.);

    // Scaling by a power of two preserves every rounding decision.
    md_test::for_cases(0xA2F1u, 64, [&](auto &rng) {
        const int exponent = rng.integer(-70, 70);
        const auto check = [&](auto bound, auto step, const auto &reference) {
            using T = decltype(bound);
            for (const auto sign : {T{-1}, T{1}}) {
                const auto scale = std::ldexp(sign, exponent);
                const auto stop = bound * scale;
                const auto values = md::arange(-stop, stop, step * scale);
                const auto fixed = md::arange<10>(-stop, step * scale);
                ASSERT_EQ(values.size(), reference.size());
                for (std::size_t i = 0; i < reference.size(); ++i) {
                    EXPECT_EQ(values(i), reference(i) * scale);
                    EXPECT_EQ(fixed(i), reference(i) * scale);
                }
            }
        };
        check(19.f, 3.8f, single);
        check(9., 1.8, wide);
    });
}

TEST(ArangeLength, KeepsExtendedPrecisionThroughTheCeiling) {
    // NumPy 2.3.5 on x86 gives one element for this longdouble range.
    // Keep the representable sample at 1 when it is strictly below stop.
    constexpr int digits = std::numeric_limits<long double>::digits;
    static_assert(digits <= 60 ||
                  md::arange(0.L, 1.L + 0x1p-60L, 1.L).size() == 2);
    if constexpr (digits > 60) {
        md_test::for_cases(0xA2E1u, 64, [](auto &rng) {
            const int exponent = rng.integer(53, digits - 1);
            const auto epsilon = std::ldexp(1.L, -exponent);
            const auto stride = std::ldexp(1.L, rng.integer(-70, 70));
            for (const auto step : {-stride, stride}) {
                const auto stop = step * (1.L + epsilon);
                const auto values = md::arange(0.L, stop, step);
                ASSERT_EQ(values.size(), 2u);
                EXPECT_EQ(values(1), step);
                EXPECT_EQ(md::arange(0.L, step, step).size(), 1u);
            }
        });
    }
}

TEST(ArangeValues, MixedBooleanInputsKeepTheIntegerResidual) {
    // NumPy 2.3.5, int32 start and float32 step with dtype=bool.
    // The second sample is 1, which would disappear in float32.
    constexpr auto pair = md::arange<2, bool>(std::int32_t{16777217}, -0x1p24f);
    static_assert(pair(0) && pair(1));

    md_test::for_cases(0xA2B1u, 64, [](auto &rng) {
        const auto base = std::int32_t{1} << rng.integer(24, 29);
        const auto residual = rng.integer(-7, 7);
        for (const int sign : {-1, 1}) {
            const std::int32_t integer = sign * (base + residual);
            const float real = sign * static_cast<float>(base);
            const std::int32_t stop = -sign * 32;
            const auto a = md::arange<bool>(integer, stop, -real);
            const auto b = md::arange<bool>(real, stop, -integer);
            ASSERT_EQ(a.size(), 2u);
            ASSERT_EQ(b.size(), 2u);
            EXPECT_TRUE(a(0) && b(0));
            EXPECT_EQ(a(1), residual != 0);
            EXPECT_EQ(b(1), residual != 0);
        }
    });
}

TEST(ArangeLength, RoundsTheDivisionBeforeTakingTheCeiling) {
    // NumPy 2.3.5, np.arange(0., n * .7, .7) for n in range(1, 90).
    // Only these three binary64 quotients round above the integer.
    static_assert(md::arange(0., 10.5, .7).size() == 16);
    for (std::size_t n = 1; n < 90; ++n) {
        const volatile double stop = n * .7;
        const auto range = md::arange(0., double(stop), .7);
        EXPECT_EQ(range.size(), n + (n == 15 || n == 30 || n == 60));
    }
}

TEST(ArangeValues, FloatSeedPreservesTheIntegerTieBreaker) {
    // NumPy 2.3.5 with Python integer start and step, np.float64 stop
    // and dtype=np.float32 gives 2^64. The exact sum is one unit above
    // the halfway point, so direct rounding chooses the next float.
    constexpr auto n = std::uint64_t{1} << 63;
    constexpr auto halfway = n + (std::uint64_t{1} << 40);
    static_assert(md::arange<2, float>(n, halfway)(1) == 0x1p64f);
    static_assert(md::arange<2, float>(n, halfway + 1)(1) == 0x1.000002p64f);
    const auto values = md::arange<float>(n, 0x1.8p64, halfway + 1);
    ASSERT_EQ(values.size(), 2u);
    EXPECT_EQ(values(1), 0x1.000002p64f);
}

TEST(ArangeValues, RoundsTheIntegerSeedOnce) {
    // NumPy 2.3.5, Python integer start and step, np.float64 stop.
    // At 2^64 the float64 spacing is 4096. An extra unit breaks the tie.
    constexpr auto n = std::uint64_t{1} << 63;
    static_assert(md::arange<2, double>(n, n + 2049)(1) ==
                  0x1.0000000000001p64);
    static_assert(md::arange<2, double>(n, n + 6143)(1) ==
                  0x1.0000000000001p64);
    constexpr auto lo = std::numeric_limits<std::int64_t>::min();
    static_assert(md::arange<2, double>(lo, lo)(1) == -0x1p64);
    static_assert(md::arange<2, double>(lo, n + 1)(1) == 1.);

    md_test::for_cases(0xA265u, 64, [](auto &rng) {
        constexpr auto base = std::uint64_t{1} << 63;
        const auto unit = rng.integer(0, 31);
        const int side = rng.integer(-1, 1);
        const auto check = [&]<typename T>() {
            constexpr auto spacing = std::uint64_t{1}
                                     << (65 - std::numeric_limits<T>::digits);
            const auto offset = unit * spacing + spacing / 2 + side;
            const bool up = side > 0 || (side == 0 && unit % 2 != 0);
            const T expected = T{0x1p64} + (unit + up) * spacing;
            const auto fixed = md::arange<2, T>(base, base + offset);
            const auto values = md::arange<T>(base, 0x1.8p64, base + offset);
            ASSERT_EQ(values.size(), 2u);
            EXPECT_EQ(values(1), expected);
            EXPECT_EQ(fixed(1), expected);
        };
        check.template operator()<double>();
        check.template operator()<float>();

        const auto residual = rng.integer(-128, 128);
        const auto bottom = std::numeric_limits<std::int64_t>::min();
        const auto pair = md::arange<2, double>(base + residual, bottom);
        EXPECT_EQ(pair(1), residual);
    });
}

TEST(ArangeLength, TinyDistanceAndStride) {
    // NumPy 2.3.5. Adjacent normal endpoints can have a subnormal distance.
    const auto check = []<class T>() {
        using U =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr T t = std::numeric_limits<T>::min();
        constexpr T u = std::numeric_limits<T>::denorm_min();
        const volatile T a = t, b = t + u, step = u;
        const auto one = md::arange(T(a), T(b), T(a));
        ASSERT_EQ(one.size(), 1u);
        EXPECT_EQ(one(0), t);
        EXPECT_EQ(md::arange(T(b), T(a), T(a)).size(), 0u);
        EXPECT_EQ(md::arange(T(b), T(a), -a).size(), 1u);
        const auto x = md::arange(-step, T(b), T(a));
        ASSERT_EQ(x.size(), 2u);
        EXPECT_EQ(std::bit_cast<U>(x(0)), std::bit_cast<U>(-u));
        EXPECT_EQ(std::bit_cast<U>(x(1)), std::bit_cast<U>(t - u));
        const auto y = md::arange(T{}, T(4 * u), T(step));
        ASSERT_EQ(y.size(), 4u);
        for (U i = 0; i < 4; ++i)
            EXPECT_EQ(std::bit_cast<U>(y(i)), i);
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

TEST(ArangeValues, ValidateOnlyTheIntegerSeedsBeforeWriting) {
    // NumPy 2.3.5, int32 inputs and dtype=int8/uint8. An out-of-range
    // integer seed raises OverflowError. Later terms still wrap.
    using I = std::int8_t;
    using U = std::uint8_t;
    static_assert(md::arange<I>(200, 200, 1).size() == 0);
    static_assert(md::arange<I>(127, 128, 1)(0) == 127);
    static_assert(md::arange<U>(0, 3, 256)(0) == 0);
    constexpr auto seq = md::arange<4, I>(126, 1);
    static_assert(seq(0) == 126 && seq(1) == 127 && seq(2) == -128 &&
                  seq(3) == -127);
    EXPECT_MD_EQ(md::arange<I>(126, 130, 1), seq);
    EXPECT_THROW((void)md::arange<I>(200, 203, 1), std::invalid_argument);
    EXPECT_THROW((void)md::arange<I>(127, 130, 1), std::invalid_argument);
    EXPECT_THROW((void)md::arange<U>(-1, 3, 1), std::invalid_argument);
    EXPECT_THROW((void)md::arange<U>(0, -3, -1), std::invalid_argument);
    md::tensor<int, md::extents<std::size_t, 2>> out{{9, 9}};
    EXPECT_THROW((void)md::arange<I>(128, 126, -1., out),
                 std::invalid_argument);
    EXPECT_THROW((void)md::arange<I>(127, 129, 1, out), std::invalid_argument);
    EXPECT_THROW((void)md::arange<I>(-128., -130., -1, out),
                 std::invalid_argument);
    EXPECT_EQ(out(0), 9);
    EXPECT_EQ(out(1), 9);
}

TEST(ArangeValues, CheckTheExactSecondIntegerSeedAcrossSignedness) {
    using I = std::int64_t;
    using U = std::uint64_t;
    constexpr I lo = std::numeric_limits<I>::min();
    constexpr I hi = std::numeric_limits<I>::max();
    constexpr U top = std::numeric_limits<U>::max();
    static_assert(md::arange<2, I>(lo, top)(1) == hi);
    static_assert(md::arange<2, U>(top, lo)(1) == static_cast<U>(hi));
    static_assert(md::arange<1, U>(top, 1)(0) == top);
    EXPECT_THROW(((void)md::arange<2, I>(lo + 1, top)), std::invalid_argument);
    EXPECT_THROW(((void)md::arange<2, I>(lo, -1)), std::invalid_argument);
    EXPECT_THROW(((void)md::arange<2, I>(hi, 1u)), std::invalid_argument);
    EXPECT_THROW(((void)md::arange<2, U>(top, 1)), std::invalid_argument);
    EXPECT_THROW(((void)md::arange<2, I>(top, lo)), std::invalid_argument);
}

TEST(ArangeValues, ContiguousAndStridedOffsetsMatchConstantEvaluation) {
    const auto check = []<class T>() {
        constexpr unsigned n = 127;
        constexpr auto expected = md::arange<n>(T{-19}, T{3.8});
        md::tensor<T, md::extents<unsigned, n, 2>> storage{};
        auto column = md::submdspan(storage, md::full_extent, 0);
        const volatile T a = -19, d = T{3.8};
        const auto line = md::arange<n>(T(a), T(d));
        (void)md::arange<n>(T(a), T(d), column);
        for (unsigned i = 0; i < n; ++i) {
            EXPECT_EQ(line(i), expected(i));
            EXPECT_EQ(column(i), expected(i));
            EXPECT_EQ(storage(i, 1), T{});
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
