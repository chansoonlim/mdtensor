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
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/linspace.hpp"
#include "mdtensor/random/generator/splitmix64.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/random/uniform.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    const auto out = md::linspace(5, 2.0, 3.0, true);

    const md::tensor<float, md::extents<std::size_t, 5>> expected{
        {2, 2.25, 2.5, 2.75, 3}};
    EXPECT_MD_ALLCLOSE(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 2) {
    const auto out = md::linspace(5, 2.0, 3.0, false);

    const md::tensor<float, md::extents<std::size_t, 5>> expected{
        {2, 2.2, 2.4, 2.6, 2.8}};
    EXPECT_MD_ALLCLOSE(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 1) {
    constexpr auto out = md::linspace<5>(2.0, 3.0, true);

    constexpr md::tensor<float, md::extents<std::size_t, 5>> expected{
        {2, 2.25, 2.5, 2.75, 3}};
    STATIC_ASSERT_MD_ALLCLOSE(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 2) {
    constexpr auto out = md::linspace<5>(2.0, 3.0, false);

    constexpr md::tensor<float, md::extents<std::size_t, 5>> expected{
        {2, 2.2, 2.4, 2.6, 2.8}};
    STATIC_ASSERT_MD_ALLCLOSE(out, expected);

    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr index_t ext1 = 2;
    constexpr index_t ext2 = 3;
    constexpr index_t num = 10;

    constexpr auto start =
        md::random::uniform<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, ext1, ext2>{}, 0, 1, std::nullopt,
            md::random::seed_t{0});
    constexpr auto stop =
        md::random::uniform<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, ext1, ext2>{}, 2, 3, std::nullopt,
            md::random::seed_t{1});

    std::cout << "start: " << md::to_string(start) << std::endl;
    std::cout << "stop: " << md::to_string(stop) << std::endl;

    constexpr auto out1 = md::linspace<num, 0>(start, stop, true);
    constexpr auto out2 = md::linspace<num, 1>(start, stop, true);
    constexpr auto out3 = md::linspace<num, 2>(start, stop, true);
    constexpr auto out4 = md::linspace<num, -1>(start, stop, true);
    constexpr auto out5 = md::linspace<num, -2>(start, stop, true);
    constexpr auto out6 = md::linspace<num, -3>(start, stop, true);

    static_assert(md::is_same_extents(out1.extents(),
                                      md::extents<index_t, num, ext1, ext2>{}));
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out1, 0, md::full_extent, md::full_extent), start);
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out1, num - 1, md::full_extent, md::full_extent), stop);

    static_assert(md::is_same_extents(out2.extents(),
                                      md::extents<index_t, ext1, num, ext2>{}));
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out2, md::full_extent, 0, md::full_extent), start);
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out2, md::full_extent, num - 1, md::full_extent), stop);

    static_assert(md::is_same_extents(out3.extents(),
                                      md::extents<index_t, ext1, ext2, num>{}));
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out3, md::full_extent, md::full_extent, 0), start);
    STATIC_ASSERT_MD_EQ(
        md::submdspan(out3, md::full_extent, md::full_extent, num - 1), stop);

    STATIC_ASSERT_MD_EQ(out3, out4);
    STATIC_ASSERT_MD_EQ(out2, out5);
    STATIC_ASSERT_MD_EQ(out1, out6);
}

TEST(Linspace, ZeroAndOneSample) {
    static_assert(md::linspace<0>(2., 3.).size() == 0);
    static_assert(md::linspace<1>(2., 3.)(0) == 2.);
    static_assert(md::linspace<1>(2., 3., false)(0) == 2.);

    for (const bool endpoint : {false, true}) {
        EXPECT_EQ(md::linspace(0, 2., 3., endpoint).size(), 0u);
        EXPECT_EQ(md::linspace(1, 2., 3., endpoint)(0), 2.);
    }

    md::tensor<double, md::dims<1>> out{{42.}, 1};
    EXPECT_THROW(static_cast<void>(md::linspace(0, 2., 3., true, out)),
                 std::invalid_argument);
    EXPECT_EQ(out(0), 42.);
}

TEST(Linspace, TwoDescendingSamplesRespectEndpoint) {
    constexpr auto closed = md::linspace<2>(4., -2.);
    constexpr auto open = md::linspace<2>(4., -2., false);
    static_assert(closed(0) == 4. && closed(1) == -2.);
    static_assert(open(0) == 4. && open(1) == 1.);
    EXPECT_MD_EQ(md::linspace(2, 4., -2.), closed);
    EXPECT_MD_EQ(md::linspace(2, 4., -2., false), open);
}

TEST(Linspace, FloatSamplesDoNotAccumulateRoundingErrors) {
    // NumPy 2.3.5: np.linspace(np.float32(0), np.float32(1), 100001).
    const auto x = md::linspace(100001, 0.f, 1.f);
    static_assert(std::is_same_v<typename decltype(x)::value_type, float>);
    ASSERT_EQ(x.extent(0), 100001u);
    EXPECT_FLOAT_EQ(x(50000), 0.5f);
    EXPECT_FLOAT_EQ(x(99999), 0.99999f);
    EXPECT_EQ(x(0), 0.f);
    EXPECT_EQ(x(100000), 1.f);
    for (std::size_t i = 1; i < x.size(); ++i) {
        ASSERT_LT(x(i - 1), x(i));
    }
}

TEST(Linspace, WiderOutputPreservesCalculationType) {
    using Shape = md::extents<std::size_t, 11>;
    md::tensor<double, Shape> out{};
    const auto expected = md::linspace<11, 0, float>(1. / 3., 2. / 3.);
    const auto actual = md::linspace<0, float>(11, 1. / 3., 2. / 3., true, out);
    EXPECT_MD_EQ(actual, expected);
    EXPECT_EQ(out(0), static_cast<float>(1. / 3.));
    EXPECT_EQ(out(10), static_cast<float>(2. / 3.));
}

TEST(Linspace, BroadcastEndpointsAroundTheSampleAxis) {
    constexpr md::tensor<float, md::extents<std::size_t, 2, 1>> start{{0, 2}};
    constexpr md::tensor<float, md::extents<std::size_t, 2>> stop{{4, 8}};
    constexpr md::tensor<float, md::extents<std::size_t, 2, 3, 2>> expected{
        {0, 0, 2, 4, 4, 8, 2, 2, 3, 5, 4, 8}};
    constexpr auto actual = md::linspace<3, -2>(start, stop);
    STATIC_ASSERT_MD_EQ(actual, expected);
    EXPECT_MD_EQ(md::linspace<-2>(3, start, stop), expected);
}

TEST(Linspace, OverlappingEndpointsAndStridedOutput) {
    using Storage = md::tensor<double, md::extents<std::size_t, 3, 2, 2>>;
    Storage storage{{10, -1, 0, -1, 0, -1, 0, -1, 2, -1, 4, -1}};
    auto out = md::submdspan(storage, md::full_extent, md::full_extent, 0);
    auto start = md::submdspan(out, 2, md::full_extent);
    // The first write replaces the scalar stop needed by the second column.
    static_cast<void>(md::linspace(3, start, out(0, 0), true, out));
    const Storage expected{{2, -1, 4, -1, 6, -1, 7, -1, 10, -1, 10, -1}};
    EXPECT_MD_EQ(storage, expected);
}

TEST(Linspace, IntegralDtypeFloorsBeforeStorage) {
    // NumPy 2.3.5, np.linspace(-1., 1., 5, dtype=np.int32)
    constexpr auto x = md::linspace<5, 0, int>(-1., 1.);
    static_assert(std::is_same_v<typename decltype(x)::value_type, int>);
    static_assert(x(0) == -1 && x(1) == -1 && x(2) == 0 && x(3) == 0 &&
                  x(4) == 1);
    constexpr auto one = md::linspace<1, 0, int>(-0.1, 3.);
    static_assert(one(0) == -1);
    constexpr auto bits = md::linspace<5, 0, bool>(-1., 1.);
    static_assert(bits(1) && !bits(2) && bits(3));
    EXPECT_MD_EQ((md::linspace<0, int>(5, -1., 1.)), x);
    md::tensor<double, md::dims<1>> wide{md::dims<1>{5}};
    static_cast<void>(md::linspace<0, int>(5, -1., 1., true, wide));
    EXPECT_MD_EQ(wide, x);
}

TEST(Linspace, InvalidIntegerSamplesDoNotModifyOutput) {
    using Shape = md::extents<std::size_t, 2, 2>;
    const md::tensor<double, md::extents<std::size_t, 2>> end{{10., 128.}};
    md::tensor<int, Shape> out{{7, 7, 7, 7}};
    EXPECT_THROW(
        static_cast<void>(md::linspace<0, std::int8_t>(2, 0., end, true, out)),
        std::invalid_argument);
    EXPECT_MD_EQ(out, 7);
    const auto open = md::linspace<2, 0, std::int8_t>(0., 128., false);
    EXPECT_EQ(open(1), 64);
    EXPECT_THROW(static_cast<void>(md::linspace<1, 0, std::int8_t>(-128.5, 0.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::linspace<1, 0, int>(
                     std::numeric_limits<double>::infinity(), 0.)),
                 std::invalid_argument);
}

TEST(Linspace, RoundsProductBeforeIntegralFloor) {
    // NumPy 2.3.5, np.linspace(-1, 1, 7, dtype=np.int32).
    constexpr md::tensor<int, md::extents<std::size_t, 7>> expected{
        {-1, -1, -1, 0, 0, 0, 1}};
    constexpr auto fixed = md::linspace<7, 0, int>(-1, 1);
    STATIC_ASSERT_MD_EQ(fixed, expected);

    // Do not let constant propagation hide FMA contraction at runtime.
    const volatile int count = 7, start = -1, stop = 1;
    const auto x = md::linspace<0, int>(int(count), int(start), int(stop));
    EXPECT_MD_EQ(x, expected);
    const auto open =
        md::linspace<0, int>(int(count) - 1, int(start), int(stop), false);
    EXPECT_EQ(open(3), 0);
}

TEST(Linspace, InterpolationPrecisionComesFromEndpoints) {
    // NumPy 2.3.5, float64 endpoints with float32 output. Converting
    // both endpoints to float32 before subtraction would overflow.
    constexpr auto large = md::linspace<3, 0, float>(-2.e38, 2.e38);
    static_assert(large(1) == 0.f);
    const auto x = md::linspace<0, float>(3, -2.e38, 2.e38);
    EXPECT_MD_EQ(x, large);
    constexpr auto rounded = md::linspace<3, 0, float>(16777217, 16777218);
    static_assert(rounded(0) == 16777216.f && rounded(1) == 16777218.f);

    // Integer endpoints always interpolate in double, including int16.
    constexpr auto narrow = md::linspace<4>(std::int16_t{0}, std::int16_t{1});
    static_assert(
        std::is_same_v<typename decltype(narrow)::value_type, double>);
    static_assert(narrow(1) == 1. / 3.);
    constexpr auto wide = md::linspace<4, 0, double>(0.f, 1.f);
    static_assert(wide(1) == static_cast<double>(1.f / 3.f));
}

TEST(Linspace, ZeroStepAffectsAllBroadcastColumns) {
    // NumPy 2.3.5, int32 endpoints and output. A zero step in one
    // column makes the other evaluate (11 / 22) * 30, not 11 * (30 / 22).
    using Pair = md::tensor<int, md::extents<std::size_t, 2>>;
    constexpr Pair start{{0, 0}}, stop{{0, 30}};
    constexpr auto closed = md::linspace<23, 0, int>(start, stop);
    static_assert(closed(11, 0) == 0 && closed(11, 1) == 15);
    const auto open = md::linspace<-1, int>(22, 0, Pair{{30, 0}}, false);
    EXPECT_EQ(open(0, 11), 15);
    EXPECT_EQ(open(1, 11), 0);
    EXPECT_MD_EQ((md::linspace<0, int>(23, start, stop)), closed);

    // A reciprocal approximation of 1/34 shifts the middle sample.
    const volatile int count = 34;
    const auto scaled =
        md::linspace<0, int>(int(count), Pair{{0, -5}}, Pair{{0, 1}}, false);
    EXPECT_EQ(scaled(17, 1), -2);
}

TEST(Linspace, ExplicitWiderDtypeRecoversFiniteInterval) {
    // C++ extension for constexpr evaluation when the float32 difference
    // overflows. Ordinary columns still round their samples in float32.
    constexpr auto fixed = md::linspace<3, 0, double>(-2.e38f, 2.e38f);
    static_assert(fixed(1) == 0.);
    using Pair = md::tensor<float, md::extents<std::size_t, 2>>;
    const auto x =
        md::linspace<0, double>(4, Pair{{2.e38f, 0.f}}, Pair{{-2.e38f, 1.f}});
    EXPECT_NEAR(x(1, 0), static_cast<double>(2.e38f) / 3., 1.e23);
    EXPECT_EQ(x(1, 1), static_cast<double>(1.f / 3.f));
}

TEST(Linspace, WidenOnlyWhenTheRoundedDeltaOverflows) {
    // NumPy 2.3.5, float32 endpoints and dtype=np.float64. The exact
    // difference exceeds FLT_MAX but its float32 rounding is finite.
    constexpr float hi = std::numeric_limits<float>::max();
    constexpr auto line = md::linspace<3, 0, double>(-0x1p102f, hi);
    static_assert(line(1) == 0x1.fffffcp126);

    // At half an ULP the narrow difference overflows. Use the existing
    // C++ extension to interpolate such intervals in the wider dtype.
    constexpr auto wide = md::linspace<3, 0, double>(-0x1p103f, hi);
    static_assert(wide(1) == (double(hi) - 0x1p103) / 2);
    md_test::for_cases(0x11F2u, 64, [](auto &rng) {
        constexpr auto edge = std::bit_cast<std::uint32_t>(0x1p103f);
        const float gap = std::bit_cast<float>(edge + rng.integer(-128, 128));
        const float sign = rng.integer(0, 1) ? 1.f : -1.f;
        const auto x = md::linspace<0, double>(3, -sign * gap, sign * hi);
        const double mid =
            gap < 0x1p103f ? double(hi / 2 - gap) : (double(hi) - gap) / 2;
        EXPECT_EQ(x(1), sign * mid);
    });
}

TEST(Linspace, NonfiniteIntervalsAndSingletons) {
    // NumPy 2.3.5, np.linspace(np.float64(start), np.float64(stop), n).
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr auto fixed = md::linspace<3>(0., inf);
    static_assert(fixed(0) != fixed(0) && fixed(1) == inf && fixed(2) == inf);
    constexpr auto huge = md::linspace<1>(-2.e38f, 2.e38f);
    static_assert(huge(0) != huge(0));
    constexpr auto repeated = md::linspace<2>(inf, inf);
    static_assert(repeated(0) != repeated(0) && repeated(1) == inf);
    for (const bool endpoint : {false, true}) {
        EXPECT_EQ(md::linspace(0, inf, inf, endpoint).size(), 0u);
        EXPECT_TRUE(std::isnan(md::linspace(1, 0., inf, endpoint)(0)));
        const auto x = md::linspace(3, 1., nan, endpoint);
        EXPECT_TRUE(std::isnan(x(0)) && std::isnan(x(1)) && std::isnan(x(2)));
        const auto y = md::linspace(3, inf, 1., endpoint);
        EXPECT_TRUE(std::isnan(y(0)) && std::isnan(y(1)));
        EXPECT_TRUE(endpoint ? y(2) == 1. : std::isnan(y(2)));
    }
    md::tensor<int, md::extents<std::size_t, 1>> out{{42}};
    EXPECT_THROW(static_cast<void>(md::linspace<1, 0, int>(0., inf, true, out)),
                 std::invalid_argument);
    EXPECT_EQ(out(0), 42);
}

TEST(Linspace, FirstZeroFollowsTheStepSign) {
    // NumPy 2.3.5. Check signs in constant evaluation because fast-math
    // permits the runtime optimizer to ignore the sign of zero.
    constexpr auto negative = [](double x) {
        return std::bit_cast<std::uint64_t>(x) ==
               std::bit_cast<std::uint64_t>(-0.);
    };
    static_assert(!negative(md::linspace<3>(-0., 1.)(0)));
    static_assert(negative(md::linspace<3>(-0., -1.)(0)));
    static_assert(!negative(md::linspace<1>(-0., 1.)(0)));
    static_assert(negative(md::linspace<1>(-0., -1.)(0)));
    static_assert(negative(md::linspace<3>(0., -0.)(2)));
}

TEST(Linspace, FloatingOffsetRoundsBeforeAddingTheStart) {
    // NumPy 2.3.5, float32 and float64 endpoints, seven samples. A fused
    // multiply-add leaves a residual of 2^75 or -2^46 at the midpoint.
    const auto check = []<typename T>() {
        constexpr T value = 0x1p100;
        constexpr auto expected = md::linspace<7>(-value, value);
        static_assert(expected(3) == T{0});
        const volatile T lo = -value, hi = value;
        const auto actual = md::linspace(7, T(lo), T(hi));
        for (std::size_t i = 0; i < 7; ++i) {
            EXPECT_EQ(actual(i), expected(i));
        }

        md_test::for_cases(0x11A5u, 64, [](auto &rng) {
            const T magnitude = std::ldexp(T{1}, rng.integer(-100, 100));
            const T last = rng.integer(0, 1) ? magnitude : -magnitude;
            const auto line = md::linspace(7, -last, last);
            EXPECT_EQ(line(0), -last);
            EXPECT_EQ(line(3), T{0});
            EXPECT_EQ(line(6), last);
        });
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(Linspace, RoundsTheStepBeforeIntegralInterpolation) {
    // NumPy 2.3.5, dtype=int32. With float64, 3 * (56 / 6) rounds to
    // 28. With float32, 7 * (62 / 14) rounds just below 31.
    static_assert(md::linspace<7, 0, int>(-50., 6.)(3) == -22);
    static_assert(md::linspace<15, 0, int>(-50.f, 12.f)(7) == -20);
    md_test::for_cases(0x11D1u, 64, [](auto &rng) {
        const int first = rng.integer(-50, -1);
        const volatile double lo = first, hi = first + 56;
        const volatile float a = first, b = first + 62;
        const auto wide = md::linspace<0, int>(7, double(lo), double(hi));
        const auto single = md::linspace<0, int>(15, float(a), float(b));
        EXPECT_EQ(wide(3), first + 28);
        EXPECT_EQ(single(7), first + 30);
    });
}

TEST(Linspace, RoundsTheFloatingStepBeforeInterpolation) {
    // NumPy 2.3.5 with float64 and float32 endpoints. Rounding a
    // reciprocal instead of the quotient changes both midpoints.
    constexpr auto wide = md::linspace<7>(-28., 28.);
    constexpr auto single = md::linspace<15>(-31.f, 31.f);
    static_assert(wide(3) == 0. && single(7) == -0x1p-19f);
    md_test::for_cases(0x11F1u, 64, [](auto &rng) {
        const int exponent = rng.integer(-90, 100);
        const auto sign = rng.integer(0, 1) ? 1 : -1;
        const volatile double d = std::ldexp(28. * sign, exponent);
        const volatile float f = std::ldexp(31.f * sign, exponent);
        const auto x = md::linspace(7, -d, double(d));
        const auto y = md::linspace(15, -f, float(f));
        EXPECT_EQ(x(3), 0.);
        EXPECT_EQ(y(7), std::ldexp(-0x1p-19f * sign, exponent));
    });
}

TEST(Linspace, PreserveTinySteps) {
    // NumPy 2.3.5. A subnormal step between two normals is significant.
    const auto check = []<class T>() {
        using U =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr T t = std::numeric_limits<T>::min();
        const volatile T a = t;
        const auto closed = md::linspace(5, T(a), 2 * a);
        for (int i = 0; i < 5; ++i)
            EXPECT_EQ(closed(i) / t, T{1} + T{0.25} * i);
        const auto around = md::linspace(5, -a, T(a));
        EXPECT_EQ(std::bit_cast<U>(around(1)), std::bit_cast<U>(-t / 2));
        EXPECT_EQ(std::bit_cast<U>(around(3)), std::bit_cast<U>(t / 2));
        const auto ints = md::linspace<0, int>(5, -a, T(a));
        EXPECT_EQ(ints(1), -1);
        EXPECT_EQ(ints(2), 0);
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

namespace {
struct EndpointReader {
    using element_type = const float;
    using data_handle_type = const float *;
    using reference = double;
    using offset_policy = EndpointReader;
    data_handle_type base;
    int *reads;
    double access(data_handle_type p, std::size_t i) const {
        if (++reads[p + i - base] != 1)
            throw std::runtime_error("Repeated endpoint read");
        return double(p[i]) - 0x1p-24;
    }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(Linspace, ValidateDeclaredEndpointsOnceBeforeWriting) {
    using E = md::extents<std::size_t, 2>;
    using L = md::core::stdex::layout_right;
    using V = md::mdspan<const float, E, L, EndpointReader>;
    using I = std::int8_t;
    int reads[2]{};
    float x[]{1, 128};
    const V hi(x, L::mapping<E>{}, EndpointReader{x, reads});
    md::tensor<I, md::extents<std::size_t, 3, 2>> out{{9, 9, 9, 9, 9, 9}};
    // The unrounded endpoint would fit after flooring, but its float
    // representation is 128. Catch this before entering a worker team.
#ifdef MDTENSOR_USE_OPENMP
    constexpr auto backend = md::Backend::OPENMP;
#else
    constexpr auto backend = md::Backend::NATIVE;
#endif
    EXPECT_THROW(
        static_cast<void>(md::linspace<0, I, backend>(3, 0., hi, true, out)),
        std::invalid_argument);
    EXPECT_MD_EQ(out, 9);
    reads[0] = reads[1] = 0;
    x[1] = 127;
    static_cast<void>(md::linspace<0, I>(3, 0., hi, true, md::noalias(out)));
    EXPECT_EQ(reads[0], 1);
    EXPECT_EQ(reads[1], 1);
    EXPECT_EQ(out(2, 1), 127);
}

TEST(Linspace, ContiguousAndStridedSamplesMatchConstantEvaluation) {
    const auto check = []<class T, bool endpoint>() {
        constexpr unsigned n = 127;
        constexpr auto expected = md::linspace<n>(T{-1}, T{1}, endpoint);
        md::tensor<T, md::extents<unsigned, n, 2>> storage{};
        auto column = md::submdspan(storage, md::full_extent, 0);
        const volatile T lo = -1, hi = 1;
        const auto line = md::linspace(n, T(lo), T(hi), endpoint);
        (void)md::linspace<n>(T(lo), T(hi), endpoint, column);
        for (unsigned i = 0; i < n; ++i) {
            EXPECT_EQ(line(i), expected(i));
            EXPECT_EQ(column(i), expected(i));
            EXPECT_EQ(storage(i, 1), T{});
        }
    };
    check.template operator()<float, true>();
    check.template operator()<float, false>();
    check.template operator()<double, true>();
    check.template operator()<double, false>();
}
