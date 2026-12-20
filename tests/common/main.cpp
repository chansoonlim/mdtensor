/**
 * @file
 * @brief Regression tests for tensor assertions and failure diagnostics.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/property.hpp"

#include <gtest/gtest-spi.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/less.hpp"
#endif

namespace {
namespace md = mdtensor;
using Shape = md::extents<std::size_t, 3>;
using Vector = md::tensor<int, Shape>;
constexpr Vector a{{1, 2, 3}}, b{{1, 4, 3}};

TEST(PropertyCases, IndependentStreamsAndReplay) {
    constexpr std::array expected{-5, 4, 0, 1, 2, 0};
    std::size_t index = 0;
    md_test::for_cases(0x1234u, expected.size(), [&](auto &rng) {
        md_test::case_rng replay(0x1234u, index);
        ASSERT_EQ(rng.integer(-5, 5), expected[index]);
        ASSERT_EQ(replay.integer(-5, 5), expected[index]);
        // A variable number of draws must not affect the next case.
        for (std::size_t j = 0; j < index; ++j) {
            EXPECT_EQ(rng.integer(-7, 7), replay.integer(-7, 7));
        }
        ++index;
    });
    EXPECT_EQ(index, expected.size());
    md_test::for_cases(0u, 0, [](auto &) { FAIL(); });
}

TEST(PropertyCases, InclusiveBoundsAndInvalidInterval) {
    using limits = std::numeric_limits<int>;
    md_test::case_rng rng(0u, 0);
    EXPECT_EQ(rng.integer(limits::min(), limits::min()), limits::min());
    EXPECT_EQ(rng.integer(limits::max(), limits::max()), limits::max());
    EXPECT_THROW(static_cast<void>(rng.integer(1, -1)), std::invalid_argument);
}

TEST(PropertyCases, TensorFailuresIncludeReplayInformation) {
    EXPECT_NONFATAL_FAILURE(
        md_test::for_cases(17u, 1, [](auto &) { EXPECT_MD_EQ(a, b); }),
        "seed=17 case=0");
    EXPECT_FATAL_FAILURE(
        md_test::for_cases(42u, 1, [](auto &) { ASSERT_MD_EQ(a, b); }),
        "seed=42 case=0");
    EXPECT_FATAL_FAILURE(
        md_test::for_cases(
            23u, 1, [](auto &) { throw std::runtime_error("unexpected"); }),
        "seed=23 case=0");
}

TEST(TensorAssertions, ElementwiseOrderingAndWholeInequality) {
    STATIC_ASSERT_MD_NE(a, b);
    STATIC_ASSERT_MD_LE(a, b);
    STATIC_ASSERT_MD_GE(b, a);
    STATIC_ASSERT_MD_GT(a, 0u);
    STATIC_ASSERT_MD_LT(-1, a);
    EXPECT_MD_NE(a, b);
    EXPECT_MD_GE(b, a);
    EXPECT_MD_GT(a, 0);
    ASSERT_MD_LE(a, b);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NE(a, a), "");
    EXPECT_FATAL_FAILURE(ASSERT_MD_LT(a, b), "index=(0,)");

    // The first element passes, but the remaining two fail.
    constexpr Vector crossing{{2, 1, 0}};
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_LT(a, crossing), "index=(1,)");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_LT(a, crossing), "a < crossing");
}

TEST(TensorAssertions, StrictShapeAndScalarExpansion) {
    constexpr md::tensor<int, md::extents<std::size_t, 1, 3>> row{{1, 2, 3}};
    STATIC_ASSERT_MD_NE(a, row);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_EQ(a, row), "shape");
    const md::tensor<int, md::dims<1>> x{{1, 2, 3}, 3}, limit{{4}, 1};
    EXPECT_MD_LT(x, 4);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_LT(x, limit), "shape");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(x, limit, 10.0), "shape");
}

TEST(TensorAssertions, LogicalIndicesAndSingleEvaluation) {
    using Layout = md::core::stdex::layout_stride;
    const int data[]{1, -1, 2, -1, 3};
    const md::mdspan<const int, Shape, Layout> view{
        data, Layout::mapping{Shape{}, std::array<std::size_t, 1>{2}}};
    ASSERT_MD_EQ(view, a);
    int calls = 0;
    const auto expected = [&] {
        ++calls;
        return b;
    };
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_EQ(view, expected()), "index=(1,)");
    EXPECT_EQ(calls, 1);
    int tolerance = 0;
    EXPECT_MD_NEAR(view, a, ++tolerance);
    EXPECT_EQ(tolerance, 1);
}

TEST(TensorAssertions, ComparisonExpressionsRemainMasks) {
    using namespace md::operators;
    constexpr Vector limit{{2, 1, 3}};
    static_assert(md::md_c<decltype(a < limit)>);
    STATIC_ASSERT_MD_ANY(a < limit);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NONE(a < limit), "index=(0,)");

    using Matrix = md::tensor<int, md::extents<std::size_t, 2, 2>>;
    constexpr Matrix m{{1, 2, 3, 4}};
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_LT(m, 3), "index=(1, 0)");
}

TEST(TensorAssertions, SignedAndUnsignedBounds) {
    constexpr auto n = std::int64_t{1} << 53;
    constexpr md::tensor<std::int64_t, Shape> x{{-1, n, n + 1}};
    constexpr md::tensor<std::uint64_t, Shape> y{{0, n + 1, n + 2}};
    STATIC_ASSERT_MD_LT(x, y);
    EXPECT_MD_LT(x, y);
    EXPECT_MD_GT(y, x);
}

TEST(TensorAssertions, LargeIntegerDistances) {
    using namespace md_test;
    constexpr auto n = std::uint64_t{1} << 53;
    constexpr auto min = std::numeric_limits<std::int64_t>::min();
    static_assert(!compare<op::near_abs>(n, n + 1, {0., 0.}).passed());
    static_assert(!compare<op::close>(min, min + 1, {0., 0.}).passed());
    STATIC_ASSERT_MD_NEAR(min, min + 1, 1.);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(n, n + 1, 0.), "abs_error=1");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALLCLOSE(n, n + 1, 0., 0.),
                            "abs_error=1");

    for_cases(0x53b17u, 96, [](auto &rng) {
        const auto x = std::uint64_t{1} << rng.integer(53, 63);
        const auto step = rng.integer(1, 127);
        const auto y = x + step;
        const tolerance below{0., step - 0.5};
        EXPECT_FALSE(compare<op::near_abs>(x, y, below).passed());
        EXPECT_FALSE(compare<op::close>(y, x, below).passed());
        EXPECT_MD_NEAR(y, x, step);
        EXPECT_MD_ALLCLOSE(x, y, 0., static_cast<double>(step));
        const auto z = std::numeric_limits<std::uint64_t>::max() - step;
        EXPECT_FALSE(compare<op::close>(-1, z, below).passed());
    });
}

TEST(TensorAssertions, OppositeSignsRetainTheCarry) {
    using namespace md_test;
    constexpr auto top = std::numeric_limits<std::uint64_t>::max();
    STATIC_ASSERT_MD_NEAR(top, -1, 0x1p64);
    static_assert(!compare<op::near_abs>(top, -2, {0., 0x1p64}).passed());
    static_assert(!compare<op::close>(-2, top, {1., 1.}).passed());
    static_assert(!compare<op::close>(top - 1, top, {0x1p-65, .5}).passed());
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(top, -2, 0x1p64),
                            "abs_error=18446744073709551617");

    for_cases(0x65C1u, 96, [](auto &rng) {
        const int n = rng.integer(1, 65536);
        const int delta = rng.integer(-1, 1);
        const auto x = std::numeric_limits<std::uint64_t>::max() - (n - 1);
        const int y = -n - delta;
        // x = 2^64 - n, so |x-y| = 2^64 + delta.
        const tolerance absolute{0., 0x1p64};
        const tolerance relative{1., static_cast<double>(n)};
        EXPECT_EQ(compare<op::near_abs>(x, y, absolute).passed(), delta <= 0);
        EXPECT_EQ(compare<op::near_abs>(y, x, absolute).passed(), delta <= 0);
        EXPECT_EQ(compare<op::close>(y, x, relative).passed(), delta <= 0);
    });
}

TEST(TensorAssertions, MixedComparisonsKeepFloatingPromotion) {
    // NumPy 2.3.5, uint64 and float64. For exact integer checks use
    // an integral reference instead of the rounded floating operand.
    constexpr auto n = std::uint64_t{1} << 53;
    STATIC_ASSERT_MD_EQ(n + 1, 0x1p53);
    STATIC_ASSERT_MD_ALLCLOSE(n + 1, 0x1p53, 0., 0.);
    STATIC_ASSERT_MD_NE(n + 1, n);
    EXPECT_MD_EQ(n + 1, 0x1p53);
    EXPECT_MD_NE(n + 1, n);
}

TEST(TensorAssertions, StrictComparisonsPreserveSubnormalBits) {
    const auto check = []<class T>() {
        const volatile T tiny = std::numeric_limits<T>::denorm_min();
        const volatile T zero = T{0};
        EXPECT_MD_GT(tiny, zero);
        EXPECT_MD_EQ(zero, -T{0});
        EXPECT_FALSE(md_test::compare<md_test::op::close>(tiny, zero, {0., 0.})
                         .passed());
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(TensorAssertions, SubnormalTolerancesAndMixedPromotion) {
    using namespace md_test;
    constexpr auto t = std::numeric_limits<double>::denorm_min();
    constexpr auto f = std::numeric_limits<float>::denorm_min();
    STATIC_ASSERT_MD_NEAR(t, 0., t);
    STATIC_ASSERT_MD_NE(0., f);
    static_assert(!compare<op::close>(t, 0., {1.e-5, 0.}).passed());

    const volatile double tiny = t, zero = 0., negative = -t;
    const volatile float small = f;
    EXPECT_MD_NEAR(tiny, zero, tiny);
    EXPECT_MD_GT(small, zero);
    EXPECT_MD_EQ(small, 0x1p-149);
    EXPECT_MD_ANY(tiny);
    EXPECT_FALSE(compare<op::close>(tiny, zero, {1.e-5, 0.}).passed());
    EXPECT_EQ(compare<op::near_abs>(zero, zero, {0., negative}).reason,
              failure::invalid_tolerance);

    // Form each operand from its bits to avoid flushing the test inputs.
    // An integer count of least-significant bits gives an independent oracle.
    for_cases(0xD4A8u, 96, [](auto &rng) {
        const auto n = static_cast<std::uint64_t>(rng.integer(1, 65535));
        const auto m = static_cast<std::uint64_t>(rng.integer(0, 65535));
        const auto x = std::bit_cast<double>(n);
        const auto y = std::bit_cast<double>(m | (1ULL << 63));
        const auto gap = n + m;
        const auto below = std::bit_cast<double>(gap - 1);
        EXPECT_MD_NEAR(x, y, std::bit_cast<double>(gap));
        EXPECT_FALSE(compare<op::near_abs>(x, y, {0., below}).passed());
        EXPECT_EQ(compare<op::close>(x, y, {2., 0.}).passed(), n <= m);
        EXPECT_EQ(compare<op::close>(y, x, {2., 0.}).passed(), m <= n);
        const auto sub = std::bit_cast<float>(static_cast<std::uint32_t>(n));
        EXPECT_MD_EQ(sub, static_cast<double>(n) * 0x1p-149);
    });
}

TEST(TensorAssertions, TinyReferenceWithLargeRelativeTolerance) {
    using namespace md_test;
    constexpr double t = std::numeric_limits<double>::denorm_min();
    constexpr double max = std::numeric_limits<double>::max();
    STATIC_ASSERT_MD_ALLCLOSE(0x1p-800, t, 0x1p275, 0.);
    static_assert(!compare<op::close>(0x1p-798, t, {0x1p275, 0.}).passed());
    static_assert(!compare<op::close>(max, t, {max, 0.}).passed());
    STATIC_ASSERT_MD_ALLCLOSE(0x1p894, t, max, max);

    const volatile double tiny = t;
    EXPECT_MD_ALLCLOSE(0x1p-800, tiny, 0x1p275, 0.);
    // |reference| = 2^(bit-1074). Its product with 2^shift is normal.
    // Construct the expected bound independently, without arithmetic
    // on a subnormal input that fast-math could treat as zero.
    for_cases(0xBA09u, 96, [](auto &rng) {
        const int bit = rng.integer(0, 51);
        const int shift = rng.integer(128, 1023);
        const auto sign = std::uint64_t(rng.integer(0, 1)) << 63;
        const auto ref =
            std::bit_cast<double>(sign | (std::uint64_t{1} << bit));
        const auto pow2 = [](int e) {
            return std::bit_cast<double>(std::uint64_t(e + 1023) << 52);
        };
        const double bound = pow2(bit - 1074 + shift);
        const tolerance tol{pow2(shift), 0.};
        EXPECT_TRUE(compare<op::close>(bound, ref, tol).passed());
        EXPECT_TRUE(compare<op::close>(-bound, ref, tol).passed());
        EXPECT_FALSE(compare<op::close>(2 * bound, ref, tol).passed());
        EXPECT_FALSE(compare<op::close>(-2 * bound, ref, tol).passed());
    });
}

TEST(TensorAssertions, ScaledBoundsAvoidOverflowInConstantEvaluation) {
    using namespace md_test;
    constexpr auto hi = std::numeric_limits<long double>::max();
    constexpr auto max = std::numeric_limits<double>::max();
    STATIC_ASSERT_MD_ALLCLOSE(hi / 6, hi / 7, 7., 0.);
    STATIC_ASSERT_MD_ALLCLOSE(0., max / 3, 3., 0.);
    STATIC_ASSERT_MD_ALLCLOSE(max, -max, 2., 0.);
    static_assert(!compare<op::close>(max, -max, {1.5, 0.}).passed());
    static_assert(!compare<op::close>(max, -max / 2, {2., 0.}).passed());

    for_cases(0xA110u, 48, [](auto &rng) {
        const auto x =
            std::numeric_limits<long double>::max() / rng.integer(2, 32);
        const int k = rng.integer(1, 32);
        EXPECT_EQ(compare<op::close>(x, -x, {k / 8., 0.}).passed(), k >= 16);
        const auto y = std::numeric_limits<double>::max();
        EXPECT_EQ(compare<op::close>(y, -y, {k / 8., 0.}).passed(), k >= 16);
    });
}

TEST(TensorAssertions, LongDoubleDistances) {
    using namespace md_test;
    const volatile auto nan = std::numeric_limits<long double>::quiet_NaN();
    const volatile auto inf = std::numeric_limits<long double>::infinity();
    EXPECT_FALSE(compare<op::close>(nan, 1.L).passed());
    EXPECT_FALSE(compare<op::near_abs>(nan, nan).passed());
    EXPECT_FALSE(compare<op::close>(inf, 1.L).passed());
    EXPECT_FALSE(compare<op::close>(inf, -inf).passed());
    EXPECT_TRUE(compare<op::close>(nan, nan, {0., 0., true}).passed());
    EXPECT_TRUE(compare<op::close>(inf, inf).passed());

    constexpr auto x = std::numeric_limits<long double>::max();
    static_assert(!compare<op::near_abs>(x, x / 2, {0., 0.}).passed());
    static_assert(!compare<op::close>(x, x / 2, {0., 0.}).passed());
    STATIC_ASSERT_MD_ALLCLOSE(x, x / 2, 1., 0.);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(x, x / 2, 0.), "abs_error=");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALLCLOSE(x, x / 2, 0.5, 0.),
                            "abs_error=");
}

TEST(TensorAssertions, PrecisionAndTolerances) {
    constexpr md::tensor<double, Shape> x{{1., 1.000000001, 1.}};
    STATIC_ASSERT_MD_NEAR(x, 1., 1e-8);
    STATIC_ASSERT_MD_ALLCLOSE(x, 1.);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_EQ(x, 1.), "1.000000001");
    EXPECT_MD_ALLCLOSE(x, 1., 1e-8, 0.);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALLCLOSE(x, 1., 0., 0.), "index=(1,)");

    // In float the difference rounds down to 1. GoogleTest uses double.
    constexpr md::tensor<float, Shape> f{{0.f, 1.f, 0.f}};
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(f, -0x1p-25f, 1.), "index=(1,)");
}

TEST(TensorAssertions, NonfiniteValues) {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    constexpr md::tensor<double, Shape> x{{inf, -inf, 0.}}, y{{inf, nan, 0.}};
    STATIC_ASSERT_MD_EQ(x, x);
    EXPECT_MD_NEAR(x, x, 0.);
    EXPECT_MD_NE(y, y);
    STATIC_ASSERT_MD_EQ_NAN(y, y);
    EXPECT_MD_EQ_NAN(y, y);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_EQ_NAN(y, x), "index=(1,)");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_EQ_NAN(x, y), "index=(1,)");
    EXPECT_MD_ALLCLOSE(y, y, 0., 0., true);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_GE(y, x), "index=(1,)");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALLCLOSE(y, y), "index=(1,)");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(x, inf, 0.), "index=(1,)");
}

TEST(TensorAssertions, ExtremeAndInvalidTolerances) {
    constexpr double max = std::numeric_limits<double>::max();
    constexpr double inf = std::numeric_limits<double>::infinity();
    STATIC_ASSERT_MD_NEAR(max, -max, inf);
    static_assert(!md_test::compare<md_test::op::close>(max, -max, {1e-20, max})
                       .passed());
    static_assert(
        !md_test::compare<md_test::op::close>(1., 0., {inf, 0.}).passed());
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NEAR(a, a, -1.), "nonnegative");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALLCLOSE(max, -max, 1e-20, max),
                            "index=()");
}

TEST(TensorAssertions, MaskReductions) {
    constexpr md::tensor<bool, Shape> mask{{true, false, true}};
    constexpr md::tensor<bool, md::extents<std::size_t, 0>> empty{};
    STATIC_ASSERT_MD_ANY(mask);
    STATIC_ASSERT_MD_ALL(empty);
    STATIC_ASSERT_MD_NONE(empty);
    ASSERT_MD_ANY(mask);
    EXPECT_MD_ALL(empty);
    EXPECT_MD_NONE(empty);
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ANY(empty), "no true element");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_ALL(mask), "index=(1,)");
    EXPECT_NONFATAL_FAILURE(EXPECT_MD_NONE(mask), "index=(0,)");
}
} // namespace
