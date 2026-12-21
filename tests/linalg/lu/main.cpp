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
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/lu.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/random/generator/splitmix64.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/random/uniform.hpp"
#endif

namespace md = mdtensor;

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 4, 4>>{
        {2, 5, 8, 7, 5, 2, 2, 8, 7, 5, 6, 6, 5, 4, 4, 8}};

    constexpr auto out1 = md::linalg::lu(a);
    constexpr auto p1 = std::get<0>(out1);
    constexpr auto l1 = std::get<1>(out1);
    constexpr auto u1 = std::get<2>(out1);

    constexpr md::tensor<index_t, md::extents<index_t, 4, 4>> expected1{
        {0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0}};
    STATIC_ASSERT_MD_EQ(p1, expected1);

    constexpr auto out2 = md::linalg::lu<false, true>(a);
    constexpr auto p2 = std::get<0>(out2);

    constexpr md::tensor<index_t, md::extents<index_t, 4>> expected2{
        {1, 3, 0, 2}};
    STATIC_ASSERT_MD_EQ(p2, expected2);

    constexpr auto pl = [&] {
        auto pl = md::tensor<value_t, md::extents<index_t, 4, 4>>{};
        for (index_t i = 0; i < pl.extent(0); i++) {
            for (index_t j = 0; j < pl.extent(1); j++) {
                pl(i, j) = l1(p2(i), j);
            }
        }
        return pl;
    }();

    STATIC_ASSERT_MD_ALLCLOSE(a, md::linalg::matmul(pl, u1));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::random::uniform<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 3, 2, 4, 8>{}, -4, 4, std::nullopt,
            md::random::seed_t{0});

    constexpr auto out1 = md::linalg::lu(a);
    constexpr auto p1 = std::get<0>(out1);
    constexpr auto l1 = std::get<1>(out1);
    constexpr auto u1 = std::get<2>(out1);

    static_assert(
        md::is_same_extents(p1.extents(), md::extents<index_t, 3, 2, 4, 4>{}));
    static_assert(
        md::is_same_extents(l1.extents(), md::extents<index_t, 3, 2, 4, 4>{}));
    static_assert(
        md::is_same_extents(u1.extents(), md::extents<index_t, 3, 2, 4, 8>{}));

    STATIC_ASSERT_MD_NEAR(a, md::linalg::matmul(p1, md::linalg::matmul(l1, u1)),
                          1e-5);

    constexpr auto out2 = md::linalg::lu<true>(a);
    constexpr auto pl2 = std::get<0>(out2);
    constexpr auto u2 = std::get<1>(out2);

    STATIC_ASSERT_MD_NEAR(a, md::linalg::matmul(pl2, u2), 1e-5);
}

TEST(LU, TinyUpdatesPreserveNormalPivots) {
    // The second pivot of t * [[2,1],[1,2]] is exactly 1.5t. Flushing
    // the intermediate product 0.5t gives a 25% reconstruction error.
    const auto check = []<class T>(T t) {
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        const M a{{2 * t, t, t, 2 * t}};
        const auto [p, l, u] = md::linalg::lu(a);
        const auto [pl, up] = md::linalg::lu<true>(a);
        const auto [indices, li, ui] = md::linalg::lu<false, true>(a);
        const auto pivot = T{1.5} * t;
        return p(0, 0) == 1 && indices(0) == 0 && l(1, 0) == T{0.5} &&
               li(1, 0) == T{0.5} && u(1, 1) == pivot && up(1, 1) == pivot &&
               ui(1, 1) == pivot && md::linalg::matmul(pl, up)(1, 1) == 2 * t;
    };
    static_assert(check(0x1p-126f) && check(0x1p-1022));
    md_test::for_each_denormal_mode([&] {
        volatile float x = 0x1p-126f;
        volatile double y = 0x1p-1022;
        EXPECT_TRUE(check(x));
        EXPECT_TRUE(check(y));
    });
}

TEST(LU, TinyPivotCanBecomeAnOrdinaryMultiplier) {
    // Elimination produces a half-minimum pivot followed by a quarter-
    // minimum entry. Both must survive to form L(2,1) = 0.5. A separate
    // very large column prevents scaling the entire workspace together.
    md_test::for_each_denormal_mode([] {
        const auto check = []<class T>(T t) {
            using M = md::tensor<T, md::extents<std::size_t, 3, 3>>;
            const T big = T{1} / t;
            const M a{{2 * t, t, 0, t, t, 0, T{1.5} * t, t, big}};
            const auto [p, l, u] = md::linalg::lu(a);
            EXPECT_EQ(p(1, 1), 1);
            EXPECT_EQ(l(2, 1), T{0.5});
            EXPECT_EQ(u(2, 2), big);
            using B = std::conditional_t<sizeof(T) == 4, std::uint32_t,
                                         std::uint64_t>;
            EXPECT_EQ(std::bit_cast<B>(u(1, 1)), std::bit_cast<B>(t) / 2);

            // The last column mixes both extremes and cannot be scaled.
            // Its first update must still avoid flushing 0.5t.
            const M mixed{{2, 0, t, 1, 1, 2 * t, 0, 0, big}};
            const auto result = md::linalg::lu<true>(mixed);
            EXPECT_EQ(std::get<1>(result)(1, 2), T{1.5} * t);

            // A normal product can depend on a subnormal multiplier.
            const M narrow{{2, 4, 0, t, 4 * t, 0, 0, 0, big}};
            const auto [pl, upper] = md::linalg::lu<true>(narrow);
            EXPECT_EQ(std::bit_cast<B>(pl(1, 0)), std::bit_cast<B>(t) / 2);
            EXPECT_EQ(upper(1, 1), 2 * t);

            // A very large pivot alone can force the same multiplier.
            const T high = 2 * big;
            const M wide{{high, high, 0, 1, 2, 0, 0, 0, 1}};
            const auto [pl2, u2] = md::linalg::lu<true>(wide);
            EXPECT_EQ(std::bit_cast<B>(pl2(1, 0)), std::bit_cast<B>(t) / 2);
            EXPECT_EQ(u2(1, 1), 1);
        };
        volatile float x = 0x1p-126f;
        volatile double y = 0x1p-1022;
        check(x);
        check(y);
    });
}

TEST(LU, SubnormalMultiplierRoundsOnlyOnce) {
    // The exact quotient is slightly above a subnormal midpoint. Rounding
    // a scaled quotient first erases the guard bits and makes U11 zero.
    constexpr auto check = [](float a, float c) {
        using M = md::tensor<float, md::extents<std::size_t, 2, 2>>;
        const M matrix{{a, 0x1p126f, c, 0x1.56e18p-2f}};
        const auto [pl, u] = md::linalg::lu<true>(matrix);
        return std::bit_cast<std::uint32_t>(pl(1, 0)) ==
                   std::bit_cast<std::uint32_t>(0x1.56e188p-128f) &&
               u(1, 1) == -0x1p-23f;
    };
    static_assert(check(0x1.d280c8p+1f, 0x1.38698p-126f));
    md_test::for_each_denormal_mode([&] {
        volatile float a = 0x1.d280c8p+1f, c = 0x1.38698p-126f;
        EXPECT_TRUE(check(a, c));
    });
}

TEST(LU, DetectTinyMultipliersAfterElimination) {
    // All nonzero inputs are normal. The first update creates a new
    // scale, and the next two multipliers have a 2:1 ratio. Their
    // products with h are normal, so the last pivot must be 1/2.
    constexpr auto check = []<class T>(T h, T t, T d) {
        using M = md::tensor<T, md::extents<std::size_t, 4, 4>>;
        const M a{{h, t, 0, 0, 0, d, h, 0, t, 0, 0, 1, t / 2, 0, 0, 1}};
        const auto [pl, u] = md::linalg::lu<true>(a);
        return u(2, 2) == t * t / d && pl(3, 2) == T{0.5} && u(3, 3) == T{0.5};
    };
    static_assert(check(0x1p40f, 0x1p-40f, 0x1p10f));
    static_assert(check(0x1p330, 0x1p-330, 0x1p48));
    md_test::for_each_denormal_mode([&] {
        volatile float x = 0x1p-40f;
        volatile double y = 0x1p-330;
        EXPECT_TRUE(check(0x1p40f, x, 0x1p10f));
        EXPECT_TRUE(check(0x1p330, y, 0x1p48));
    });
}

TEST(LU, FusedResidualSurvivesFlushToZero) {
    // (1+eps)(1-eps)*c = c - eps^2*c. With contraction the residual
    // is exactly representable and subnormal. Separate rounding gives
    // zero. Preserve the result of the same build with DAZ/FTZ disabled.
    const auto check = []<class T>(T a, T b, T c, T residual) {
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        using U =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        U expected{};
        bool first = true;
        md_test::for_each_denormal_mode([&] {
            volatile T x = a, y = b, z = c;
            const M matrix{{1, y, x, z}};
            const auto [pl, u] = md::linalg::lu<true>(matrix);
            const U bits = std::bit_cast<U>(u(1, 1));
            if (first) {
                EXPECT_TRUE(bits == 0 || bits == std::bit_cast<U>(residual));
                expected = bits;
                first = false;
            }
            EXPECT_EQ(bits, expected);
        });
    };
    // Vary the exponent independently of contraction. The residuals
    // range from the minimum subnormal to half the smallest normal.
    check(0x1.000002p-1f, 0x1.fffffcp-103f, 0x1p-103f, 0x1p-149f);
    check(0x1.000002p-1f, 0x1.fffffcp-92f, 0x1p-92f, 0x1p-138f);
    check(0x1.000002p-1f, 0x1.fffffcp-81f, 0x1p-81f, 0x1p-127f);
    check(0x1.0000000000001p-1, 0x1.ffffffffffffep-970, 0x1p-970, 0x1p-1074);
    check(0x1.0000000000001p-1, 0x1.ffffffffffffep-940, 0x1p-940, 0x1p-1044);
    check(0x1.0000000000001p-1, 0x1.ffffffffffffep-919, 0x1p-919, 0x1p-1023);
}

TEST(LU, ProtectedMatrixPreservesOrdinaryContraction) {
    // The first update is 1 - (1-eps)*(1+eps). A large pivot or a
    // subnormal multiplier selects protection even though the product
    // and the fused residual are both normal. Compare within this build
    // because separate rounding correctly gives zero.
    const auto check = []<class T>(T pivot, T entry, T row) {
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        constexpr T e = std::numeric_limits<T>::epsilon();
        T expected{};
        bool first = true;
        md_test::for_each_denormal_mode([&] {
            volatile T a = pivot, b = row, c = entry;
            const M matrix{{a, b, c, 1}};
            const auto [p, l, u] = md::linalg::lu(matrix);
            if (first) {
                expected = u(1, 1);
                EXPECT_TRUE(expected == 0 || expected == e * e);
                first = false;
            }
            EXPECT_EQ(u(1, 1), expected);
        });
    };
    const auto run = [&]<class T>() {
        constexpr T e = std::numeric_limits<T>::epsilon();
        constexpr T t = std::numeric_limits<T>::min();
        constexpr T h = T{1} / t;
        check(h, h * (1 - e), 1 + e);
        constexpr T tiny = t * (1 - e);
        check(T{1}, tiny, h * (1 + e));
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

TEST(LU, PreserveSubnormalAddendAtProductMidpoint) {
    // 0.75 * (1 + eps) is exactly halfway between adjacent values.
    // In a fused update even the smallest positive addend breaks the
    // tie. A separately rounded product correctly picks the even value.
    const auto check = []<class T>(T entry, T row) {
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        using limits = std::numeric_limits<T>;
        constexpr T tiny = limits::denorm_min();
        for (T sign : {T{1}, T{-1}}) {
            T expected{};
            md_test::for_each_denormal_mode([&] {
                volatile T b = sign * row, c = entry;
                volatile T d = sign > 0 ? tiny : -tiny;
                const M matrix{{1, b, c, d}};
                const auto [p, l, u] = md::linalg::lu(matrix);
                if (expected == 0) {
                    expected = u(1, 1);
                    constexpr T e = limits::epsilon();
                    EXPECT_TRUE(expected == -sign * (T{0.75} + e / 2) ||
                                expected == -sign * (T{0.75} + e));
                }
                EXPECT_EQ(u(1, 1), expected);
            });
        }
    };
    const auto run = [&]<class T>() {
        constexpr T row = T{1} + std::numeric_limits<T>::epsilon();
        constexpr T t = std::numeric_limits<T>::min();
        constexpr T small = T{0.75} * t;
        check(T{0.75}, row);
        check(small, row / t);
    };
    run.template operator()<float>();
    run.template operator()<double>();
}

TEST(LU, PreserveContractionAtScalingBoundary) {
    // When the addend alone reaches the scaling threshold, inspecting
    // a rounded product and then reusing it can change the last bit.
    const auto check = []<class T>() {
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        constexpr T e = std::numeric_limits<T>::epsilon();
        constexpr T t = std::numeric_limits<T>::min();
        constexpr T high = 8 * t / (e * e);
        constexpr T row = (1 + e) * high / 2;
        constexpr T q = T{0.625};
        for (bool small : {false, true}) {
            T expected{};
            md_test::for_each_denormal_mode([&] {
                volatile T b = small ? row / t : row;
                volatile T c = small ? q * t : q;
                const M matrix{{1, b, c, high}};
                const auto [p, l, u] = md::linalg::lu(matrix);
                if (expected == 0) {
                    expected = u(1, 1);
                    constexpr T center = T{0.6875} * high;
                    EXPECT_TRUE(expected == center ||
                                expected == center - high * (e / 2));
                }
                EXPECT_EQ(u(1, 1), expected);
            });
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
