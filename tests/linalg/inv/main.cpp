/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/property.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/eye.hpp"
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    const auto [a_inv, valid] = md::linalg::inv(a);

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {-2, 1, 1.5, -0.5}};
    EXPECT_MD_ALLCLOSE(a_inv, expected);

    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a, a_inv), md::eye<value_t>(2));

    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a_inv, a), md::eye<value_t>(2));
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 2, 2, 2>>{
        {1, 2, 3, 4, 1, 3, 3, 5}};
    const auto [a_inv, valid] = md::linalg::inv(a);

    const md::tensor<value_t, md::extents<index_t, 2, 2, 2>> expected{
        {-2, 1, 1.5, -0.5, -1.25, 0.75, 0.75, -0.25}};
    EXPECT_MD_ALLCLOSE(a_inv, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {2, 4, 6, 2, 0, 2, 6, 8, 14}};
    // Column 3 is exactly the sum of columns 1 and 2.
    EXPECT_FALSE(md::linalg::inv(a).second);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};
    constexpr auto a_inv = std::get<0>(md::linalg::inv(a));

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {-2, 1, 1.5, -0.5}};
    STATIC_ASSERT_MD_ALLCLOSE(a_inv, expected);

    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matmul(a, a_inv),
                              (md::eye<2, value_t>()));

    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matmul(a_inv, a),
                              (md::eye<2, value_t>()));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2, 2>>{
        {1, 2, 3, 4, 1, 3, 3, 5}};
    constexpr auto a_inv = std::get<0>(md::linalg::inv(a));

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2, 2>> expected{
        {-2, 1, 1.5, -0.5, -1.25, 0.75, 0.75, -0.25}};
    STATIC_ASSERT_MD_ALLCLOSE(a_inv, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {2, 4, 6, 2, 0, 2, 6, 8, 14}};
    static_assert(!md::linalg::inv(a).second);
}

TEST(Inverse, SingletonColumnRecoversTheOriginalRowOrder) {
    using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    constexpr M a{{1, 2, 0, 2, 1, 0, 3, 2, 3}};
    constexpr M scaled{{-3, 6, 0, 6, -3, 0, -1, -4, 3}};
    constexpr auto result = md::linalg::inv(a);
    static_assert(result.second && result.first(0, 2) == 0 &&
                  result.first(1, 2) == 0);
    for (int col : {0, 1, 2}) {
        auto m = a;
        auto expected = scaled;
        for (int i = 0; i < 3; ++i) {
            std::swap(m(i, col), m(i, 2));
            std::swap(expected(col, i), expected(2, i));
        }
        const auto [v, valid] = md::linalg::inv(m, m);
        ASSERT_TRUE(valid);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_NEAR(v(i, j), expected(i, j) / 9., 1.e-14);
            }
        }
    }
}

TEST(Inverse, PreserveSmallEquilibratedResiduals) {
    // A block lower triangular inverse also has a zero upper right block.
    // On binary64-only platforms its unscaled residual can underflow.
    using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    M a{{5, -1, 0, 0, -2, 5, 0, 0, -6, -2, 3, 5, -6, 6, 5, -1}};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j)
            a(i, j) *= i < 2 ? 0x1p-400 : 0x1p930;
    }
    const auto [x, valid] = md::linalg::inv(a);
    ASSERT_TRUE(valid);
    for (int i : {0, 1}) {
        for (int j : {2, 3}) {
            EXPECT_LE(std::abs(x(i, j)),
                      std::numeric_limits<double>::denorm_min());
        }
    }
}

TEST(Inverse, SubnormalCoefficientIsNotAZero) {
    md_test::for_each_denormal_mode([] {
        using M = md::tensor<double, md::extents<std::size_t, 2, 2>>;
        const volatile double normal = 0x1p-1022, half = 0x1p-1023;
        const double t = normal, u = half;
        const auto [x, ok] = md::linalg::inv(M{{t, u, 0, t}});
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0, 0), 0x1p1022);
        EXPECT_EQ(x(0, 1), -0x1p1021);
        EXPECT_EQ(x(1, 0), 0);
        EXPECT_EQ(x(1, 1), 0x1p1022);
        // Treating either off-diagonal as zero would incorrectly
        // certify this rank-one matrix as invertible.
        EXPECT_FALSE(md::linalg::inv(M{{t, u, 2 * t, t}}).second);
        const auto [y, valid] = md::linalg::inv(M{{u, 0, 0, t}});
        ASSERT_TRUE(valid);
        EXPECT_EQ(y(0, 0), 0x1p1023);
        EXPECT_EQ(y(1, 1), 0x1p1022);
    });
}

TEST(Inverse, TinyProductContributesToNormalComponent) {
    // A = I + N with N^3 = 0. The top right entry of I - N + N^2
    // includes 3t/4 even though the identity RHS has no tiny entries.
    md_test::for_each_denormal_mode([] {
        volatile double tiny = std::numeric_limits<double>::min();
        const double t = tiny;
        using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
        const M a{{1, 3 * t, 2 * t, 0, 1, .25, 0, 0, 1}};
        const auto [x, ok] = md::linalg::inv(a);
        ASSERT_TRUE(ok);
        EXPECT_MD_EQ(x, (M{{1, -3 * t, -1.25 * t, 0, 1, -.25, 0, 0, 1}}));
    });
}

TEST(Inverse, ExtremeFloatScalesAgreeWithSolvingForIdentity) {
    // NumPy 2.3.5. Both matrices have condition number one. Subnormals
    // require gradual underflow, which some fast-math environments disable.
    using M = md::tensor<float, md::extents<std::size_t, 2, 2>>;
    constexpr auto check = [](float s) {
        const auto [v, ok] = md::linalg::inv(M{{s, s, -s, s}});
        const auto ref = static_cast<float>(0.5 / static_cast<double>(s));
        return ok && v(0, 0) == ref && v(0, 1) == -ref && v(1, 0) == ref &&
               v(1, 1) == ref;
    };
    static_assert(check(2.e-39f) && check(2.e38f));

    const M id{{1.f, 0.f, 0.f, 1.f}};
    const volatile float tiny = 2.e-39f;
    const bool flush = static_cast<double>(tiny) == 0.;
    for (const float scale : {2.e-39f, 2.e38f, 2.e-37f, 2.e37f}) {
        if (flush &&
            (scale < std::numeric_limits<float>::min() || scale > 1.e38f)) {
            continue;
        }
        M a{{scale, scale, -scale, scale}};
        const auto [solution, solved] = md::linalg::solve(a, id);
        const auto [inv, valid] = md::linalg::inv(a, a);
        ASSERT_TRUE(valid && solved);
        EXPECT_MD_EQ(inv, solution);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const double ref = (i == 0 && j == 1 ? -0.5 : 0.5) / scale;
                EXPECT_TRUE(std::isfinite(inv(i, j)));
                EXPECT_NEAR(inv(i, j) / ref, 1., 1.e-5);
            }
        }
    }
}

TEST(Inverse, CyclicTailAboveSubnormalMidpoint) {
    // For A = 64 I - P with P a cyclic shift, the coefficient of P^24
    // in the inverse is 2^-150 / (1 - 2^-198). It rounds up, although
    // rounding through double first would give the exact midpoint.
    constexpr int n = 33;
    float data[n * n]{};
    md::mdspan<float, md::dims<2>> a(data, n, n);
    // Compare bits. With DAZ, the minimum subnormal can compare equal
    // to zero even when their bit patterns differ.
    for (float sign : {1.f, -1.f}) {
        for (int i = 0; i < n; ++i) {
            a(i, i) = sign * 64;
            a(i, (i + 1) % n) = -sign;
        }
        const auto [x, valid] = md::linalg::inv(a);
        ASSERT_TRUE(valid);
        const auto s = sign < 0 ? 0x80000000u : 0u;
        for (int i = 0; i < n; ++i) {
            const auto bits = [&](int k) {
                return std::bit_cast<std::uint32_t>(x(i, (i + k) % n));
            };
            EXPECT_EQ(bits(0), std::bit_cast<std::uint32_t>(sign / 64));
            EXPECT_EQ(bits(24), s | 1u);
            EXPECT_EQ(bits(25), s);
        }
    }
}

TEST(Inverse, NormalTailsInMixedSystems) {
    // A = (1-d) I + d J with J all ones. Computing the inverse must
    // fit the default GCC constant evaluation budget at the cutoff.
    static_assert([] {
        constexpr int n = 24;
        constexpr double d = 0x1p-24;
        constexpr auto tail = -d / ((1 - d) * (1 + (n - 1) * d));
        md::tensor<float, md::extents<std::size_t, n, n>> a{};
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                a(i, j) = i == j ? 1.f : float(d);
        const auto [x, ok] = md::linalg::inv(a);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (x(i, j) != (i == j ? 1.f : float(tail)))
                    return false;
        return bool(ok);
    }());
}

TEST(Inverse, NormalTailsInTridiagonalSystems) {
    // D_k is the determinant of the k-by-k leading principal minor.
    // All integer products in the cofactor formula fit in 53 bits.
    constexpr int n = 24;
    double d[n + 1]{1, 4};
    for (int i = 2; i <= n; ++i)
        d[i] = 4 * d[i - 1] - d[i - 2];
    float matrix[n * n]{};
    md::mdspan<float, md::dims<2>> a(matrix, n, n);
    for (int i = 0; i < n; ++i) {
        a(i, i) = 4;
        if (i)
            a(i - 1, i) = a(i, i - 1) = -1;
    }
    const auto [x, ok] = md::linalg::inv(a);
    ASSERT_TRUE(ok);
    for (int i = 0; i < n; ++i) {
        for (int j = i; j < n; ++j) {
            const auto expected = float(d[i] * d[n - 1 - j] / d[n]);
            EXPECT_EQ(x(i, j), expected);
            EXPECT_EQ(x(j, i), expected);
        }
    }
}

TEST(Inverse, SubnormalTiesRoundToEven) {
    // All inputs are normal or zero. The off-diagonal inverse entry is
    // k * 2^-150. For |k| = 1 it rounds to signed zero. For |k| = 3 or 5
    // it rounds to two units of the least subnormal, with the same sign.
    using M = md::tensor<float, md::extents<std::size_t, 2, 2>>;
    constexpr auto check = [](float k, std::uint32_t expected) {
        const M a{{0x1p127f, -k * 0x1p104f, 0, 0x1p127f}};
        const auto [x, ok] = md::linalg::inv(a);
        return ok && std::bit_cast<std::uint32_t>(x(0, 0)) == 0x00400000u &&
               std::bit_cast<std::uint32_t>(x(0, 1)) == expected;
    };
    static_assert(check(3, 2) && check(-5, 0x80000002u));
    EXPECT_TRUE(check(1, 0));
    EXPECT_TRUE(check(-1, 0x80000000u));
    for (float k : {3.f, 5.f}) {
        EXPECT_TRUE(check(k, 2));
        EXPECT_TRUE(check(-k, 0x80000002u));
    }
}

TEST(Inverse, RejectsSingularNonfiniteAndUnrepresentableResults) {
    using M = md::tensor<float, md::extents<std::size_t, 3, 3>>;
    constexpr M singular{{5, 6, 6, 4, 4, 0, 3, 3, 0}};
    static_assert(!md::linalg::inv(singular).second);

    using limits = std::numeric_limits<float>;
    const md::tensor<float, md::dims<3>> a(
        {limits::denorm_min(), limits::quiet_NaN(), limits::infinity(), 2.f}, 4,
        1, 1);
    auto out = md::empty<double>(a.extents());
    const auto [inv, valid] = md::linalg::inv(a, out);
    EXPECT_FALSE(valid(0) || valid(1) || valid(2));
    ASSERT_TRUE(valid(3));
    EXPECT_EQ(inv(3, 0, 0), 0.5);
}

TEST(Inverse, RejectDependentBlockPerBatch) {
    // NumPy 2.3.5 reports a singular matrix. The smallest scaled pivot
    // need not belong to the dependent rows.
    constexpr double n = 1.e8;
    using Batch = md::tensor<double, md::extents<std::size_t, 2, 4, 4>>;
    Batch a{{1, 1.e9, 0, 0, 0, 1, n, 0, 0, 0, 1, n, 0, 1, n + 1, n,
             2, 0,    0, 0, 0, 4, 0, 0, 0, 0, 8, 0, 0, 0, 0,     16}};
    const auto [x, valid] = md::linalg::inv(a, a);
    EXPECT_FALSE(valid(0));
    ASSERT_TRUE(valid(1));
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_DOUBLE_EQ(x(1, i, j), i == j ? 0.5 / (1 << i) : 0.);
        }
    }
}

TEST(Inverse, LargeFiniteEliminationWithASmallCoefficient) {
    // NumPy 2.3.5. The matrix is well conditioned. Updating the first
    // row without scaling would nevertheless produce -2.075e308.
    using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    using V = md::tensor<double, md::extents<std::size_t, 3>>;
    constexpr M base{
        {1.e308, -1.2e308, 1., 8.e307, 7.e307, 0., 0., 0., 1.e308}};
    constexpr V column{{1.e308, 8.e307, 0.}};
    static_assert(md::linalg::solve(base, column).second);
    static_assert(md::linalg::inv(base).second);
    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    for (double scale : {1., .5, 0x1p-8}) {
        M a = base;
        V b{};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a(i, j) *= scale;
            }
            b(i) = a(i, 0);
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_MD_NEAR(x, (V{{1, 0, 0}}), 1.e-14);
        const auto [inv, valid] = md::linalg::inv(a);
        ASSERT_TRUE(valid);
        if (tiny != 0. || scale < .25) {
            EXPECT_MD_NEAR(md::linalg::matmul(a, inv), (md::eye<3, double>()),
                           1.e-14);
        }
    }
}

TEST(Inverse, TinyLuUpdateContributesToNormalEntries) {
    // A(2,0) * A(0,1) underflows in double before division by A(1,1)
    // restores it to a normal number in the inverse.
    using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    constexpr M a{{1, 0x1p-500, 0, 0, 0x1p-1000, 0, 0x1p-600, 0, 1}};
    constexpr auto result = md::linalg::inv(a);
    static_assert(result.second && result.first(2, 1) == 0x1p-100);
    md_test::for_cases(0x9135u, 32, [](auto &rng) {
        const int k = rng.integer(750, 1022);
        const auto sign = rng.integer(0, 1) ? 1. : -1.;
        M m{{1, 0x1p-500, 0, 0, std::ldexp(sign, -k), 0, 0x1p-600, 0, 1}};
        const auto [v, ok] = md::linalg::inv(m, m);
        ASSERT_TRUE(ok);
        EXPECT_EQ(v(2, 1), std::ldexp(sign, k - 1100));
    });
}

TEST(Inverse, PreserveSignOfSmallOffDiagonal) {
    // Solving for column 1 yields -1 + (1+e)*(1-e) + 2^-55.
    using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    constexpr double e = 0x1p-27;
    constexpr M a{
        {1, 1, -(1 + e), -1, 0, 1, 0, 0, 0, -(1 - e), 1, 0, 0, -0x1p-55, 0, 1}};
    constexpr auto x = md::linalg::inv(a);
    static_assert(x.second && x.first(0, 1) == -0x1p-55);
    for (double s : {1., -1., 0x1p128}) {
        auto matrix = a;
        for (int j = 0; j < 4; ++j)
            matrix(1, j) *= s;
        const auto [v, ok] = md::linalg::inv(matrix, matrix);
        ASSERT_TRUE(ok);
        EXPECT_EQ(v(0, 1), -0x1p-55 / s);
    }
}

TEST(Inverse, ExactDependenceIsIndependentOfPermutationScaleAndRhs) {
    md_test::for_cases(0x4a11u, 96, [](auto &rng) {
        using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
        using V = md::tensor<double, md::extents<std::size_t, 4>>;
        const double t = std::ldexp(1., rng.integer(8, 22));
        const double k = rng.integer(1, 7);
        const M base{
            {4, 4 * t, 0, 0, 0, 4, t, 0, 0, 0, 1, t, k, k * t + 4, t + 1, t}};
        M a{};
        V consistent{}, inconsistent{};
        const int shift = rng.integer(0, 3);
        for (int i = 0; i < 4; ++i) {
            const int r = (i + shift) % 4;
            const int exponent = rng.integer(-900, 900);
            for (int j = 0; j < 4; ++j) {
                a(i, j) = std::ldexp(base(r, j), exponent);
            }
            consistent(i) = a(i, 0);
            inconsistent(i) = r == 3 ? 1 : 0;
        }
        EXPECT_FALSE(md::linalg::inv(a).second);
        EXPECT_FALSE(md::linalg::solve(a, V{}).second);
        EXPECT_FALSE(md::linalg::solve(a, consistent).second);
        EXPECT_FALSE(md::linalg::solve(a, inconsistent).second);
    });
}

TEST(Inverse, CommonBinaryScaleInvertsWithTheMatrix) {
    md_test::for_cases(0x5ca1u, 32, [](auto &rng) {
        using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
        M a{}, scaled{};
        const auto scale = std::ldexp(1., rng.integer(-980, 980));
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a(i, j) = i == j ? 16 : rng.integer(-5, 5);
                scaled(i, j) = scale * a(i, j);
            }
        }
        const auto [ref, ok] = md::linalg::inv(a);
        const auto [v, valid] = md::linalg::inv(scaled);
        ASSERT_TRUE(ok && valid);
        EXPECT_MD_NEAR(md::linalg::matmul(scaled, v), (md::eye<3, double>()),
                       1.e-13);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_NEAR(v(i, j) * scale, ref(i, j), 1.e-14);
            }
        }
    });
}

TEST(Inverse, LargeGrowthReconstructsIdentityAfterColumnPivoting) {
    // NumPy 2.3.5. Validate using the original matrix, independently of
    // solve() and matmul(). Normalize out the exact binary row scales.
    const auto check = [](int n, double c, auto scale) {
        md::tensor<double, md::dims<2>> a(n, n);
        for (int i = 0; i < n; ++i) {
            const auto factor = scale(i);
            for (int j = 0; j < n; ++j) {
                const double v = i == j || j == n - 1 ? 1. : i > j ? -c : 0.;
                a(i, j) = factor * v;
            }
        }
        const auto [v, ok] = md::linalg::inv(a);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                long double r = -(i == j);
                for (int k = 0; k < n; ++k) {
                    r += static_cast<long double>(a(i, k)) * v(k, j);
                }
                ASSERT_LT(std::abs(r * a(j, j) / a(i, i)), 1.e-11L);
            }
        }
    };
    check(64, 15. / 16, [](int i) { return i ? 2. : 1.; });
    check(23, 61. / 64, [](int i) { return i ? 2. : 1.; });
    // Exercise both sides of the growth threshold, including cases
    // where the old inverse-norm probe alone did not request a retry.
    md_test::for_cases(0x6123u, 48, [&](auto &rng) {
        const int n = rng.integer(16, 32);
        const double c = rng.integer(64, 127) / 128.;
        check(n, c, [&](int) { return std::ldexp(1., rng.integer(-20, 20)); });
    });
    md_test::for_cases(0x5712u, 24, [&](auto &rng) {
        constexpr int sizes[]{32, 48, 56, 64, 80};
        const int n = sizes[rng.integer(0, 4)];
        const double c = 1. - std::ldexp(1., -rng.integer(3, 5));
        check(n, c, [&](int) { return std::ldexp(1., rng.integer(-24, 24)); });
    });
}

TEST(Inverse, DependentColumnsSurviveEliminationGrowth) {
    // NumPy 2.3.5 rejects the 14x14 example. Column n is exactly column k
    // plus half column n-1, independently of row scaling and RHS choice.
    const auto check = []<class T>(int n, int k, int exponent, bool swap) {
        md::tensor<T, md::dims<2>> a(n + 1, n + 1);
        md::tensor<T, md::dims<1>> b(n + 1);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(i, j) = i == j || j == n - 1 ? 1 : i > j ? -15. / 16 : 0.;
            }
            a(i, n) = a(i, k) + T{0.5};
        }
        a(n, k) = a(n, n) = std::ldexp(T{1}, exponent);
        if (swap) {
            for (int i = 0; i <= n; ++i) {
                std::swap(a(i, 0), a(i, n));
            }
        }
        EXPECT_FALSE(md::linalg::inv(a).second);
        EXPECT_FALSE(md::linalg::solve(a, b).second);
        for (int i = 0; i <= n; ++i) {
            b(i) = a(i, 0);
        }
        EXPECT_FALSE(md::linalg::solve(a, b).second);
        b(n) += 1;
        EXPECT_FALSE(md::linalg::solve(a, b).second);
    };
    check.template operator()<float>(13, 10, 1, false);
    check.template operator()<double>(13, 10, 1, false);
    md_test::for_cases(0xd3e1u, 64, [&](auto &rng) {
        const int n = rng.integer(9, 28);
        const int k = rng.integer(0, n - 2);
        const int power = rng.integer(-10, 10);
        const bool swap = rng.integer(0, 1) != 0;
        check.template operator()<float>(n, k, power, swap);
        check.template operator()<double>(n, k, power, swap);
    });
}

TEST(Inverse, RefinementRechecksAllRowsOfAnIndependentBlock) {
    // NumPy 2.3.5. The last block has determinant 2364. Reconstruct
    // the identity with an independent loop after solving in place.
    const auto check = [](int n, double scale) {
        const int m = n + 5;
        md::tensor<double, md::dims<2>> a(m, m);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(i, j) = i == j || j == n - 1 ? 1 : i > j ? -1 : 0;
            }
        }
        constexpr int block[]{0,  -5, 0, 0,  -1, 4,  -2, 0, -2, 5, 2, -4, 0,
                              -5, 3,  5, -3, -3, -2, 3,  4, 0,  0, 0, -5};
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j) {
                a(n + i, n + j) = scale * block[5 * i + j];
            }
        }
        auto out = a;
        const auto [v, ok] = md::linalg::inv(out, out);
        ASSERT_TRUE(ok);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j) {
                long double r = -(i == j);
                for (int k = 0; k < m; ++k) {
                    r += static_cast<long double>(a(i, k)) * v(k, j);
                }
                ASSERT_LT(std::abs(r), 1.e-12L);
            }
        }
    };
    check(16, 1.);
    md_test::for_cases(0xc083u, 24, [&](auto &rng) {
        const int n = rng.integer(16, 28);
        check(n, std::ldexp(1., rng.integer(-16, 16)));
    });
}

TEST(Inverse, RankVerificationPreservesAccuratePartialFactors) {
    // NumPy 2.3.5. Partial pivoting cancels exactly despite the small
    // determinant. A small residual alone would accept a poor solution.
    using M = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    using V = md::tensor<double, md::extents<std::size_t, 2>>;
    const auto check = [](double d) {
        const M a{{1, 5, 2, 10 + d}};
        const V b{{6, 12 + d}};
        const auto [x, ok] = md::linalg::solve(a, b);
        const auto [v, valid] = md::linalg::inv(a);
        ASSERT_TRUE(ok && valid);
        EXPECT_MD_EQ(x, (V{{1., 1.}}));
        EXPECT_MD_EQ(v, (M{{(10 + d) / d, -5 / d, -2 / d, 1 / d}}));
    };
    check(0x1p-45);
    md_test::for_cases(0xc084u, 16, [&](auto &rng) {
        check(std::ldexp(1., -rng.integer(28, 45)));
    });
}

TEST(Inverse, SensitivePivotPreservesTheExactInverse) {
    // det(A) = 4*d. These entries of A^-1 are exactly representable.
    // NumPy 2.3.5 (local LAPACK) loses low bits at d = 2^-45.
    using M = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    using V = md::tensor<double, md::extents<std::size_t, 2>>;
    const auto check = [](double d, double scale) {
        const M a{{(3. + d) * scale, 4. * scale, 3. * scale, 4. * scale}};
        const V b{{(7. + d) * scale, 7. * scale}};
        const auto [x, ok] = md::linalg::solve(a, b);
        auto out = a;
        const auto [v, valid] = md::linalg::inv(out, out);
        ASSERT_TRUE(ok && valid);
        EXPECT_MD_EQ(x, (V{{1., 1.}}));
        const double r = 1. / (d * scale);
        EXPECT_MD_EQ(v, (M{{r, -r, -.75 * r, .75 * r + .25 / scale}}));
    };
    check(0x1p-45, 1.);
    md_test::for_cases(0x9133u, 32, [&](auto &rng) {
        const double d = std::ldexp(1., -rng.integer(30, 46));
        check(d, std::ldexp(1., rng.integer(-32, 32)));
    });
}

TEST(Inverse, InferOnlySmallSquareWorkspacesFromValidatedAxes) {
    using Rows = md::extents<std::size_t, md::dyn, 3>;
    using Cols = md::extents<std::size_t, 3, md::dyn>;
    using Square = md::extents<std::size_t, 3, 3>;
    using md::linalg::detail::solve_workspace_extents;
    static constexpr double data[]{0, 4, 0, 2, 0, 0, 0, 0, 8};
    static constexpr md::mdspan<const double, Rows> ar(data, 3);
    const md::mdspan<const double, Cols> ac(data, 3);
    const md::mdspan<const double, md::dims<2>> a(data, 3, 3);
    double storage[9]{};
    md::mdspan<double, Rows> out(storage, 3);
    md::mdspan<double, md::dims<1>> x(storage, 3);
    md::mdspan<double, md::extents<std::size_t, 3>> fixed(storage);
    static_assert(
        std::same_as<decltype(solve_workspace_extents<double, md::dyn>(ar, x)),
                     Square>);
    static_assert(
        std::same_as<decltype(solve_workspace_extents<double, md::dyn>(ac, x)),
                     Square>);
    static_assert(
        std::same_as<decltype(solve_workspace_extents<double, 3>(a, x)),
                     Square>);
    static_assert(std::same_as<
                  decltype(solve_workspace_extents<double, md::dyn>(a, fixed)),
                  Square>);
    // For a general solve, output columns count RHSs, not equations.
    static_assert(decltype(solve_workspace_extents<double, md::dyn>(
                      a, out))::rank_dynamic() == 2);
    static_assert(decltype(solve_workspace_extents<double, 1024>(
                      a, x))::rank_dynamic() == 2);

    // Even a fully static input must not force an 8 MiB LU on the stack.
    using Large =
        md::mdspan<const double, md::extents<std::size_t, 1024, 1024>>;
    using Tall =
        md::mdspan<const double, md::extents<std::size_t, 4096, md::dyn>>;
    static_assert(decltype(solve_workspace_extents<double, md::dyn>(
                      std::declval<Large>(), x))::rank_dynamic() == 2);
    static_assert(decltype(solve_workspace_extents<double, md::dyn>(
                      std::declval<Tall>(), x))::rank_dynamic() == 2);

    // A retry tile also consumes space when the LU order is static.
    using Medium = md::mdspan<const float, md::extents<std::size_t, 83, 83>>;
    static_assert(decltype(solve_workspace_extents<double, md::dyn, 6144>(
                      std::declval<Medium>(), x))::rank_dynamic() == 2);

    const auto [inverse, ok] = md::linalg::inv(ar);
    static_assert(
        std::same_as<decltype(inverse), const md::tensor<double, Rows>>);
    ASSERT_TRUE(ok);
    EXPECT_EQ(inverse(0, 1), .5);
    EXPECT_EQ(inverse(1, 0), .25);
    EXPECT_EQ(inverse(2, 2), .125);
    const auto inv_out = md::linalg::inv(a, out);
    static_assert(std::same_as<decltype(inv_out.first), decltype(out)>);
    ASSERT_TRUE(inv_out.second);
    EXPECT_MD_ALLCLOSE(inv_out.first, inverse);

    constexpr md::tensor<double, md::extents<std::size_t, 3>> b{{8, 2, 24}};
    static_assert(md::linalg::solve(ar, b).first(1) == 2.);
    static_assert(decltype(md::linalg::solve(ar, x).first)::rank_dynamic() ==
                  1);
    const auto sol = md::linalg::solve(a, b, x);
    static_assert(std::same_as<decltype(sol.first), decltype(x)>);
    ASSERT_TRUE(sol.second);
    EXPECT_EQ(sol.first(0), 1.);
    EXPECT_EQ(sol.first(1), 2.);
    EXPECT_EQ(sol.first(2), 3.);
}
