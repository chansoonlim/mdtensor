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
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/cholesky.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 4, 4>>{
        {6, 3, 4, 8, 3, 6, 5, 1, 4, 5, 10, 7, 8, 1, 7, 25}};

    const auto [l, valid] = md::linalg::cholesky(a, false);

    const md::tensor<value_t, md::extents<index_t, 4, 4>> expected{
        {2.449490, 0.000000, 0.000000, 0.000000, 1.224745, 2.121320, 0.000000,
         0.000000, 1.632993, 1.414214, 2.309401, 0.000000, 3.265986, -1.414214,
         1.587713, 3.132491}};
    EXPECT_MD_ALLCLOSE(l, expected);

    EXPECT_TRUE(valid);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 4, 4>>{
        {6, 3, 4, 8, 3, 6, 5, 1, 4, 5, 10, 7, 8, 1, 7, 25}};

    constexpr auto out = md::linalg::cholesky(a, false);
    constexpr auto l = std::get<0>(out);
    constexpr auto valid = std::get<1>(out);

    constexpr md::tensor<value_t, md::extents<index_t, 4, 4>> expected{
        {2.449490, 0.000000, 0.000000, 0.000000, 1.224745, 2.121320, 0.000000,
         0.000000, 1.632993, 1.414214, 2.309401, 0.000000, 3.265986, -1.414214,
         1.587713, 3.132491}};
    STATIC_ASSERT_MD_ALLCLOSE(l, expected);

    static_assert(valid);
}

TEST(Cholesky, IntegerInputsReconstructBothTriangles) {
    constexpr md::tensor<int, md::extents<std::size_t, 2, 2>> a{{2, 1, 1, 2}};
    constexpr auto lower = md::linalg::cholesky(a);
    constexpr auto upper = md::linalg::cholesky<int>(a, true);
    static_assert(lower.second && upper.second);
    static_assert(
        std::is_same_v<typename decltype(lower.first)::value_type, double>);
    static_assert(
        std::is_same_v<typename decltype(upper.first)::value_type, double>);
    static_assert(lower.first(0, 1) == 0 && upper.first(1, 0) == 0);
    STATIC_ASSERT_MD_EQ(upper.first, md::transpose(lower.first));
    STATIC_ASSERT_MD_NEAR(
        md::linalg::matmul(lower.first, md::transpose(lower.first)), a, 1e-14);
    STATIC_ASSERT_MD_NEAR(
        md::linalg::matmul(md::transpose(upper.first), upper.first), a, 1e-14);
}

TEST(Cholesky, BatchValidityUsesFloatingPivots) {
    // The first two matrices are positive definite. Rounding the first
    // pivot of the second matrix to 1 would make its next pivot negative.
    const md::tensor<int, md::dims<3>> a{
        {2, 1, 1, 2, 2, 2, 2, 3, 1, 1, 1, 1}, 3, 2, 2};
    const md::tensor<bool, md::dims<1>> expected{{true, true, false}, 3};
    for (const bool upper : {false, true}) {
        const auto [factors, valid] = md::linalg::cholesky(a, upper);
        ASSERT_MD_EQ(valid, expected);
        for (std::size_t i = 0; i < 2; ++i) {
            const auto f =
                md::submdspan(factors, i, md::full_extent, md::full_extent);
            const auto t = md::transpose(f);
            const auto original =
                md::submdspan(a, i, md::full_extent, md::full_extent);
            if (upper) {
                EXPECT_MD_NEAR(md::linalg::matmul(t, f), original, 1e-14);
            } else {
                EXPECT_MD_NEAR(md::linalg::matmul(f, t), original, 1e-14);
            }
        }
    }
}

TEST(Cholesky, CalculationTypeControlsInputsAndWiderOutput) {
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    Matrix out{};
    for (bool upper : {false, true}) {
        const Matrix a{{2., 1., 1., 2.}};
        const auto [ref, ok] = md::linalg::cholesky<float>(a, upper);
        const auto [view, valid] = md::linalg::cholesky<float>(a, upper, out);
        ASSERT_TRUE(ok && valid);
        EXPECT_EQ(view.data_handle(), out.data());
        EXPECT_MD_EQ(out, ref);

        // The last diagonal rounds to 1 in float before subtracting 1.
        const Matrix b{{1., 1., 1., 1. + 0x1p-25}};
        EXPECT_TRUE(md::linalg::cholesky(b, upper).second);
        EXPECT_FALSE(md::linalg::cholesky<float>(b, upper, out).second);
    }
}

TEST(Cholesky, FloatPivotsNearZeroUseOriginalTriangle) {
    // NumPy 2.3.5 float32. The two determinants have opposite signs.
    using Matrix = md::tensor<float, md::extents<std::size_t, 2, 2>>;
    constexpr Matrix negative{{5.f, 3.f, 3.f, 1.8f}};
    constexpr Matrix positive{{2.f, 3.f, 3.f, 4.5f + 0x1p-21f}};
    static_assert(!md::linalg::cholesky(negative).second);
    constexpr auto ref = md::linalg::cholesky(positive);
    static_assert(ref.second && ref.first(1, 1) > 0);

    for (bool upper : {false, true}) {
        Matrix in = positive;
        in(upper ? 1 : 0, upper ? 0 : 1) = 123.f; // Unselected triangle.
        const auto [factor, valid] = md::linalg::cholesky(in, upper, in);
        ASSERT_TRUE(valid);
        EXPECT_FLOAT_EQ(factor(1, 1), 0.00069053397f);
        EXPECT_EQ(factor(upper ? 1 : 0, upper ? 0 : 1), 0.f);
        EXPECT_FALSE(md::linalg::cholesky(negative, upper).second);
    }
}

TEST(Cholesky, FloatPreservesBatchValidityAndStoragePrecision) {
    using Batch = md::tensor<float, md::dims<3>>;
    const Batch a{{5.f, 3.f, 3.f, 1.8f, 2.f, 3.f, 3.f, 4.5f + 0x1p-21f, 2.f,
                   3.f, 3.f, 4.5f},
                  3,
                  2,
                  2};
    md::tensor<double, md::dims<3>> wider(3, 2, 2);
    const auto [ref, ok] = md::linalg::cholesky(a);
    const auto [view, valid] = md::linalg::cholesky(a, false, wider);
    EXPECT_FALSE(valid(0));
    ASSERT_TRUE(valid(1));
    EXPECT_FALSE(valid(2));
    EXPECT_MD_EQ(valid, ok);
    EXPECT_EQ(view(1, 1, 1), static_cast<double>(ref(1, 1, 1)));
}

TEST(Cholesky, FloatLeadingFactorsControlTheLastPivot) {
    // NumPy 2.3.5 float32. Both leading 2x2 determinants are exactly one.
    // Moving the last diagonal by one float ulp sets det(A) to +/-2^-21.
    using Matrix = md::tensor<float, md::extents<std::size_t, 3, 3>>;
    constexpr Matrix neg{{5, 3, 0, 3, 2, 1, 0, 1, 5.f - 0x1p-21f}};
    constexpr Matrix pos{{2, 3, 1, 3, 5, 0, 1, 0, 5.f + 0x1p-21f}};
    static_assert(!md::linalg::cholesky(neg).second);
    constexpr auto ref = md::linalg::cholesky(pos);
    static_assert(ref.second && ref.first(2, 2) > 0.f);
    static_assert(
        std::is_same_v<typename decltype(ref.first)::value_type, float>);

    for (bool upper : {false, true}) {
        Matrix a = pos;
        a(upper ? 2 : 0, upper ? 0 : 2) = -7; // Unselected triangle.
        const auto [view, valid] = md::linalg::cholesky(a, upper, a);
        ASSERT_TRUE(valid);
        EXPECT_EQ(view.data_handle(), a.data());
        EXPECT_FLOAT_EQ(view(2, 2), 0.00069053395f);
        EXPECT_EQ(view(upper ? 2 : 0, upper ? 0 : 2), 0.f);

        const md::tensor<float, md::dims<3>> batch{
            {5, 3, 0, 3, 2, 1, 0, 1, 5.f - 0x1p-21f,
             2, 3, 1, 3, 5, 0, 1, 0, 5.f + 0x1p-21f,
             2, 3, 1, 3, 5, 0, 1, 0, 5.f},
            3,
            3,
            3};
        const auto [f, ok] = md::linalg::cholesky(batch, upper);
        EXPECT_FALSE(ok(0));
        ASSERT_TRUE(ok(1));
        EXPECT_FALSE(ok(2));
        EXPECT_FLOAT_EQ(f(1, 2, 2), 0.00069053395f);
    }
}

TEST(Cholesky, FloatSchurUpdatesPreserveSmallLeadingMinors) {
    // NumPy 2.3.5 float32 agrees on validity. The first matrix has null
    // vector (-8,11,1). The others have leading 2x2 determinant one, so
    // their final pivots are exactly -1/512 and +1/512, respectively.
    using Shape = md::extents<std::size_t, 3, 3>;
    using Matrix = md::tensor<float, Shape>;
    constexpr Matrix singular{{10, 7, 3, 7, 5, 1, 3, 1, 13}};
    constexpr Matrix neg{
        {18770, 18907, 0, 18907, 19045, 1, 0, 1, 18770.f - 0x1p-9f}};
    constexpr Matrix pos{
        {21317, 21463, 0, 21463, 21610, 1, 0, 1, 21317.f + 0x1p-9f}};
    static_assert(!md::linalg::cholesky(singular).second);
    static_assert(!md::linalg::cholesky(neg, true).second);
    constexpr auto ref = md::linalg::cholesky(pos);
    static_assert(ref.second && ref.first(2, 2) == 0.044194174f);

    for (bool upper : {false, true}) {
        md::tensor<double, Shape> wider{};
        EXPECT_FALSE(md::linalg::cholesky(singular, upper, wider).second);
        EXPECT_FALSE(md::linalg::cholesky(neg, upper).second);
        ASSERT_TRUE(md::linalg::cholesky(pos, upper, wider).second);
        Matrix a = pos;
        const auto [view, valid] = md::linalg::cholesky(a, upper, a);
        ASSERT_TRUE(valid);
        EXPECT_EQ(view.data_handle(), a.data());
        EXPECT_MD_EQ(view, wider);
        EXPECT_FLOAT_EQ(view(2, 2), ref.first(2, 2));
    }
}

TEST(Cholesky, FloatRejectsAmplifiedRoundoffAfterElimination) {
    // NumPy 2.3.5 float32. The null vector is (-24,-43,-28,1).
    using Matrix = md::tensor<float, md::extents<std::size_t, 4, 4>>;
    constexpr Matrix singular{
        {10, -3, -4, -1, -3, 5, -5, 3, -4, -5, 11, -3, -1, 3, -3, 21}};
    static_assert(!md::linalg::cholesky(singular).second);
    for (bool upper : {false, true}) {
        md::tensor<float, md::dims<2>> a(4, 4);
        for (std::size_t i = 0; i < 4; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                a(i, j) = singular(i, j);
            }
        }
        EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
        a(3, 3) += 0x1p-19f;
        EXPECT_TRUE(md::linalg::cholesky(a, upper).second);
    }
}

TEST(Cholesky, RankOneAndAdjacentPositivePivot) {
    // NumPy 2.3.5 rejects the rank-one matrix (int32 and float64).
    // LAPACK can also reject its positive neighbor. Use the exact Schur
    // complement, 2^-49, as the reference in this one-ulp case.
    using Shape = md::extents<std::size_t, 2, 2>;
    constexpr md::tensor<int, Shape> ints{{10, 10, 10, 10}};
    constexpr md::tensor<double, Shape> rank_one{{10, 10, 10, 10}};
    constexpr md::tensor<double, Shape> pos{{10, 10, 10, 10 + 0x1p-49}};
    static_assert(!md::linalg::cholesky(ints).second);
    static_assert(!md::linalg::cholesky(rank_one, true).second);
    static_assert(md::linalg::cholesky(pos).second);
    for (bool upper : {false, true}) {
        EXPECT_FALSE(md::linalg::cholesky(ints, upper).second);
        for (double scale : {0x1p-900, 1., 0x1p900}) {
            auto a = rank_one;
            for (std::size_t i = 0; i < 4; ++i) {
                a.data()[i] *= scale;
            }
            a(upper ? 1 : 0, upper ? 0 : 1) = 0; // Unselected triangle.
            EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
            a(1, 1) -= scale * 0x1p-49;
            EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
            a(1, 1) = scale * pos(1, 1);
            const auto [f, ok] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(ok);
            EXPECT_NEAR(f(1, 1) * f(1, 1) / scale, 0x1p-49, 0x1p-95);
        }
    }
}

TEST(Cholesky, FloatSmallMinorAfterExactElimination) {
    // NumPy 2.3.5 float32 agrees on validity. Eliminating column zero
    // exactly leaves leading minors 6401, 1 and 2^-11.
    using Matrix = md::tensor<float, md::extents<std::size_t, 4, 4>>;
    constexpr Matrix pos{{1, 1, 0, 0, 1, 6402, 6481, 0, 0, 6481, 6562, 1, 0, 0,
                          1, 6401 + 0x1p-11f}};
    constexpr auto ref = md::linalg::cholesky(pos, true);
    static_assert(ref.second && ref.first(3, 3) == 0.022097087f);
    for (bool upper : {false, true}) {
        Matrix a = pos;
        ASSERT_TRUE(md::linalg::cholesky(a, upper).second);
        a(3, 3) = 6401;
        EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
        a(3, 3) -= 0x1p-11f;
        EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
    }
}

TEST(Cholesky, SensitiveGramReconstructsEachSelectedEntry) {
    // B has rows (n,1), (n+1,1), (0,1). Its Gram matrix has null
    // vector (-(n+1),n,1). NumPy 2.3.5 rejects n=2109 (int32/float64).
    // The leading 2x2 determinant is one, so adding delta to A(2,2)
    // makes the final pivot exactly delta, independent of conditioning.
    using Shape = md::extents<std::size_t, 3, 3>;
    constexpr md::tensor<int, Shape> singular{
        {4447882, 4449991, 1, 4449991, 4452101, 1, 1, 1, 1}};
    static_assert(!md::linalg::cholesky(singular, true).second);

    const auto check = [](int n) {
        SCOPED_TRACE(n);
        const int d = n * n + 1, b = d + n, c = b + n + 1;
        const md::tensor<int, Shape> gram{{d, b, 1, b, c, 1, 1, 1, 1}};
        for (bool upper : {false, true}) {
            EXPECT_FALSE(md::linalg::cholesky(gram, upper).second);
            for (double delta : {-0x1p-6, 0., 0x1p-6}) {
                md::tensor<double, Shape> a{};
                for (std::size_t j = 0; j < 9; ++j) {
                    a.data()[j] = gram.data()[j];
                }
                a(2, 2) += delta;
                a(upper ? 2 : 0, upper ? 0 : 2) = -7;
                const auto [f, valid] = md::linalg::cholesky(a, upper, a);
                ASSERT_EQ(static_cast<bool>(valid), delta > 0);
                if (!valid) {
                    continue;
                }
                EXPECT_NEAR(f(2, 2), 0.125, 1e-12);
                const auto l = [&](int i, int j) {
                    return upper ? f(j, i) : f(i, j);
                };
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j <= i; ++j) {
                        double value = 0;
                        for (int k = 0; k <= j; ++k) {
                            value += l(i, k) * l(j, k);
                        }
                        const double expected =
                            gram(i, j) + (j == 2 ? delta : 0);
                        EXPECT_NEAR(value, expected, 1e-13 * expected);
                    }
                }
            }
        }
    };
    check(2109);
    md_test::for_cases(0x2109u, 64,
                       [&](auto &rng) { check(rng.integer(1000, 4000)); });
}

TEST(Cholesky, IndependentBlocksPreserveValidity) {
    // Exact final pivot is +/- one float ulp or zero. NumPy 2.3.5
    // accepts the positive cases for both n=450 and n=505.
    const auto check = [](int n, int b, int d) {
        SCOPED_TRACE(n);
        const float x = n * n + 1, y = x + n, z = y + n + 1;
        const float ulp = std::nextafter(x, 2 * x) - x;
        for (int step : {-1, 0, 1}) {
            const md::tensor<float, md::extents<std::size_t, 3, 3>> c{
                {x, y, 0, y, z, 1, 0, 1, x + step * ulp}};
            for (bool upper : {false, true}) {
                const auto [f, ok] = md::linalg::cholesky(c, upper);
                ASSERT_EQ(static_cast<bool>(ok), step > 0);
                if (ok) {
                    EXPECT_FLOAT_EQ(f(2, 2), std::sqrt(ulp));
                    const float cross = upper ? f(1, 2) : f(2, 1);
                    EXPECT_FLOAT_EQ(f(1, 1) * cross, 1.f);
                    EXPECT_FLOAT_EQ(cross * cross + f(2, 2) * f(2, 2), c(2, 2));
                }
                for (std::size_t offset : {0u, 2u}) {
                    md::tensor<float, md::dims<2>> a(5, 5);
                    const auto p = offset == 0 ? 3 : 0;
                    a(p, p) = d;
                    a(p + 1, p) = a(p, p + 1) = b;
                    a(p + 1, p + 1) = b * b + 1;
                    for (std::size_t j = 0; j < 3; ++j) {
                        for (std::size_t k = 0; k < 3; ++k) {
                            a(offset + j, offset + k) = c(j, k);
                        }
                    }
                    const auto [factor, valid] = md::linalg::cholesky(a, upper);
                    ASSERT_EQ(static_cast<bool>(valid), step > 0);
                    if (valid) {
                        EXPECT_FLOAT_EQ(factor(offset + 2, offset + 2),
                                        f(2, 2));
                    }
                }
            }
        }
    };
    check(450, 1, 2);
    check(505, 1, 2);
    md_test::for_cases(0x6401u, 64, [&](auto &rng) {
        const int b = rng.integer(-5, 5);
        const int d = rng.integer(1, 8);
        check(80, b, d);
        check(rng.integer(160, 4000), b, d);
    });
}

TEST(Cholesky, RectangularGramNeedsPositiveShift) {
    md_test::for_cases(0x6a41u, 96, [](auto &rng) {
        md::tensor<int, md::extents<std::size_t, 4, 3>> b{};
        for (std::size_t i = 0; i < 12; ++i) {
            b.data()[i] = rng.integer(-4, 4);
        }
        auto gram = md::linalg::matmul(b, md::transpose(b));
        for (bool upper : {false, true}) {
            EXPECT_FALSE(md::linalg::cholesky(gram, upper).second);
            EXPECT_FALSE(md::linalg::cholesky<float>(gram, upper).second);
        }
        for (std::size_t j = 0; j < 4; ++j) {
            ++gram(j, j);
        }
        const auto check = [&]<class T>(double tol) {
            const auto [l, ok] = md::linalg::cholesky<T>(gram);
            const auto [u, valid] = md::linalg::cholesky<T>(gram, true);
            ASSERT_TRUE(ok && valid);
            EXPECT_MD_EQ(u, md::transpose(l));
            EXPECT_MD_NEAR(md::linalg::matmul(l, u), gram, tol);
        };
        check.template operator()<float>(1e-5);
        check.template operator()<double>(1e-12);
    });
}

TEST(Cholesky, PropagatesPivotErrorsThroughBidiagonalChains) {
    // A = L D L^T with unit bidiagonal L. Every entry is representable.
    // NumPy 2.3.5 rejects all three float32 cases at k=256. Use D.back()
    // as the exact Schur complement, including for its positive neighbor.
    using Shape = md::extents<std::size_t, 5, 5>;
    constexpr md::tensor<float, Shape> singular{
        {91,  23296, 0, 0, 0,   23296,  5963779, 768, 0, 0, 0,   768,   196611,
         768, 0,     0, 0, 768, 196611, 768,     0,   0, 0, 768, 196608}};
    static_assert(!md::linalg::cholesky(singular).second);
    static_assert([=] {
        auto a = singular;
        a(4, 4) += 0x1p-6f;
        const auto [f, ok] = md::linalg::cholesky(a, true);
        return ok && f(4, 4) == 0.125f;
    }());

    const auto check = []<class T>(int k, int first, int rest, T root) {
        constexpr int n = std::is_same_v<T, float> ? 5 : 4;
        using Extents = md::extents<std::size_t, n, n>;
        for (int sign : {-1, 0, 1}) {
            md::tensor<T, Extents> a{};
            a(0, 0) = first;
            for (int i = 1; i < n; ++i) {
                const int d = i == 1 ? first : rest;
                a(i, i - 1) = a(i - 1, i) = k * d;
                a(i, i) = k * k * d + (i == n - 1 ? sign * root * root : rest);
            }
            for (bool upper : {false, true}) {
                md::tensor<double, Extents> out{};
                const auto [f, ok] = md::linalg::cholesky(a, upper);
                const auto [view, valid] = md::linalg::cholesky(a, upper, out);
                ASSERT_EQ(static_cast<bool>(ok), sign > 0);
                ASSERT_EQ(static_cast<bool>(valid), sign > 0);
                if (ok) {
                    EXPECT_EQ(f(n - 1, n - 1), root);
                    EXPECT_MD_EQ(view, f);
                }
            }
        }
    };
    check(256, 91, 3, 0.125f);
    check(128, 2, 2, 0x1p-5);
    md_test::for_cases(0xC101u, 48, [&](auto &rng) {
        check(rng.integer(160, 280), 91, 3, 0.125f);
        check(rng.integer(64, 512), 2, 2, 0x1p-5);
    });
}

TEST(Cholesky, ExactFactorsStayValidBesideASensitiveBlock) {
    // NumPy 2.3.5 float32 and float64. A = L L^T for unit bidiagonal
    // L with subdiagonal k. Both blocks have determinant one.
    const auto check = []<class T>(int k) {
        using Matrix = md::tensor<T, md::dims<2>>;
        Matrix a(6, 6);
        a(0, 0) = 1;
        for (int i = 1; i < 6; ++i) {
            a(i, i) = k * k + 1;
            a(i, i - 1) = a(i - 1, i) = k;
        }
        const Matrix b{{65537, 65793, 65793, 66050}, 2, 2};
        for (bool upper : {false, true}) {
            const auto [fa, av] = md::linalg::cholesky(a, upper);
            const auto [fb, bv] = md::linalg::cholesky(b, upper);
            ASSERT_TRUE(av && bv);
            EXPECT_EQ(fa(5, 5), 1);
            EXPECT_EQ(upper ? fa(4, 5) : fa(5, 4), k);
            for (int p : {0, 2}) {
                const int q = p ? 0 : 6;
                Matrix c(8, 8);
                for (int i = 0; i < 6; ++i) {
                    for (int j = 0; j < 6; ++j) {
                        c(p + i, p + j) = a(i, j);
                    }
                }
                for (int i = 0; i < 2; ++i) {
                    for (int j = 0; j < 2; ++j) {
                        c(q + i, q + j) = b(i, j);
                    }
                }
                const auto [f, valid] = md::linalg::cholesky(c, upper, c);
                ASSERT_TRUE(valid);
                for (int i = 0; i < 6; ++i) {
                    for (int j = 0; j < 6; ++j) {
                        EXPECT_EQ(f(p + i, p + j), fa(i, j));
                    }
                }
                EXPECT_EQ(f(q + 1, q + 1), fb(1, 1));
            }
        }
    };
    check.template operator()<float>(1024);
    check.template operator()<double>(1024);
    md_test::for_cases(0xC304u, 32, [&](auto &rng) {
        const int k = rng.integer(512, 4095);
        check.template operator()<float>(k);
        check.template operator()<double>(-k);
    });
}

TEST(Cholesky, EquilibrationPreservesRepresentableCrossTerms) {
    // NumPy 2.3.5 float64. The last pivot forces a retry, and dividing
    // the first cross term by the large row scale alone underflows.
    using Matrix = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    constexpr Matrix a{{0x1p-1000, 0x1p-600, 0, 0x1p-600, 0x1p1000, 0x1p500, 0,
                        0x1p500, 1 + 0x1p-40}};
    constexpr auto ref = md::linalg::cholesky(a);
    static_assert(ref.second && ref.first(1, 0) == 0x1p-100);
    const auto check = [](int exponent, double cross) {
        const auto scale = std::ldexp(1., exponent);
        const Matrix x{{1 / (scale * scale), cross, 0, cross, scale * scale,
                        scale, 0, scale, 1 + 0x1p-40}};
        for (bool upper : {false, true}) {
            const auto [f, ok] = md::linalg::cholesky(x, upper);
            ASSERT_TRUE(ok);
            const double value = upper ? f(0, 1) : f(1, 0);
            EXPECT_EQ(value, cross * scale);
            EXPECT_EQ(f(0, 0) * value, cross);
            EXPECT_EQ(f(2, 2), 0x1p-20);
        }
    };
    check(500, 0x1p-600);
    md_test::for_cases(0xC505u, 48, [&](auto &rng) {
        const int exponent = rng.integer(450, 510);
        check(exponent, -std::ldexp(1., -rng.integer(630, 1000)));
    });
}

TEST(Cholesky, DenseDependenciesAmplifyCoherentErrors) {
    // NumPy 2.3.5 rejects both nonpositive examples. Use the exact
    // factorization A = L D L^T for the ill-conditioned positive neighbor.
    // L has ones on the diagonal and -k everywhere below it.
    const auto check = []<class T>(int n, int d, T k) {
        md::tensor<T, md::dims<2>> a(n, n);
        for (int i = 0; i < n; ++i) {
            a(i, i) = d * (1 + i * k * k);
            for (int j = 0; j < i; ++j) {
                a(i, j) = a(j, i) = d * k * (k * j - 1);
            }
        }
        for (int sign : {-1, 0, 1}) {
            a(n - 1, n - 1) = (n - 1) * d * k * k + sign * T{0.125};
            for (bool upper : {false, true}) {
                const auto [f, ok] = md::linalg::cholesky(a, upper);
                ASSERT_EQ(static_cast<bool>(ok), sign > 0);
                if (ok) {
                    EXPECT_EQ(f(n - 1, n - 1), std::sqrt(T{0.125}));
                    EXPECT_EQ(f(n - 2, n - 2), std::sqrt(T(d)));
                }
            }
        }
    };
    check(37, 5, 0.625);
    check(36, 91, 0.75f);
    md_test::for_cases(0xD123u, 12, [&](auto &rng) {
        const int n = rng.integer(30, 40);
        const int d = rng.integer(2, 95);
        const int k = rng.integer(4, 6);
        check(n, d, k / 8.);
        check(n, d, k / 8.f);
    });
}

TEST(Cholesky, ScaleBeforeSummingSubnormalSquares) {
    // NumPy 2.3.5 can accept a singular input at this scale. The exact
    // final Schur complement is s^2 * (1 - m * c^2).
    constexpr double s = 0x1p-537;
    constexpr auto matrix = [](int m, double c) {
        md::tensor<double, md::extents<std::size_t, 5, 5>> a{};
        for (int i = 0; i < 4; ++i) {
            a(i, i) = 1;
            if (i < m) {
                a(i, 4) = a(4, i) = s * c;
            }
        }
        a(4, 4) = s * s;
        return a;
    };
    static_assert(!md::linalg::cholesky(matrix(4, 0.5)).second);
    static_assert(!md::linalg::cholesky(matrix(3, 0.625)).second);
    constexpr auto pos = md::linalg::cholesky(matrix(3, 0.5));
    static_assert(pos.second && pos.first(4, 4) == s / 2);
    for (bool upper : {false, true}) {
        EXPECT_FALSE(md::linalg::cholesky(matrix(4, 0.5), upper).second);
        EXPECT_FALSE(md::linalg::cholesky(matrix(3, 0.625), upper).second);
        auto a = matrix(3, 0.5);
        const auto [f, ok] = md::linalg::cholesky(a, upper, a);
        ASSERT_TRUE(ok);
        EXPECT_EQ(f(4, 4), s / 2);
    }
}

TEST(Cholesky, ExactBidiagonalFactorsWithNonbinaryRatios) {
    // NumPy 2.3.5. A = F F^T with exactly representable F, but k / d
    // need not be exact in the corresponding unit lower factor.
    const auto check = []<class T>(int n, int d, int k) {
        md::tensor<T, md::dims<2>> a(n, n);
        a(0, 0) = d * d;
        for (int i = 1; i < n; ++i) {
            a(i, i - 1) = a(i - 1, i) = k * d;
            a(i, i) = k * k + d * d;
        }
        for (bool upper : {false, true}) {
            const auto [f, ok] = md::linalg::cholesky(a, upper);
            ASSERT_TRUE(ok);
            for (int i = 0; i < n; ++i) {
                EXPECT_EQ(f(i, i), d);
                if (i) {
                    EXPECT_EQ(upper ? f(i - 1, i) : f(i, i - 1), k);
                }
            }
        }
    };
    check.template operator()<double>(7, 3, 1024);
    check.template operator()<float>(7, 3, 1024);
    md_test::for_cases(0xD124u, 24, [&](auto &rng) {
        const int n = rng.integer(6, 10);
        const int d = 2 * rng.integer(1, 4) + 1;
        const int k = rng.integer(512, 2047);
        check.template operator()<double>(n, d, -k);
        check.template operator()<float>(n, d, k);
    });
}

TEST(Cholesky, IndependentRetryPreservesSmallEntries) {
    // NumPy 2.3.5. Scaling both sides of the first block before storing
    // its factor can underflow a representable off-diagonal entry.
    const auto check = [](int offset, double cross) {
        const int q = offset ? 0 : 2;
        for (bool upper : {false, true}) {
            md::tensor<double, md::extents<std::size_t, 5, 5>> a{};
            a(offset, offset) = 1;
            a(offset + 1, offset + 1) = 0x1p1000;
            a(offset, offset + 1) = a(offset + 1, offset) = cross;
            a(q, q) = 1;
            for (int i = q + 1; i < q + 3; ++i) {
                a(i, i) = 512 * 512 + 1;
                a(i - 1, i) = a(i, i - 1) = 512;
            }
            const auto [f, ok] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(ok);
            EXPECT_EQ(upper ? f(offset, offset + 1) : f(offset + 1, offset),
                      cross);
            EXPECT_EQ(f(q + 2, q + 2), 1.);
        }
    };
    check(0, 0x1p-600);
    check(3, 0x1.4p-574);
    md_test::for_cases(0xD125u, 24, [&](auto &rng) {
        const int offset = rng.integer(0, 1) * 3;
        check(offset, -std::ldexp(1.25, -rng.integer(574, 1000)));
    });
}

TEST(Cholesky, ScalingPreservesSubnormalIntermediates) {
    // NumPy 2.3.5 float64. Every nonzero input is normal. Eliminating
    // the first two columns leaves pivots 2^948 and about 2^-1074.
    // Rounding A(3,2) / 2^500 too early would erase even F(4,3).
    using Matrix = md::tensor<double, md::extents<std::size_t, 5, 5>>;
    const auto make = [](double scale, double cross) {
        Matrix a{};
        a(0, 0) = a(1, 1) = 1;
        a(0, 2) = a(2, 0) = scale;
        a(1, 3) = a(3, 1) = 0x1p-511;
        a(2, 2) = scale * scale * 0x1.0000000000001p0;
        a(3, 3) = 0x1.0000000000001p-1022;
        a(2, 3) = a(3, 2) = cross;
        a(2, 4) = a(4, 2) = scale * 0x1p485;
        a(4, 4) = 0x1p1023;
        return a;
    };
    constexpr auto f = md::linalg::cholesky(make(0x1p500, 0x1p-575));
    static_assert(f.second && f.first(3, 2) == 0x1p-1049 &&
                  f.first(4, 3) == -0.5);
    const auto check = [&](int e, double sign) {
        const double scale = std::ldexp(1., e);
        for (bool upper : {false, true}) {
            auto a = make(scale, std::ldexp(sign, e - 1075));
            const auto [l, ok] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(ok);
            EXPECT_EQ(upper ? l(3, 4) : l(4, 3), -sign * 0.5);
            const double tiny = sign > 0 ? 0x1p-1049 : -0x1p-1049;
            EXPECT_EQ(std::bit_cast<std::uint64_t>(upper ? l(2, 3) : l(3, 2)),
                      std::bit_cast<std::uint64_t>(tiny));
            // The same exponent gap can occur in a Schur update.
            const double cross = sign * 0x1p-575;
            const md::tensor<double, md::extents<std::size_t, 3, 3>> b{
                {1, cross, scale, cross, scale * scale, 0, scale, 0,
                 scale * scale * 0x1.0000000000001p0}};
            const auto [g, valid] = md::linalg::cholesky(b, upper);
            ASSERT_TRUE(valid);
            EXPECT_EQ(upper ? g(1, 2) : g(2, 1), -cross);
        }
    };
    check(500, 1.);
    md_test::for_cases(0xED31u, 24, [&](auto &rng) {
        const int e = rng.integer(500, 510);
        check(e, rng.integer(0, 1) ? 1. : -1.);
    });
}

TEST(Cholesky, ExactQuotientAfterTwoComponentProduct) {
    // NumPy 2.3.5 float64. The factor has diagonal 3 and subdiagonal k.
    // (3k)^2 can need over 53 bits even though dividing by 9 recovers
    // exactly k^2. Check both nonpositive neighbors of the last pivot.
    using Matrix = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    const auto make = [](double k, double last) {
        return Matrix{
            {9, 3 * k, 0, 3 * k, k * k + 9, 3 * k, 0, 3 * k, k * k + last}};
    };
    constexpr auto ref = md::linalg::cholesky(make(0x1p26 - 1, 9), true);
    static_assert(ref.second && ref.first(2, 2) == 3);
    const auto check = [&](double k) {
        for (bool upper : {false, true}) {
            const auto [f, ok] = md::linalg::cholesky(make(k, 9), upper);
            ASSERT_TRUE(ok);
            EXPECT_EQ(f(2, 2), 3);
            EXPECT_EQ(upper ? f(1, 2) : f(2, 1), k);
            EXPECT_FALSE(md::linalg::cholesky(make(k, 0), upper).second);
            EXPECT_FALSE(md::linalg::cholesky(make(k, -1), upper).second);
        }
    };
    check(0x1p26 - 1);
    md_test::for_cases(0xED32u, 32, [&](auto &rng) {
        check(2 * rng.integer(1 << 24, 1 << 25) - 1);
    });
}

TEST(Cholesky, PreserveCrossProductBeforeDivision) {
    // All inputs are normal. The cross product x * 2^-500 can round to
    // zero, but dividing it by the second diagonal recovers -x.
    using Matrix = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    const auto make = [](double x) {
        return Matrix{{1, x, 0x1p-500, x, 0x1p-1000, 0, 0x1p-500, 0, 1}};
    };
    constexpr auto lower = md::linalg::cholesky(make(0x1p-600));
    static_assert(lower.second && lower.first(2, 1) == -0x1p-600);
    for (bool upper : {false, true}) {
        for (double x : {0x1p-600, -0x1.4p-574, 0x1.8p-1000}) {
            auto a = make(x);
            const auto [f, ok] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(ok);
            EXPECT_EQ(upper ? f(1, 2) : f(2, 1), -x);
            EXPECT_EQ(upper ? f(2, 1) : f(1, 2), 0.);
        }
    }
}

TEST(Cholesky, FinitePivotAfterOverflowingSquare) {
    // sqrt(1 + 2^-52) rounds to 1, so squaring the first off-diagonal
    // would overflow. The exact last pivot is (2^971 - 2^919)/(1+2^-52).
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    constexpr Matrix a{
        {1 + 0x1p-52, 0x1p512, 0x1p512, std::numeric_limits<double>::max()}};
    constexpr auto upper = md::linalg::cholesky(a, true);
    static_assert(upper.second && upper.first(1, 1) > 0x1p485 &&
                  upper.first(1, 1) < 0x1p486);
    for (bool use_upper : {false, true}) {
        auto b = a;
        b(use_upper ? 1 : 0, use_upper ? 0 : 1) = 0;
        const auto [f, ok] = md::linalg::cholesky(b, use_upper, b);
        ASSERT_TRUE(ok);
        EXPECT_DOUBLE_EQ(f(1, 1), std::sqrt((0x1p971 - 0x1p919) / a(0, 0)));
        auto negative = a;
        negative(0, 0) = 1.;
        EXPECT_FALSE(md::linalg::cholesky(negative, use_upper).second);
    }
}

TEST(Cholesky, CancellationInFiniteOffDiagonalUpdate) {
    // Before scaling, the last two rows share products (1+e)(1-e)
    // and -1. Their exact sum is -2^-54, which changes the sign of
    // the update for A(3,2) = -2^-55.
    using Matrix = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    constexpr double e = 0x1p-27;
    const auto make = [](double scale, double sign) {
        const double t = -0x1p-55 * sign;
        const double v = (1 - e) * sign;
        Matrix a{{1, 0, 1 + e, v, 0, 1, 1, -sign, 1 + e, 1, 3 + 2 * e, t, v,
                  -sign, t, 3 - 2 * e}};
        for (auto &x : a.container())
            x *= scale;
        return a;
    };
    constexpr auto lower = md::linalg::cholesky(make(0x1p110, 1.));
    static_assert(lower.second && lower.first(3, 2) == 1.);
    for (bool upper : {false, true}) {
        for (double sign : {-1., 1.}) {
            for (double s : {0x1p-400, 1., 0x1p55, 0x1p400}) {
                auto a = make(s * s, sign);
                const auto [f, ok] = md::linalg::cholesky(a, upper, a);
                ASSERT_TRUE(ok);
                EXPECT_EQ(upper ? f(2, 3) : f(3, 2), sign * s * 0x1p-55);
            }
        }
    }
}

namespace {
struct CountingReader {
    using offset_policy = CountingReader;
    using element_type = const double;
    using reference = double;
    using data_handle_type = const double *;
    int *reads;
    double access(const double *p, std::size_t i) const {
        ++*reads;
        return p[i];
    }
    const double *offset(const double *p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(Cholesky, HarmlessSmallFactorKeepsOnePass) {
    using E = md::extents<std::size_t, 4, 4>;
    using L = md::core::stdex::layout_right;
    // A(2,1) and A(3,1) cancel exactly in the first update. The
    // selected triangle should be read once, including these zeros.
    for (double x : {.125, 0x1p-511, 0x1p-512, 0x1p-600}) {
        const double a[]{1,    x,     .125, .125, x,    1,     x / 8, x / 8,
                         .125, x / 8, 1,    .125, .125, x / 8, .125,  1};
        for (bool upper : {false, true}) {
            int reads = 0;
            const md::mdspan<const double, E, L, CountingReader> input(
                a, L::mapping<E>{}, CountingReader{&reads});
            const auto [f, ok] =
                md::linalg::cholesky(md::exec::native, input, upper);
            ASSERT_TRUE(ok);
            EXPECT_EQ(upper ? f(0, 1) : f(1, 0), x);
            EXPECT_EQ(upper ? f(1, 2) : f(2, 1), 0.);
            EXPECT_EQ(reads, 10);
        }
    }
}

TEST(Cholesky, RecomputeCancellationFromOriginalColumn) {
    // (A21 - A20*A10/A00) / sqrt(A11 - A10*A10/A00) = sqrt(2/3).
    // Rounding sqrt(3 * s) first reverses the sign. The fourth column
    // must have no influence on this entry of the leading block.
    using Matrix = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    constexpr auto make = [](double t) {
        constexpr double s = 0x1p108, u = 0x1.5555555555556p-2 * s;
        return Matrix{{3 * s, s, s, t, s, s, u, 0, s, u, s, 0, t, 0, 0, s}};
    };
    constexpr auto ref = md::linalg::cholesky(make(0x1p-512));
    static_assert(ref.second && ref.first(2, 1) > 0.81649 &&
                  ref.first(2, 1) < 0.81650);
    for (bool upper : {false, true}) {
        for (double t : {0., 0x1p-512}) {
            auto a = make(t);
            const auto [f, ok] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(ok);
            EXPECT_DOUBLE_EQ(upper ? f(1, 2) : f(2, 1), std::sqrt(2. / 3.));
        }
        // 5*1/5 is exactly one, despite the irrational first pivot root.
        const md::tensor<double, md::extents<std::size_t, 3, 3>> a{
            {5, 1, 5, 1, 5, 1, 5, 1, 10}};
        const auto [f, ok] = md::linalg::cholesky(a, upper);
        ASSERT_TRUE(ok);
        EXPECT_EQ(upper ? f(1, 2) : f(2, 1), 0.);
    }
}

TEST(Cholesky, IndependentDiagonalLeavesDenseBlockUnchanged) {
    // A large, disconnected diagonal used to shift the whole dense
    // block into compensated products, changing its rounding and cost.
    constexpr int n = 32;
    md::tensor<double, md::dims<2>> a(n, n);
    for (int i = 1; i < n; ++i) {
        for (int j = 1; j < n; ++j) {
            a(i, j) = i == j ? 1. : 1. / (64 * (1 + std::abs(i - j)));
        }
    }
    for (bool upper : {false, true}) {
        a(0, 0) = 1.;
        const auto [unit, ok] = md::linalg::cholesky(a, upper);
        ASSERT_TRUE(ok);
        a(0, 0) = 0x1p40;
        const auto [large, valid] = md::linalg::cholesky(a, upper);
        ASSERT_TRUE(valid);
        EXPECT_EQ(large(0, 0), 0x1p20);
        for (int i = 1; i < n; ++i) {
            for (int j = 1; j < n; ++j) {
                EXPECT_EQ(large(i, j), unit(i, j));
            }
        }
    }
}

TEST(Cholesky, PreserveSmallTermsAcrossOpposingUpdates) {
    // The contributions b^2/d and -b^2/d cancel. Each one has a low
    // part much larger than the original entry t, or the intervening
    // update x*x. Both residuals must survive the scaled LDL retry.
    constexpr double s = 0x1p512, d = 0x1.0000000000001p512, b = s / 4;
    constexpr double t = 0x1p256, x = 0x1p128;
    constexpr md::tensor<double, md::extents<std::size_t, 4, 4>> a{
        {d, 0, b, b, 0, d, b, -b, b, b, s, t, b, -b, t, s}};
    constexpr auto lower = md::linalg::cholesky(a);
    static_assert(lower.second && lower.first(3, 2) > 1.06904 &&
                  lower.first(3, 2) < 1.06905);
    const double want = t / std::sqrt(s - 2 * b * (b / d));
    for (bool upper : {false, true}) {
        auto m = a;
        const auto [f, ok] = md::linalg::cholesky(m, upper, m);
        ASSERT_TRUE(ok);
        EXPECT_DOUBLE_EQ(upper ? f(2, 3) : f(3, 2), want);
        EXPECT_EQ(upper ? f(3, 2) : f(2, 3), 0.);

        md::tensor<double, md::dims<2>> c{{d, 0, 0, b, b,  0,  1, 0, x,
                                           x, 0, 0, d, b,  -b, b, x, b,
                                           s, 0, b, x, -b, 0,  s},
                                          5,
                                          5};
        const auto [g, valid] = md::linalg::cholesky(c, upper);
        ASSERT_TRUE(valid);
        EXPECT_DOUBLE_EQ(upper ? g(3, 4) : g(4, 3), -want);
    }
}

TEST(Cholesky, IndependentPivotKeepsOnePassAtEitherOffset) {
    using E = md::extents<std::size_t, 4, 4>;
    using L = md::core::stdex::layout_right;
    for (int p : {0, 1}) {
        md::tensor<double, E> a{};
        for (int i = 0; i < 4; ++i)
            a(i, i) = 1.;
        a(p, p + 1) = a(p + 1, p) = a(p, p + 2) = a(p + 2, p) = .25;
        a(p + 1, p + 2) = a(p + 2, p + 1) = .0625;
        for (bool upper : {false, true}) {
            int reads = 0;
            const md::mdspan<const double, E, L, CountingReader> input(
                a.data(), L::mapping<E>{}, CountingReader{&reads});
            const auto [f, ok] =
                md::linalg::cholesky(md::exec::native, input, upper);
            ASSERT_TRUE(ok);
            EXPECT_EQ(f(p + 2, p + 1), 0.);
            EXPECT_EQ(f(p + 1, p + 2), 0.);
            EXPECT_EQ(reads, 10);

            // A root rounded to one does not certify a unit diagonal.
            auto m = a;
            const double d = m(p, p) = 1 + 0x1p-52;
            const auto [g, valid] = md::linalg::cholesky(m, upper, m);
            ASSERT_TRUE(valid);
            EXPECT_DOUBLE_EQ(upper ? g(p + 1, p + 2) : g(p + 2, p + 1),
                             0x1p-56 / d / std::sqrt(1 - .0625 / d));
            EXPECT_EQ(upper ? g(p + 1, p) : g(p, p + 1), 0.);
        }
    }
    // A shared column that itself depends on an earlier pivot must
    // still include that earlier elimination in the update.
    constexpr md::tensor<double, E> coupled{
        {1, .5, 0, 0, .5, 1.25, .25, .25, 0, .25, 1, .0625, 0, .25, .0625, 1}};
    constexpr auto f = md::linalg::cholesky(coupled, true);
    static_assert(f.second && f.first(2, 3) == 0);
}

TEST(Cholesky, OpposingRationalUpdatesKeepSmallComponent) {
    // Use the exact Schur complement as the reference for NumPy's
    // factorization. LAPACK rounding of these nearly cancelling terms
    // depends on the implementation and can even reverse the sign.
    // b^2/(3s) + b^2/(1.5s) - b^2/s vanishes before subtracting
    // b*c/s. Its sign is lost if the three quotients round separately.
    using Matrix = md::tensor<double, md::extents<std::size_t, 6, 6>>;
    const auto make = [](double s, double c) {
        const double b = s / 8;
        return Matrix{{3 * s, 0, 0, 0, b, b,  0, 1.5 * s, 0,  0, b, b,
                       0,     0, s, 0, b, -b, 0, 0,       0,  s, b, c,
                       b,     b, b, b, s, 0,  b, b,       -b, c, 0, s}};
    };
    constexpr auto lower = md::linalg::cholesky(make(0x1p256, 0x1p128));
    static_assert(lower.second && lower.first(5, 4) < -.12803 &&
                  lower.first(5, 4) > -.12804);
    for (bool upper : {false, true}) {
        for (double c : {-0x1p256, 0., 0x1p256}) {
            auto a = make(0x1p512, c);
            // Put the small update first.
            for (int k = 0; k < 6; ++k)
                std::swap(a(k, 0), a(k, 3));
            for (int k = 0; k < 6; ++k)
                std::swap(a(0, k), a(3, k));
            const auto [f, valid] = md::linalg::cholesky(a, upper, a);
            ASSERT_TRUE(valid);
            EXPECT_DOUBLE_EQ(upper ? f(4, 5) : f(5, 4),
                             -c / std::sqrt(61 * 0x1p512));
        }
    }
}

TEST(Cholesky, FloatOpposingUpdatesKeepOriginalEntry) {
    constexpr float s = 0x1p120f, b = s / 4, t = 0x1p60f;
    constexpr md::tensor<float, md::extents<std::size_t, 4, 4>> a{
        {s, 0, b, b, 0, s, b, -b, b, b, s, t, b, -b, t, s}};
    constexpr auto upper = md::linalg::cholesky(a, true);
    static_assert(upper.second && upper.first(2, 3) > 1.06904f &&
                  upper.first(2, 3) < 1.06905f);
    for (bool use_upper : {false, true}) {
        auto m = a;
        m(3, 2) = m(2, 3) = -t;
        const auto [f, ok] = md::linalg::cholesky(m, use_upper, m);
        ASSERT_TRUE(ok);
        EXPECT_FLOAT_EQ(use_upper ? f(2, 3) : f(3, 2), -1 / std::sqrt(.875f));
    }
}

TEST(Cholesky, IndependentCancellationSkipsFullRetry) {
    // A single cancelled entry should not cause the unrelated trailing
    // block to be factored twice. Count accesses instead of wall time.
    using E = md::extents<std::size_t, 8, 8>;
    using L = md::core::stdex::layout_right;
    md::tensor<double, E> a{};
    for (int i = 0; i < 8; ++i)
        a(i, i) = 1;
    for (int i : {2, 3}) {
        for (int j : {0, 1})
            a(i, j) = a(j, i) = .25;
    }
    a(3, 2) = a(2, 3) = .125;
    for (int i = 4; i < 8; ++i) {
        for (int j = 4; j < i; ++j)
            a(i, j) = a(j, i) = .01;
    }
    for (bool upper : {false, true}) {
        int reads = 0;
        const md::mdspan<const double, E, L, CountingReader> input(
            a.data(), L::mapping<E>{}, CountingReader{&reads});
        const auto [f, ok] =
            md::linalg::cholesky(md::exec::native, input, upper);
        ASSERT_TRUE(ok);
        EXPECT_EQ(upper ? f(2, 3) : f(3, 2), 0.);
        EXPECT_EQ(reads, 36);
    }
}

TEST(Cholesky, CoupledLeadingColumnsPreserveSmallSchurEntry) {
    // Apply row_0 += row_1 and its matching column operation to a
    // diagonal leading block (3s, 6s, 2s). The Schur complement is
    // unchanged because 1/3 + 1/6 - 1/2 is zero.
    constexpr double s = 0x1p256, b = s / 16, t = 0x1p128;
    for (int offset : {0, 9}) {
        const int n = offset + 5;
        md::tensor<double, md::dims<2>> a(n, n);
        for (int k = 0; k < n; ++k)
            a(k, k) = s;
        a(offset, offset) = 9 * s;
        a(offset, offset + 1) = a(offset + 1, offset) = 6 * s;
        a(offset + 1, offset + 1) = 6 * s;
        a(offset + 2, offset + 2) = 2 * s;
        for (int k : {n - 2, n - 1}) {
            a(k, offset) = a(offset, k) = 2 * b;
            a(k, offset + 1) = a(offset + 1, k) = b;
            a(k, offset + 2) = a(offset + 2, k) = k == n - 2 ? b : -b;
        }
        a(n - 1, n - 2) = a(n - 2, n - 1) = t;
        for (bool upper : {false, true}) {
            const auto [f, ok] = md::linalg::cholesky(a, upper);
            ASSERT_TRUE(ok);
            EXPECT_DOUBLE_EQ(upper ? f(n - 2, n - 1) : f(n - 1, n - 2),
                             1 / std::sqrt(1 - 1. / 256));
        }
    }
}

TEST(Cholesky, DenseSchurComplementAtCompileTime) {
    // For K = I + ones(k,k), K^-1 maps ones(k) to ones(k)/(k+1).
    // The alternating row is orthogonal to that vector. The surviving
    // numerator is sqrt(s), even when the preceding entries are huge.
    constexpr auto make = []<int k>() {
        constexpr double s = 0x1p256;
        md::tensor<double, md::extents<std::size_t, k + 2, k + 2>> a{};
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j)
                a(i, j) = i == j ? 2 * s : s;
            a(i, k) = a(k, i) = s / 16;
            a(i, k + 1) = a(k + 1, i) = i % 2 ? -s / 16 : s / 16;
        }
        a(k, k) = a(k + 1, k + 1) = s;
        a(k + 1, k) = a(k, k + 1) = 0x1p128;
        return a;
    };
    constexpr auto r = md::linalg::cholesky(make.template operator()<4>());
    static_assert(r.second && r.first(5, 4) > 1.00156 &&
                  r.first(5, 4) < 1.00157);
    const auto a = make.template operator()<14>();
    const auto [f, ok] = md::linalg::cholesky(a, true);
    ASSERT_TRUE(ok);
    EXPECT_DOUBLE_EQ(f(14, 15), 1 / std::sqrt(1 - 14. / (256 * 15)));

    // The eigenvector proof also applies beyond the former limit
    // of sixteen interacting predecessors, without a determinant.
    constexpr auto extended =
        md::linalg::cholesky(make.template operator()<18>());
    static_assert(extended.second && extended.first(19, 18) > 1.00185 &&
                  extended.first(19, 18) < 1.00186);
    EXPECT_DOUBLE_EQ(extended.first(19, 18),
                     1 / std::sqrt(1 - 18. / (256 * 19)));
}

TEST(Cholesky, OrthogonalSchurUpdatesReuseLeadingBlock) {
    // NumPy 2.3.5 float32/float64 semantics. The Walsh rows are
    // orthogonal eigenvectors of I + 11^T, so all trailing
    // off-diagonals are exactly zero, independent of LAPACK rounding.
    constexpr auto make = []<class T, int k>() {
        md::tensor<T, md::extents<std::size_t, 2 * k, 2 * k>> a{};
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j) {
                a(i, j) = 1 + (i == j);
                a(i + k, j) = a(j, i + k) =
                    std::popcount(unsigned(i & j)) % 2 ? -.0625 : .0625;
            }
            a(i + k, i + k) = 1;
        }
        return a;
    };
    constexpr auto f =
        md::linalg::cholesky(make.template operator()<float, 8>());
    static_assert(f.second && f.first(15, 15) > .98425f &&
                  f.first(15, 15) < .98426f && f.first(15, 14) == 0);

    constexpr int n = 32, k = n / 2;
    const auto a = make.template operator()<double, k>();
    using E = md::extents<std::size_t, n, n>;
    using L = md::core::stdex::layout_right;
    for (bool upper : {false, true}) {
        int reads = 0;
        const md::mdspan<const double, E, L, CountingReader> input(
            a.data(), L::mapping<E>{}, CountingReader{&reads});
        const auto [g, ok] =
            md::linalg::cholesky(md::exec::native, input, upper);
        ASSERT_TRUE(ok);
        // Count source reads rather than timing the repeated corrections.
        EXPECT_LT(reads, n * n * n);
        for (int i = k; i < n; ++i) {
            const double eigenvalue = i == k ? k + 1 : 1;
            EXPECT_DOUBLE_EQ(g(i, i), std::sqrt(1 - k / (256 * eigenvalue)));
            for (int j = k; j < i; ++j) {
                EXPECT_EQ(g(i, j), 0.);
                EXPECT_EQ(g(j, i), 0.);
            }
        }
        const auto lower = [&](int i, int j) {
            return upper ? g(j, i) : g(i, j);
        };
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j <= i; ++j) {
                double value = 0;
                for (int h = 0; h <= j; ++h)
                    value += lower(i, h) * lower(j, h);
                EXPECT_NEAR(value, a(i, j), 1.e-14);
            }
        }
    }
}

TEST(Cholesky, OrthogonalityAloneDoesNotCancelTheUpdate) {
    // x and y are orthogonal. Perturbing only one diagonal breaks
    // the eigenvector identity, leaving a small positive Schur entry.
    constexpr double t = 0x1p-42, b = .125;
    constexpr md::tensor<double, md::extents<std::size_t, 4, 4>> a{
        {2 + t, 1, b, b, 1, 2, b, -b, b, b, 1, 0, b, -b, 0, 1}};
    for (bool upper : {false, true}) {
        const auto [g, ok] = md::linalg::cholesky(a, upper);
        ASSERT_TRUE(ok);
        EXPECT_DOUBLE_EQ((upper ? g(2, 3) : g(3, 2)) * g(2, 2),
                         b * b * t / (3 + 2 * t));
    }
}

TEST(Cholesky, MixedLeadingBlockPreservesSmallSchurEntry) {
    // The leading block is s*M*M^T and the two cross columns
    // are s*M*(1,1,1)/16 and s*M*(1,-1,0)/16. The basis change
    // leaves their Schur update exactly zero in real arithmetic.
    constexpr double s = 0x1p256, m = 0x1p-20;
    const double matrix[3][3] = {{1, m, m}, {3 * m, 1, m}, {3 * m, 3 * m, 1}};
    md::tensor<double, md::extents<std::size_t, 5, 5>> a{};
    for (int i = 0; i < 3; ++i) {
        const auto &r = matrix[i];
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k)
                a(i, j) += s * r[k] * matrix[j][k];
        }
        a(i, 3) = a(3, i) = s * (r[0] + r[1] + r[2]) / 16;
        a(i, 4) = a(4, i) = s * (r[0] - r[1]) / 16;
    }
    a(3, 3) = a(4, 4) = s;
    for (double t : {-0x1p128, 0., 0x1p128}) {
        for (bool upper : {false, true}) {
            auto input = a;
            input(upper ? 3 : 4, upper ? 4 : 3) = t;
            const auto [f, ok] = md::linalg::cholesky(input, upper, input);
            ASSERT_TRUE(ok);
            EXPECT_DOUBLE_EQ(upper ? f(3, 4) : f(4, 3),
                             t / std::sqrt(s * (1 - 3. / 256)));
        }
    }
}

TEST(Cholesky, GramPivotSignIsScaleInvariant) {
    // NumPy 2.3.5 float64 can reject this Gram matrix depending
    // on scale. d*c-b*b is exactly one, so the pivot is scale/d.
    constexpr double n = 0x1p24, d = n * n + 1, b = d + n, c = b + n + 1;
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    constexpr auto f = md::linalg::cholesky(Matrix{{d, b, b, c}});
    static_assert(f.second && f.first(1, 1) > 0x1p-25);
    for (bool upper : {false, true}) {
        for (double s : {0x1p-900, 1., 2., 4., 8., 0x1p900}) {
            Matrix a{{s * d, s * b, s * b, s * c}};
            const auto [g, ok] = md::linalg::cholesky(a, upper);
            ASSERT_TRUE(ok);
            EXPECT_DOUBLE_EQ(g(1, 1), std::sqrt(s / d));
            a(1, 1) -= s / 16;
            EXPECT_FALSE(md::linalg::cholesky(a, upper).second);
        }
    }
}

TEST(Cholesky, CoupledGramPivotUsesLeadingMinors) {
    // NumPy 2.3.5 float64 may reject even the positive case. Before
    // scaling, the determinant is exactly a00 - n*n. The preceding
    // pivot contains a rounded division, so use the original minors.
    using Matrix = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    constexpr auto make = [](double n, int sign, double s) {
        return Matrix{{s * (n * n + sign), s * n, 0, s * n, s * (n * n + 1),
                       s * n, 0, s * n, s}};
    };
    constexpr auto f = md::linalg::cholesky(make(0x1p24, 1, 1.));
    static_assert(f.second && f.first(2, 2) > 0x1p-49 &&
                  f.first(2, 2) < 0x1p-48);
    for (double n : {0x1p24, 0x1p26}) {
        for (double s : {0x1p-800, 1., 2., 0x1p800}) {
            for (bool upper : {false, true}) {
                for (int sign : {-1, 0, 1}) {
                    const auto [g, ok] =
                        md::linalg::cholesky(make(n, sign, s), upper);
                    ASSERT_EQ(static_cast<bool>(ok), sign > 0);
                    if (ok) {
                        EXPECT_DOUBLE_EQ(g(2, 2), std::sqrt(s / (n * n * n * n +
                                                                 n * n + 1)));
                    }
                }
            }
        }
    }
}

TEST(Cholesky, ProportionalColumnPreservesSchurEntry) {
    // NumPy 2.3.5 float64 can lose the last off-diagonal. With B=I+11^T,
    // x=B*e_r/16 and y=(1-e_r)/16, y^T*inv(B)*x = y_r/16 = 0.
    // Check both orientations, including beyond the bounded minor size.
    constexpr double s = 0x1p256, t = 0x1p128;
    for (int k : {16, 17, 23}) {
        md::tensor<double, md::dims<2>> a(k + 2, k + 2);
        for (int i = 0; i < k; ++i) {
            for (int j = 0; j < k; ++j)
                a(i, j) = s * (1 + (i == j));
        }
        a(k, k) = a(k + 1, k + 1) = s;
        for (int r : {0, k - 1}) {
            for (int offset : {0, 1}) {
                const int x = k + offset, y = k + 1 - offset;
                for (int i = 0; i < k; ++i) {
                    a(x, i) = a(i, x) = a(i, r) / 16;
                    a(y, i) = a(i, y) = i == r ? 0. : s / 16;
                }
                const double update =
                    x == k ? 1. / 128 : (k - 1.) / (128 * (k + 1));
                for (double cross : {-t, 0., t}) {
                    a(x, y) = a(y, x) = cross;
                    for (bool upper : {false, true}) {
                        const auto [g, ok] = md::linalg::cholesky(a, upper);
                        ASSERT_TRUE(ok);
                        EXPECT_DOUBLE_EQ(upper ? g(k, k + 1) : g(k + 1, k),
                                         cross / std::sqrt(s * (1 - update)));
                    }
                }
            }
        }
    }
}

TEST(Cholesky, RoundedDiagonalMustStayPositive) {
    // U = I + 2048 S for the upper shift S. U U^T is SPD with det = 1.
    // Its last factor diagonal is 1/sqrt(sum(2048^(2i), i=0..n-1)).
    // It rounds to zero at n=15 in float. A wider out does not change
    // the calculation dtype. An explicit double calculation can succeed.
    md::tensor<float, md::dims<3>> a(3, 15, 15);
    md::tensor<double, md::dims<3>> wider(3, 15, 15);
    for (int b = 0; b < 3; ++b) {
        const int n = b == 0 ? 15 : b == 1 ? 14 : 1;
        for (int i = 0; i < 15; ++i) {
            for (int j = 0; j < 15; ++j) {
                const bool adjacent =
                    i < n && j < n && (i == j + 1 || j == i + 1);
                a(b, i, j) = i == j ? (i + 1 < n ? 4194305.f : 1.f)
                                    : (adjacent ? 2048.f : 0.f);
            }
        }
    }
    double d = 1;
    for (int i = 1; i < 15; ++i)
        d = 4194304. * d + 1;
    for (bool upper : {false, true}) {
        const auto [f, ok] = md::linalg::cholesky(a, upper);
        const auto [w, ok_w] = md::linalg::cholesky(a, upper, wider);
        const auto [g, ok_d] = md::linalg::cholesky<double>(a, upper);
        EXPECT_FALSE(ok(0));
        EXPECT_FALSE(ok_w(0));
        ASSERT_TRUE(ok_d(0));
        EXPECT_DOUBLE_EQ(g(0, 14, 14), 1 / std::sqrt(d));
        ASSERT_TRUE(ok(1));
        ASSERT_TRUE(ok_w(1));
        EXPECT_EQ(std::bit_cast<std::uint32_t>(f(1, 13, 13)),
                  std::bit_cast<std::uint32_t>(0x1p-143f));
        EXPECT_EQ(w(1, 13, 13), 0x1p-143);
        ASSERT_TRUE(ok(2));
        EXPECT_EQ(f(2, 14, 14), 1.f);
    }
}

TEST(Cholesky, TwoColumnSchurUpdate) {
    // NumPy float64 can lose the final off-diagonal. For B=I+11^T and
    // x=B(e_r+b e_c)/16, y^T inv(B) x = (y_r+b y_c)/16 vanishes.
    // Congruence scaling preserves this cancellation but can exhaust
    // the minor's expansion budget even at k=16.
    constexpr double s = 0x1p256, t = 0x1p128;
    for (int k : {16, 17, 23}) {
        md::tensor<double, md::dims<2>> a(k + 2, k + 2);
        a(k, k) = a(k + 1, k + 1) = s;
        for (bool scaled : {false, true}) {
            const int r = scaled ? k / 2 : k - 2, c = r + 1;
            const double b = scaled ? -2. : 1.;
            const auto d = [scaled](int i) {
                return scaled ? std::ldexp(i % 3 ? 1. : -1., i * 7 % 41 - 20)
                              : 1.;
            };
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < k; ++j) {
                    a(i, j) = s * d(i) * d(j) * (1 + (i == j));
                }
            }
            for (int offset : {0, 1}) {
                const int x = k + offset, y = k + 1 - offset;
                double norm = 0, sum = 0;
                for (int i = 0; i < k; ++i) {
                    double v = scaled && i % 2 == 0 ? -1. : 1.;
                    if (i == r)
                        v = scaled ? b : 0.;
                    if (i == c)
                        v = scaled ? -1. : 0.;
                    norm += v * v;
                    sum += v;
                    const double z = (1 + (i == r)) + b * (1 + (i == c));
                    a(x, i) = a(i, x) = s * d(i) * z / 16;
                    a(y, i) = a(i, y) = s * d(i) * v / 16;
                }
                const double update = x == k
                                          ? (1 + b + b * b) / 128
                                          : (norm - sum * sum / (k + 1)) / 256;
                for (double cross : {-t, 0., t}) {
                    a(x, y) = a(y, x) = cross;
                    for (bool upper : {false, true}) {
                        const auto [g, ok] = md::linalg::cholesky(a, upper);
                        ASSERT_TRUE(ok);
                        EXPECT_DOUBLE_EQ(upper ? g(k, k + 1) : g(k + 1, k),
                                         cross / std::sqrt(s * (1 - update)));
                    }
                }
            }
        }
    }
}

TEST(Cholesky, CoupledSchurUpdateFromSeveralColumns) {
    // B=factor*(D+11^T), x=B*c with count nonzero entries of
    // 1/(16*factor) in c. An odd factor can require a common divisor.
    // On those columns y sums to zero. Thus y^T inv(B) x=0, and the
    // last off-diagonal must retain the original sign even when NumPy
    // float64 cannot resolve the cancellation. Congruence scaling of
    // the leading block leaves that Schur complement unchanged.
    const auto check = [](auto shape, int count, int stride, int factor = 1) {
        md::tensor<double, decltype(shape)> a(shape);
        const int k = static_cast<int>(a.extent(0)) - 2;
        constexpr double s = 0x1p300;
        const auto d = [=](int i) {
            return std::ldexp(1., (i - k / 2) * stride);
        };
        double norm = count * count;
        for (int i = 0; i < k; ++i) {
            const int diag = factor == 1 ? 1 : 1 + i;
            for (int j = 0; j < k; ++j)
                a(i, j) = s * d(i) * d(j) * factor * (1 + (i == j) * diag);
            const int extra = i < count ? diag : 0;
            norm += extra;
            a(k, i) = a(i, k) = s * d(i) * (count + extra) / 16;
            a(k + 1, i) = a(i, k + 1) =
                s * d(i) * (i == count - 1 ? 1 - count : 1) / 16;
        }
        a(k, k) = a(k + 1, k + 1) = s;
        const double root = std::sqrt(1 - norm / (256 * factor));
        for (double cross : {-1., 0., 1.}) {
            a(k, k + 1) = a(k + 1, k) = cross * 0x1p150;
            for (bool upper : {false, true}) {
                const auto run = [&](auto policy) {
                    const auto [l, ok] = md::linalg::cholesky(policy, a, upper);
                    ASSERT_TRUE(ok);
                    EXPECT_DOUBLE_EQ(upper ? l(k, k + 1) : l(k + 1, k),
                                     cross / root);
                };
                run(md::exec::balanced);
                run(md::exec::accurate);
            }
        }
    };
    check(md::extents<std::size_t, 7, 7>{}, 3, 28);
    check(md::dims<2>{19, 19}, 3, 0);
    check(md::dims<2>{25, 25}, 5, -7);
    check(md::dims<2>{21, 21}, 4, 3, 7);
}

TEST(Cholesky, CoupledSchurDenominatorAbsentFromDiagonal) {
    // B/s = diag(2,2,2,1,...) + u*u^T. The first three columns sum
    // to 80*x, so B^-1*x starts with three copies of 1/80 and ends
    // with zeros. Neither diagonal value 3 or 26 supplies the factor 5.
    constexpr int k = 17;
    constexpr double s = 0x1p300;
    md::tensor<double, md::dims<2>> a(k + 2, k + 2);
    const auto u = [](int i) { return i < 3 ? 1 : 5; };
    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j)
            a(i, j) = s * (u(i) * u(j) + (i == j) * (i < 3 ? 2 : 1));
        a(k, i) = a(i, k) = s * (i < 3 ? 1 : 3) / 16;
        a(k + 1, i) = a(i, k + 1) = s * (i == 2 ? -2 : 1) / 16;
    }
    a(k, k) = a(k + 1, k + 1) = s;
    const double root = std::sqrt(1 - 3. / (16 * 80));
    for (double cross : {-1., 0., 1.}) {
        a(k, k + 1) = a(k + 1, k) = cross * 0x1p150;
        for (bool upper : {false, true}) {
            const auto run = [&](auto policy) {
                const auto [l, ok] = md::linalg::cholesky(policy, a, upper);
                ASSERT_TRUE(ok);
                EXPECT_DOUBLE_EQ(upper ? l(k, k + 1) : l(k + 1, k),
                                 cross / root);
            };
            run(md::exec::balanced);
            run(md::exec::accurate);
        }
    }
}

TEST(Cholesky, StaticWorkspaceHasABoundedFootprint) {
    using Small = md::mdspan<float, md::extents<std::size_t, 16, 16>>;
    using Large = md::mdspan<float, md::extents<std::size_t, 1024, 1024>>;
    using md::linalg::detail::cholesky_rows;
    using Fixed = decltype(cholesky_rows<double>(std::declval<Small>()));
    using Dynamic = decltype(cholesky_rows<double>(std::declval<Large>()));
    static_assert(Fixed::static_extent(0) == 16);
    static_assert(Dynamic::static_extent(0) == md::core::dyn);
    using Result =
        decltype(md::linalg::cholesky(std::declval<const Large &>()));
    static_assert(Result::first_type::static_extent(0) == 1024);
}

TEST(Cholesky, TinyEntriesPreserveDefiniteness) {
    // NumPy 2.3.5 rejects this symmetric matrix. The all-ones vector
    // has eigenvalue -t/2, even though the first two minors are positive.
    constexpr auto check = []<class T>(T t, T half, T off, bool upper) {
        using A = md::tensor<T, md::extents<std::size_t, 3, 3>>;
        using B = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        const A a{{t, off, off, off, t, off, off, off, t}};
        const B b{{t, half, half, t}};
        const auto [l, ok] = md::linalg::cholesky(b, upper);
        const T cross = upper ? l(0, 1) : l(1, 0);
        return !md::linalg::cholesky(a, upper).second && ok &&
               cross == l(0, 0) / 2 && l(0, 0) * l(0, 0) == t &&
               l(1, 1) / l(0, 0) > T{0.86} && l(1, 1) / l(0, 0) < T{0.87};
    };
    static_assert(check(0x1p-126f, 0x1p-127f, -0x1.8p-127f, false));
    static_assert(check(0x1p-1022, 0x1p-1023, -0x1.8p-1023, true));
    md_test::for_each_denormal_mode([&] {
        volatile float t = 0x1p-126f, half = 0x1p-127f, off = -0x1.8p-127f;
        volatile double d = 0x1p-1022, h = 0x1p-1023, x = -0x1.8p-1023;
        for (bool upper : {false, true}) {
            EXPECT_TRUE(check(t, half, off, upper));
            EXPECT_TRUE(check(d, h, x, upper));
            // All double source entries are normal. Only conversion
            // to the requested float calculation type needs protection.
            using M = md::tensor<double, md::extents<std::size_t, 3, 3>>;
            const double u = t, v = -0.75 * u;
            const M a{{u, v, v, v, u, v, v, v, u}};
            EXPECT_FALSE(md::linalg::cholesky<float>(a, upper).second);
        }
    });
}

TEST(Cholesky, TinyDiagonalAndCrossTermSurviveRetry) {
    // A positive subnormal diagonal forces a scaled retry in binary64.
    // The independent leading block must retain its exact cross term.
    md_test::for_each_denormal_mode([] {
        const auto check = []<class T>(T tiny) {
            using M = md::tensor<T, md::extents<std::size_t, 3, 3>>;
            const M a{{1, tiny, 0, tiny, 1, 0, 0, 0, tiny}};
            const auto [l, ok] = md::linalg::cholesky(a);
            ASSERT_TRUE(ok);
            using U = std::conditional_t<sizeof(T) == 4, std::uint32_t,
                                         std::uint64_t>;
            EXPECT_EQ(std::bit_cast<U>(l(1, 0)), std::bit_cast<U>(tiny));
            if constexpr (std::is_same_v<T, float>) {
                EXPECT_EQ(l(2, 2), 0x1p-64f);
            } else {
                EXPECT_EQ(l(2, 2), 0x1p-512);
            }
        };
        volatile float x = 0x1p-128f;
        volatile double y = 0x1p-1024;
        check(x);
        check(y);
    });
}

TEST(CholeskyPolicy, RetryAnUncertainPivotFromTheSelectedTriangle) {
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    // det(A) is exactly one ulp. FAST declines the uncertain pivot. The
    // other policies recover the exact positive factor from the original A.
    constexpr Matrix a{{1., 1., 1., 1. + 0x1p-52}};
    static_assert(!md::linalg::cholesky(md::exec::fast, a).second);
    constexpr auto ref = md::linalg::cholesky(md::exec::balanced, a);
    static_assert(ref.second && ref.first(1, 1) == 0x1p-26);
    constexpr Matrix regular{{4., 2., 2., 5.}};
    constexpr auto quick = md::linalg::cholesky(md::exec::fast, regular, true);
    static_assert(quick.second && quick.first(0, 1) == 1 &&
                  quick.first(1, 1) == 2 && quick.first(1, 0) == 0);

    for (bool upper : {false, true}) {
        const auto check = [&](auto policy) {
            Matrix x = a;
            x(upper ? 1 : 0, upper ? 0 : 1) =
                std::numeric_limits<double>::quiet_NaN();
            const auto [factor, ok] = md::linalg::cholesky(policy, x, upper, x);
            ASSERT_TRUE(ok);
            EXPECT_EQ(factor.data_handle(), x.data());
            EXPECT_EQ(x(1, 1), 0x1p-26);
            EXPECT_EQ(x(upper ? 1 : 0, upper ? 0 : 1), 0.);
        };
        check(md::exec::balanced);
        check(md::exec::accurate);
    }
}

TEST(CholeskyPolicy, SinglePrecisionReconstructionAndBatchValidity) {
    using Batch = md::tensor<float, md::dims<3>>;
    // Strictly diagonally dominant ordinary input, followed by an exact
    // singular matrix and a positive diagonal outside the direct range.
    const Batch a{{4, 1, 2, 1, 5,        -1, 2, -1, 8, 4, 1, 1, 1, 1,
                   1, 1, 1, 1, 0x1p-60f, 0,  0, 0,  1, 0, 0, 0, 1},
                  3,
                  3,
                  3};
    const auto check = [&](auto policy) {
        Batch out(3, 3, 3);
        const auto [l, ok] =
            md::linalg::cholesky(policy, a, false, md::noalias(out));
        const auto [u, valid] = md::linalg::cholesky(policy, a, true);
        ASSERT_MD_EQ(ok, valid);
        ASSERT_TRUE(ok(0));
        EXPECT_FALSE(ok(1));
        ASSERT_EQ(ok(2), policy.accuracy != md::Accuracy::FAST);
        if (ok(2)) {
            EXPECT_EQ(l(2, 0, 0), 0x1p-30f);
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_EQ(l(0, i, j), u(0, j, i));
                if (i < j) {
                    EXPECT_EQ(l(0, i, j), 0.f);
                }
                double product = 0;
                for (int k = 0; k < 3; ++k)
                    product += double(l(0, i, k)) * l(0, j, k);
                EXPECT_NEAR(product, a(0, i, j), 2e-6);
            }
        }
    };
    check(md::exec::fast);
    check(md::exec::balanced);
    check(md::exec::accurate);
}

TEST(CholeskyPolicy, RescaleTinyUpdatesBeforeDividing) {
    // Let h*l = 1. Eliminating the first two pivots creates an update
    // e*l^4 smaller than min(), but the next pivot root recovers a normal
    // e*l^(7/2). Corrections to the first three roots round away.
    md_test::for_each_denormal_mode([] {
        const auto run = []<class T>(T h, T l, T power) {
            using Matrix = md::tensor<T, md::extents<std::size_t, 4, 4>>;
            // Include the smallest normal factor in each dtype.
            constexpr T edge = sizeof(T) == 4 ? 0x1p-14 : 0x1p-126;
            for (const T e : {T{0x1p-4}, T{-0x1p-8}, T{0x1p-12}, edge}) {
                const Matrix a{
                    {h, l, l, 0, l, h, 0, e, l, 0, l, 0, 0, e, 0, l}};
                const auto check = [&](auto policy, bool upper) {
                    const auto [f, ok] = md::linalg::cholesky(policy, a, upper);
                    ASSERT_TRUE(ok);
                    EXPECT_EQ(upper ? f(2, 3) : f(3, 2), power * e);
                };
                for (const bool upper : {false, true}) {
                    check(md::exec::fast, upper);
                    check(md::exec::balanced, upper);
                    check(md::exec::accurate, upper);
                }
            }
        };
        const volatile float h = 0x1p32f;
        const volatile double k = 0x1p256;
        run(h, 0x1p-32f, 0x1p-112f);
        run(k, 0x1p-256, 0x1p-896);
    });
}

TEST(CholeskyPolicy, ZeroPrefixesPreserveBandedFactors) {
    // A = L L^T where L has diagonal 2 and subdiagonal 1. The skipped
    // region must be initialized even for an existing nonzero destination.
    for (std::size_t n : {7, 8, 9, 16}) {
        using Matrix = md::tensor<double, md::dims<2>>;
        Matrix a(n, n), out(n, n);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                a(i, j) = i == j ? (i == 0 ? 4. : 5.)
                                 : (i + 1 == j || j + 1 == i ? 2. : 0.);
            }
        }
        const auto check = [&](auto policy, bool upper) {
            for (auto &x : out.container())
                x = -17;
            const auto [f, ok] = md::linalg::cholesky(policy, a, upper, out);
            ASSERT_TRUE(ok);
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    const double expected = i == j ? 2 : (i == j + 1 ? 1 : 0);
                    EXPECT_EQ(upper ? f(j, i) : f(i, j), expected);
                }
            }
        };
        for (bool upper : {false, true}) {
            check(md::exec::fast, upper);
            check(md::exec::balanced, upper);
        }
    }
}
