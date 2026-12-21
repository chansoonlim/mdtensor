/**
 * @file
 * @brief Floating-point solve retry counts, independent of wall-clock timing.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <cmath>
#include <type_traits>

// Count the adaptive kernel explicitly, irrespective of the default policy.
// Only this test executable instruments the header. No clocks or hooks
// are needed on the normal solve path, including constant evaluation.
namespace {
struct {
    int residuals, corrections, primes;
} counts;
} // namespace
#define MDTENSOR_TEST_SOLVE_COUNT(field)                                       \
    do {                                                                       \
        if (!std::is_constant_evaluated())                                     \
            ++::counts.field;                                                  \
    } while (false)

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif
#undef MDTENSOR_TEST_SOLVE_COUNT

namespace {
namespace md = mdtensor;
using Matrix = md::tensor<float, md::dims<2>>;
constexpr int k = 64;

float sign(unsigned i, unsigned j) {
    return std::popcount(i & j) % 2 ? -1.f : 1.f;
}

// Generate B from an unrounded solution Q / d. The integer and dyadic
// terms below give exact float inputs, even when the solution needs thirds.
void check(const Matrix &a, Matrix &q, int d) {
    const int n = static_cast<int>(a.extent(0));
    Matrix b(n, k);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < k; ++c) {
            double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += double(a(i, j)) * q(j, c);
            b(i, c) = float(sum / d);
            ASSERT_EQ(double(b(i, c)) * d, sum);
        }
    }
    for (auto &v : q.container())
        v /= d;
    counts = {};
    const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
    ASSERT_TRUE(ok);
    EXPECT_MD_EQ(x, q);
    EXPECT_EQ(counts.primes, 0);
}

TEST(SolveRetries, TinyOffDiagonalDoesNotObscureAnyPivot) {
    // The tail shrinks along a diagonally dominant tridiagonal system.
    // A tiny corner coupling should not force full exact elimination.
    constexpr int n = 65;
    md::tensor<double, md::dims<2>> a(n, n);
    md::tensor<double, md::dims<1>> b(n);
    for (int i = 0; i < n; ++i) {
        a(i, i) = 4;
        if (i) {
            a(i, i - 1) = .7;
            a(i - 1, i) = .8;
        }
    }
    b(0) = 1;
    // Include a corner whose product falls below the least subnormal.
    for (double h : {0x1p-80, 0x1p-1010}) {
        a(0, n - 1) = h;
        counts = {};
        const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(counts.primes, 0);
        EXPECT_GT(x(n - 1), 0.);
        for (int i = 0; i < n; ++i) {
            double sum{};
            for (int j = 0; j < n; ++j)
                sum += a(i, j) * x(j);
            EXPECT_NEAR(sum, b(i), 1.e-13 * std::abs(x(i)));
        }
    }
}

TEST(SolveRetries, CountersObserveRetries) {
    // Make the zero-count checks meaningful. A cyclic system with
    // det(A) = 2^31 - 1 has a component just below a rounding midpoint.
    Matrix a(5, 5), b(5, 1);
    for (int i = 0; i < 5; ++i) {
        a(i, i) = i == 4 ? 128 : 64;
        a(i, (i + 1) % 5) = -1;
        b(i, 0) = i == 0 ? -1 : a(i, i) - 1;
    }
    counts = {};
    const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(1, 0), 0x1.fffffep-1f);
    EXPECT_GT(counts.primes, 0);
    EXPECT_GT(counts.residuals, 0);

    // A near-singular cycle with exact x = (t, 1, 1, 1, 1)/3.
    constexpr float h = 0x1p-14f, t = 0x1p-20f;
    for (int i = 0; i < 5; ++i) {
        a(i, i) = 3;
        a(i, (i + 1) % 5) = -3;
        b(i, 0) = 0;
    }
    a(3, 3) *= 1 + h;
    b(0, 0) = t - 1;
    b(3, 0) = h;
    b(4, 0) = 1 - t;
    counts = {};
    const auto [y, valid] = md::linalg::solve(md::exec::accurate, a, b);
    ASSERT_TRUE(valid);
    EXPECT_EQ(y(0, 0), t / 3);
    EXPECT_GT(counts.corrections, 0);
}

TEST(SolveRetries, EquationScaling) {
    // A sensitive pair followed by 3 R (mI + J) R. Scaling one
    // equation scales its RHS too, and must not trigger elimination.
    constexpr int m = 62, n = m + 2;
    constexpr float h = 0x1p-24f;
    const auto run = [&](float r, float scale, float drop, int scaled = 1,
                         bool symmetric = true) {
        SCOPED_TRACE(::testing::Message()
                     << "r=" << r << " scale=" << scale << " drop=" << drop
                     << " scaled=" << scaled);
        Matrix a(n, n), q(n, k);
        a(0, 0) = a(0, 1) = a(1, 0) = 1;
        a(1, 1) = 1 - h;
        const auto weight = [=](int i) { return i < scaled ? r : 1.f; };
        for (int i = 0; i < m; ++i) {
            const auto left = symmetric ? weight(i) : 1.f;
            for (int j = 0; j < m; ++j)
                a(i + 2, j + 2) = 3 * (1 + m * (i == j)) * left * weight(j);
        }
        a(2, 2) -= 3 * drop;
        for (int j = 2; j < n; ++j)
            a(2, j) *= scale;
        for (int c = 0; c < k; ++c) {
            q(0, c) = 3;
            q(1, c) = -3;
            for (int i = 0; i < m; ++i)
                q(i + 2, c) = i == c % m ? 1 : -1;
        }
        check(a, q, 3);
    };
    for (float scale : {.5f, 1.f, 2.f, 4.f})
        run(15.f / 16, scale, 0);
    for (float drop : {3.f, 4.f})
        run(1, 1, drop);
    // Multiple enlarged radii consume each other's diagonal slack.
    for (int scaled : {2, 3})
        for (float r : {15.f / 16, .75f, .5f, .125f})
            run(r, 2, 0, scaled);
    // Nearly all columns can be small. Keep the peak-share proposal
    // even when column sums would need many relaxation sweeps.
    run(1.f / 16, 1, 0, m - 3, false);
}

TEST(SolveRetries, PermutedDominantCoefficients) {
    // The small first coordinate can move the largest entry away from
    // the pivot diagonal. Each dominant column must still be used once.
    constexpr int m = 14, n = m + 2;
    for (int shift : {0, 5}) {
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int i) { return (3 * i + 2 * shift) % n; };
        const auto scale = [](int i) { return i ? 1.f : 1.f / 16; };
        Matrix a(n, n), q(n, k);
        a(row(0), col(0)) = a(row(0), col(1)) = a(row(1), col(0)) = 1;
        a(row(1), col(1)) = 1 - 0x1p-24f;
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                a(row(i + 2), col(j + 2)) =
                    3 * (1 + m * (i == j)) * scale(i) * scale(j);
        for (int c = 0; c < k; ++c) {
            q(col(0), c) = 3;
            q(col(1), c) = -3;
            for (int i = 0; i < m; ++i)
                q(col(i + 2), c) = i == c % m ? 1 : -1;
        }
        check(a, q, 3);
    }
}

TEST(SolveRetries, RoundedMixedBlock) {
    // The exact bidiagonal solution starts with 1 + r + ... + r^4.
    // It rounds to ones, so the nonzero residual must not re-solve H.
    // Use more than one tile, then connect the blocks as a control.
    constexpr int m = 32, n = m + 6, width = 17;
    for (bool connected : {false, true}) {
        Matrix a(n, n), b(n, width);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j)
                a(i, j) = 3 * sign(i, j);
            for (int c = 0; c < width; ++c)
                b(i, c) = ((i ? 0 : m) - 2 * sign(i, c)) / 16;
        }
        for (int i = m; i < n; ++i) {
            a(i, i) = 1;
            if (i < n - 2)
                a(i, i + 1) = -0x1p-25f;
            for (int c = 0; c < width; ++c)
                b(i, c) = i == n - 1 ? 0 : 1;
        }
        if (connected) {
            a(0, m) = 1;
            for (int c = 0; c < width; ++c)
                b(0, c) += 1;
        }
        counts = {};
        const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
        ASSERT_TRUE(ok);
        for (int c = 0; c < width; ++c) {
            // H^-1 e0 = ones / 32. Coupling subtracts
            // (r + ... + r^4)/96 from every entry. The leading
            // r/96 puts +1/48 exactly at the midpoint. The rest
            // tips it down one ulp, while -1/48 rounds as before.
            const float positive = connected ? 0x1.555554p-6f : 1.f / 48;
            for (int i = 0; i < m; ++i)
                EXPECT_EQ(x(i, c), i == c ? -1.f / 48 : positive);
            for (int i = m; i < n; ++i)
                EXPECT_EQ(x(i, c), i == n - 1 ? 0 : 1);
        }
        if (connected) {
            EXPECT_GT(counts.primes, 0);
            continue;
        }
        EXPECT_EQ(counts.primes, 0);
        // Reuse slot zero of the next tile for a full retry. Its
        // scaled RHS spread must override the preceding partial retry.
        b(n - 1, 8) = 0x1p-35f;
        counts = {};
        const auto [y, valid] = md::linalg::solve(md::exec::accurate, a, b);
        ASSERT_TRUE(valid);
        EXPECT_GT(counts.primes, 0);
        for (int c = 0; c < width; ++c) {
            for (int i = 0; i < n - 1; ++i)
                EXPECT_EQ(y(i, c), x(i, c));
            EXPECT_EQ(y(n - 1, c), b(n - 1, c));
        }
    }
}

TEST(SolveRetries, PermutedIndependentZero) {
    // diag(3H, [[1,-r],[0,1]], 1). Changing the last solution to
    // zero leaves the mixed pair active and the Hadamard block unchanged.
    constexpr int m = 64, n = m + 3;
    for (int shift : {0, 5}) {
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int j) { return (j + 2 * shift) % n; };
        Matrix a(n, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                a(row(i), col(j)) = 3 * sign(i, j);
        for (int i = m; i < n; ++i)
            a(row(i), col(i)) = 1;
        for (float r : {0x1p-23f, 0x1p-24f}) {
            SCOPED_TRACE(::testing::Message()
                         << "shift=" << shift << " r=" << r);
            a(row(m), col(m + 1)) = -r;
            Matrix q(n, k);
            for (int c = 0; c < k; ++c) {
                for (int i = 0; i < m; ++i)
                    q(col(i), c) = i == c ? -1 : 1;
                q(col(m), c) = q(col(m + 1), c) = 48;
                q(col(m + 2), c) = c % 2 ? 48 : 0;
            }
            check(a, q, 48);
        }
    }
}

TEST(SolveRetries, LooseTriangularBound) {
    // The comparison bound for triu(3) doubles in every column, but
    // the inverse has just two nonzero diagonals. A nonrepresentable
    // solution of ordinary size must not trigger residual correction.
    Matrix a(k, k), q(k, k);
    for (int i = 0; i < k; ++i) {
        for (int j = i; j < k; ++j)
            a(i, j) = 3;
        for (int c = 0; c < k; ++c)
            q(i, c) = sign(i, c);
    }
    check(a, q, 3);
    EXPECT_EQ(counts.residuals, 0);
    EXPECT_EQ(counts.corrections, 0);
}

TEST(SolveRetries, ExactMixedPairAndAmplifiedBlock) {
    // The mixed pair has exact x = (1, 1). A disconnected homogeneous
    // pair can flag the rounded +/-1/48 in H without changing that pair.
    // Put the result back into the RHS to exercise alias protection.
    constexpr int m = 64, n = m + 4;
    for (int shift : {0, 5}) {
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int j) { return (j + 2 * shift) % n; };
        Matrix a(n, n);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j)
                a(row(i), col(j)) = 3 * sign(i, j);
        a(row(m), col(m)) = a(row(m + 1), col(m + 1)) = 1;
        a(row(m), col(m + 1)) = -0x1p-24f;
        a(row(m + 2), col(m + 2)) = a(row(m + 2), col(m + 3)) = 1;
        a(row(m + 3), col(m + 2)) = 1;
        for (float d : {0x1p-15f, 0x1p-16f}) {
            SCOPED_TRACE(::testing::Message()
                         << "shift=" << shift << " d=" << d);
            a(row(m + 3), col(m + 3)) = 1 - d;
            Matrix b(n, k), expected(n, k);
            for (int c = 0; c < k; ++c) {
                for (int i = 0; i < m; ++i) {
                    b(row(i), c) = ((i ? 0 : m) - 2 * sign(i, c)) / 16;
                    expected(col(i), c) = (i == c ? -1.f : 1.f) / 48;
                }
                b(row(m), c) = 1 - 0x1p-24f;
                b(row(m + 1), c) = 1;
                expected(col(m), c) = expected(col(m + 1), c) = 1;
            }
            counts = {};
            const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b, b);
            ASSERT_TRUE(ok);
            EXPECT_EQ(x.data_handle(), &b(0, 0));
            EXPECT_MD_EQ(x, expected);
            EXPECT_EQ(counts.primes, 0);
        }
    }
}

TEST(SolveRetries, HomogeneousChain) {
    // The inverse estimate of a disjoint triangular chain with zero
    // RHS must not force corrections of the normal block 3(mI + J).
    constexpr int m = 64, l = 40, n = m + l + 2;
    Matrix a(n, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            a(i, j) = 3 * (m * (i == j) + 1);
    for (int i = m; i < n; ++i)
        a(i, i) = 1;
    for (bool chain : {false, true}) {
        SCOPED_TRACE(chain);
        if (chain) {
            // Same nonzero probe as Solve.FloatInverseProbeCancellation.
            constexpr float first[] = {-.25f, .5f, -1.f};
            for (int j = 0; j < l; ++j) {
                float rem = 1;
                for (int i = j; i < l; ++i) {
                    const bool neg = i == l - 1 || i % 4 < 2;
                    const float y = i < 3 ? first[i] : (neg ? -.25f : .25f);
                    a(m + i, m + j) = (i == j ? 35.f : -29.f) / 32;
                    rem -= a(m + i, m + j) * y;
                }
                a(n - 2, m + j) = a(n - 1, m + j) = rem / 4;
            }
            a(n - 2, n - 1) = a(n - 1, n - 2) = -.5f;
        }
        Matrix q(n, k);
        for (int i = 0; i < m; ++i)
            for (int c = 0; c < k; ++c)
                q(i, c) = i == c ? 1 : sign(i, (i >> 1) & 0x15);
        check(a, q, 3);
        EXPECT_EQ(counts.corrections, 0);
    }
}

TEST(SolveRetries, ConnectedMixedCoefficients) {
    // A = (1-d) I + d J. Both A and its inverse are dense. The inverse
    // diagonal rounds to 1, and its tails are normal on both sides of
    // the mixed-row threshold. Use the analytic inverse as the oracle.
    for (int n : {5, 7, 64}) {
        for (double d : {0x1p-23, 0x1p-24, 0x1p-25}) {
            SCOPED_TRACE(::testing::Message() << "n=" << n << " d=" << d);
            const float tail = float(-d / ((1 - d) * (1 + (n - 1) * d)));
            Matrix a(n, n), b(n, n), expected(n, n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) {
                    a(i, j) = i == j ? 1.f : float(d);
                    b(i, j) = i == j;
                    expected(i, j) = i == j ? 1.f : tail;
                }
            for (bool inverse : {false, true}) {
                counts = {};
                const auto [x, ok] =
                    inverse ? md::linalg::inv(md::exec::accurate, a)
                            : md::linalg::solve(md::exec::accurate, a, b);
                ASSERT_TRUE(ok);
                EXPECT_MD_EQ(x, expected);
                // At orders 5 and 7 these tails nearly touch a midpoint.
                // An uncertain interval must still take the exact path.
                if (d == 0x1p-25 && n < 8) {
                    EXPECT_GT(counts.primes, 0);
                } else {
                    EXPECT_EQ(counts.primes, 0);
                    EXPECT_EQ(counts.residuals, 0);
                    EXPECT_EQ(counts.corrections, 0);
                }
            }
        }
    }
}

TEST(SolveRetries, TailsStraddleThreshold) {
    // A = diag(1-d) + d ones^T. A single column has tails on both
    // sides of the screening cutoff. Use the rank-one inverse formula.
    constexpr int n = 16;
    const auto d = [](int i) { return i % 2 ? 0x1p-23 : 0x1p-24; };
    Matrix a(n, n), expected(n, n);
    double scale = 1;
    for (int i = 0; i < n; ++i)
        scale += d(i) / (1 - d(i));
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            a(i, j) = i == j ? 1.f : float(d(i));
            const auto term = d(i) / (scale * (1 - d(j)));
            expected(i, j) = float(((i == j) - term) / (1 - d(i)));
        }
    counts = {};
    const auto [x, ok] = md::linalg::inv(md::exec::accurate, a);
    ASSERT_TRUE(ok);
    EXPECT_MD_EQ(x, expected);
    EXPECT_EQ(counts.primes, 0);
}

TEST(SolveRetries, ScaledNeighbourColumns) {
    // diag(3 R T C, [[1,1],[1,1-h]]), T = tridiag(1,d,1).
    // Adjacent column scales can jointly defeat diagonal dominance.
    // Rescale the equations and permute rows and columns separately.
    constexpr int m = 62, n = m + 2;
    const auto run = [&](int shift, float d, float r, bool centre) {
        SCOPED_TRACE(::testing::Message()
                     << "d=" << d << " shift=" << shift << " r=" << r
                     << " centre=" << centre);
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int i) { return (3 * i + shift) % n; };
        const auto weight = [=](int i) {
            if (centre)
                return i == m / 2 ? r : 1.f;
            return i % 3 == 0 ? 1.f : i % 3 == 1 ? .75f : r;
        };
        Matrix a(n, n), q(n, k);
        a(row(m), col(m)) = a(row(m + 1), col(m)) = a(row(m), col(m + 1)) = 1;
        a(row(m + 1), col(m + 1)) = 1 - 0x1p-24f;
        for (int i = 0; i < m; ++i) {
            const auto scale = shift && i % 2 == 0 ? .5f : 1.f;
            for (int j = 0; j < m; ++j) {
                const auto t = i == j ? d : i + 1 == j || j + 1 == i;
                a(row(i), col(j)) = 3 * scale * t * weight(j);
            }
        }
        for (int c = 0; c < k; ++c) {
            q(col(m), c) = 3;
            q(col(m + 1), c) = -3;
            for (int i = 0; i < m; ++i)
                q(col(i), c) = i == c ? 1 : -1;
        }
        check(a, q, 3);
    };
    // As d approaches 2, several weak rows must be rebalanced together.
    for (float d : {2.125f, 2.03125f, 2.015625f, 2.f})
        for (int shift : {0, 5})
            for (float r : {.75f, .5f, .25f})
                run(shift, d, r, false);
    // Only three terms contribute error in each interior equation.
    // Charging for every zero forced repeated exact elimination at
    // d = 2 + 1/512 even though every component rounds safely.
    for (float d : {2 + 0x1p-8f, 2 + 0x1p-9f, 2 + 0x1p-10f, 2.f})
        for (int shift : {0, 5})
            run(shift, d, 1.f / 32, true);
}

TEST(SolveRetries, MixedPairAndSmallUniformComponents) {
    // A = diag(3H, [[1,-d],[0,1]], 1), B = [HQ; ones; 0].
    // Q/3 has a small diagonal, and 1+d rounds to 1. Resolve the
    // Hadamard warning before retrying only the rounded mixed pair.
    constexpr int m = 64, n = m + 3;
    constexpr float h = 0x1p-11f;
    Matrix a(n, n), b(n, k);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j)
            a(i, j) = 3 * sign(i, j);
        for (int c = 0; c < k; ++c)
            b(i, c) =
                (i ? 0 : m) - (1 - h) * sign(i, c) - 2 * sign(i, (c + 1) % m);
    }
    a(m, m) = a(m + 1, m + 1) = a(m + 2, m + 2) = 1;
    a(m, m + 1) = -0x1p-25f;
    for (int c = 0; c < k; ++c)
        b(m, c) = b(m + 1, c) = 1;
    counts = {};
    const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(counts.primes, 0);
    for (int c = 0; c < k; ++c) {
        for (int i = 0; i < m; ++i) {
            const float q = i == c ? h : i == (c + 1) % m ? -1.f : 1.f;
            EXPECT_EQ(x(i, c), q / 3);
        }
        EXPECT_EQ(x(m, c), 1);
        EXPECT_EQ(x(m + 1, c), 1);
        EXPECT_EQ(x(m + 2, c), 0);
    }
}

TEST(SolveRetries, MixedRightHandSideAndStarInverse) {
    // Dense A and B have diagonal one and constant off-diagonals d and
    // b. Removing all but the first off-diagonal row and column of A
    // gives a star whose inverse has normal tails of orders d and d^2.
    constexpr auto check_system = []<int n>(bool star, double d, double b) {
        using E = md::extents<std::size_t, n, n>;
        const double denom = 1 - (n - 1) * d * d;
        const double tail = (b - d) / ((1 - d) * (1 + (n - 1) * d));
        md::tensor<float, E> a{}, rhs{};
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                a(i, j) = i == j ? 1 : (!star || !i || !j ? d : 0);
                rhs(i, j) = i == j ? 1 : b;
            }
        const auto [x, ok] =
            star ? md::linalg::inv(md::exec::accurate, a)
                 : md::linalg::solve(md::exec::accurate, a, rhs);
        if (!ok)
            return false;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double want = (i == j ? (1 - b) / (1 - d) : 0) + tail;
                if (star)
                    want = !i && !j   ? 1 / denom
                           : !i || !j ? -d / denom
                                      : (i == j) + d * d / denom;
                if (x(i, j) != float(want))
                    return false;
            }
        return true;
    };
    static_assert(check_system.operator()<20>(false, 0x1p-24, 0x1p-27));
    static_assert(check_system.operator()<20>(true, 0x1p-24, 0x1p-27));
    // The RHS alone is mixed. Stay within the default constexpr budget.
    static_assert(check_system.operator()<20>(false, 0x1p-23, 0x1p-24));
    const auto run = [&](bool star, double d, double b) {
        counts = {};
        EXPECT_TRUE(check_system.operator()<64>(star, d, b));
        EXPECT_EQ(counts.primes, 0);
    };
    run(true, 0x1p-24, 0x1p-27);
    run(false, 0x1p-24, 0x1p-27);
    run(false, 0x1p-23, 0x1p-24);
    run(false, 0x1p-24, 0x1p-26);
    // At order 32 and d = 2^-26, the relative distance of the tail
    // to a rounding midpoint is only 3.42 guard units. Even half that
    // gap cannot cover the row guard. Keep the exact fallback.
    for (double b : {0., 0x1p-27}) {
        counts = {};
        EXPECT_TRUE(check_system.operator()<32>(false, 0x1p-26, b));
        EXPECT_GT(counts.primes, 0);
    }
}

TEST(SolveRetries, CancellingTails) {
    // Equal solutions at the identity pair cancel h and -h exactly.
    // The first ordering loses both terms before the Hadamard sum.
    constexpr int m = 64, n = m + 2;
    for (int d : {2, 0}) {
        const int s = d ? 0 : m;
        for (float h : {0x1p-48f, 0x1p-60f}) {
            SCOPED_TRACE(::testing::Message() << "d=" << d << " h=" << h);
            Matrix a(n, n), q(n, k);
            a(s, s) = a(s + 1, s + 1) = 1;
            for (int c = 0; c < k; ++c)
                q(s, c) = q(s + 1, c) = 1;
            for (int i = 0; i < m; ++i) {
                a(d + i, s) = h;
                a(d + i, s + 1) = -h;
                for (int j = 0; j < m; ++j)
                    a(d + i, d + j) = j ? sign(i, j) : .5f;
                for (int c = 0; c < k; ++c)
                    q(d + i, c) = i == c ? 0x1p-19f : sign(i, (i >> 1) & 0x15);
            }
            check(a, q, 1);
            EXPECT_EQ(counts.residuals, 0);
            EXPECT_EQ(counts.corrections, 0);
        }
    }
}
} // namespace
