/**
 * @file
 * @brief Float32 solve retry counts, independent of wall-clock timing.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <type_traits>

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
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_MD_EQ(x, q);
    EXPECT_EQ(counts.primes, 0);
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
    const auto [x, ok] = md::linalg::solve(a, b);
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
    const auto [y, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid);
    EXPECT_EQ(y(0, 0), t / 3);
    EXPECT_GT(counts.corrections, 0);
}

TEST(SolveRetries, EquationScaling) {
    // A sensitive pair followed by 3 R (mI + J) R. Scaling one
    // equation scales its RHS too, and must not trigger elimination.
    constexpr int m = 62, n = m + 2;
    constexpr float h = 0x1p-24f;
    const auto run = [&](float r, float scale, float drop) {
        SCOPED_TRACE(::testing::Message()
                     << "r=" << r << " scale=" << scale << " drop=" << drop);
        Matrix a(n, n), q(n, k);
        a(0, 0) = a(0, 1) = a(1, 0) = 1;
        a(1, 1) = 1 - h;
        const auto weight = [r](int i) { return i ? 1.f : r; };
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j)
                a(i + 2, j + 2) =
                    3 * (1 + m * (i == j)) * weight(i) * weight(j);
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
        const auto [x, ok] = md::linalg::solve(a, b);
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
        const auto [y, valid] = md::linalg::solve(a, b);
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
                    q(d + i, c) =
                        i == c ? 0x1p-19f : sign(i, (i >> 1) & 0x15);
            }
            check(a, q, 1);
            EXPECT_EQ(counts.residuals, 0);
            EXPECT_EQ(counts.corrections, 0);
        }
    }
}
} // namespace
