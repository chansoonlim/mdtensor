// SPDX-License-Identifier: Apache-2.0
// Verify the bounded policies against the original systems and analytic
// solutions. Neither policy uses another library solve as its reference.
#include "tests/common/gtest.hpp"

#include <limits>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace {
namespace md = mdtensor;
template <class T> using Matrix = md::tensor<T, md::extents<std::size_t, 2, 2>>;
template <class T> using Vector = md::tensor<T, md::extents<std::size_t, 2>>;

constexpr bool pivoted(auto policy) {
    constexpr Matrix<float> a{{0, 2, 4, 1}};
    constexpr Vector<float> b{{6, 11}};
    const auto [x, ok] = md::linalg::solve(policy, a, b);
    const auto [inv, valid] = md::linalg::inv(policy, a);
    return ok && valid && x(0) == 2 && x(1) == 3 && inv(0, 0) == -.125f &&
           inv(0, 1) == .25f && inv(1, 0) == .5f && inv(1, 1) == 0;
}
static_assert(pivoted(md::exec::fast));
static_assert(pivoted(md::exec::balanced));

TEST(SolvePolicy, PivotingAndMultipleRightHandSides) {
    const auto check = [](auto policy) {
        EXPECT_TRUE(pivoted(policy));
        const Matrix<float> a{{1, 3, 5, -1}};
        Matrix<float> b{{7, 1, 3, -11}};
        const auto [x, ok] = md::linalg::solve(policy, a, b, b);
        ASSERT_TRUE(ok);
        EXPECT_NEAR(x(0, 0), 1., 1e-5);
        EXPECT_NEAR(x(1, 0), 2., 1e-5);
        EXPECT_NEAR(x(0, 1), -2., 1e-5);
        EXPECT_NEAR(x(1, 1), 1., 1e-5);
    };
    check(md::exec::fast);
    check(md::exec::balanced);
}

TEST(SolvePolicy, RejectSingularAndNonfiniteInputs) {
    const auto check = [](auto policy) {
        const Vector<double> b{{1, 2}};
        const Matrix<double> singular{{1, 1, 2, 2}};
        EXPECT_FALSE(md::linalg::solve(policy, singular, b).second);
        EXPECT_FALSE(md::linalg::inv(policy, singular).second);
        for (double v : {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
            const Matrix<double> bad{{2, 1, 1, v}};
            EXPECT_FALSE(md::linalg::inv(policy, bad).second);
            const Matrix<double> good{{2, 1, 1, 2}};
            const Vector<double> rhs{{1, v}};
            EXPECT_FALSE(md::linalg::solve(policy, good, rhs).second);
        }
    };
    check(md::exec::fast);
    check(md::exec::balanced);
}

TEST(SolvePolicy, IllConditionedBatchDoesNotInvalidateItsNeighbours) {
    using Batch = md::tensor<double, md::extents<std::size_t, 2, 2, 2>>;
    const Batch a{{1, 1, 1, 1 + 0x1p-48, 1, 1, 1, -1}};
    const Vector<double> b{{2, 0}};
    const auto check = [&](auto policy) {
        const auto [x, ok] = md::linalg::solve(policy, a, b);
        EXPECT_FALSE(ok(0));
        ASSERT_TRUE(ok(1));
        EXPECT_EQ(x(1, 0), 1.);
        EXPECT_EQ(x(1, 1), 1.);
    };
    check(md::exec::fast);
    check(md::exec::balanced);
}

TEST(SolvePolicy, ExtraPrecisionResolvesCancellation) {
    // The pivot difference is resolvable in double but poorly conditioned
    // for native float arithmetic. Exact solution [1, -1].
    const Matrix<float> a{{1, 1, 1, 1 + 0x1p-16f}};
    const Vector<float> b{{0, -0x1p-16f}};
    EXPECT_FALSE(md::linalg::solve(md::exec::fast, a, b).second);
    const auto [x, ok] = md::linalg::solve(md::exec::balanced, a, b);
    static_assert(std::same_as<typename decltype(x)::value_type, float>);
    ASSERT_TRUE(ok);
    EXPECT_NEAR(x(0), 1., 1e-6);
    EXPECT_NEAR(x(1), -1., 1e-6);
}

TEST(SolvePolicy, EquilibrateRowsBeforeApplyingWorkingRange) {
    md_test::for_each_denormal_mode([] {
        const volatile double large = 0x1p1022;
        const volatile double small = 0x1p-1020;
        const Matrix<double> a{{small, .5 * small, -.5 * large, large}};
        const Vector<double> b{{1.5 * small, -2. * large}};
        const auto check = [&](auto policy) {
            const auto [x, ok] = md::linalg::solve(policy, a, b);
            ASSERT_TRUE(ok);
            EXPECT_NEAR(x(0), 2., 1e-14);
            EXPECT_NEAR(x(1), -1., 1e-14);
        };
        check(md::exec::fast);
        check(md::exec::balanced);
    });
}

TEST(SolvePolicy, RejectUnrepresentableInverseTail) {
    // A unit triangle with a small superdiagonal has a nonzero inverse
    // entry of magnitude 2^-150. Every input value fits in normal float.
    md_test::for_each_denormal_mode([] {
        const volatile float t = 0x1p-30f;
        md::tensor<float, md::extents<std::size_t, 6, 6>> a{};
        for (int i = 0; i < 6; ++i) {
            a(i, i) = 1;
            if (i > 0)
                a(i - 1, i) = t;
        }
        EXPECT_FALSE(md::linalg::inv(md::exec::fast, a).second);
        EXPECT_FALSE(md::linalg::inv(md::exec::balanced, a).second);
    });
}

TEST(SolvePolicy, ProportionalColumnHasTwoStructuralZeros) {
    using M = md::tensor<float, md::extents<std::size_t, 3, 3>>;
    using V = md::tensor<float, md::extents<std::size_t, 3>>;
    const M a{{.125f, 1.25f, -.125f, 1.5f, -.375f, .125f, .5f, 0, 1.5f}};
    const auto check = [&](auto policy) {
        // Exactly half the middle column and a perturbed control.
        for (float tail : {0.f, .125f}) {
            const V b{{.625f + .125f * tail, -.1875f + 1.5f * tail,
                       .5f * tail}};
            const auto [x, ok] = md::linalg::solve(policy, a, b);
            ASSERT_TRUE(ok);
            EXPECT_NEAR(x(0), tail, 1e-6);
            EXPECT_NEAR(x(1), .5f, 1e-6);
            EXPECT_NEAR(x(2), 0.f, 1e-6);
        }
    };
    check(md::exec::fast);
    check(md::exec::balanced);
}

TEST(SolvePolicy, RoundedLimitAloneCannotCertifyRange) {
    // The exact first component is FLT_MAX + 1, even if the working
    // precision rounds it back to FLT_MAX.
    const Matrix<float> a{{1, -1, 0, 1}};
    const Vector<float> b{{std::numeric_limits<float>::max(), 1}};
    EXPECT_FALSE(md::linalg::solve(md::exec::fast, a, b).second);
    EXPECT_FALSE(md::linalg::solve(md::exec::balanced, a, b).second);
}

TEST(SolvePolicy, RangeRiskCannotPassWithLostComponent) {
    md_test::for_each_denormal_mode([] {
        const volatile double t = 0x1p-1022;
        const Matrix<double> a{{1, .125, -.75, .75}};
        const Vector<double> b{{1.125 * t, -1.6875 * t}};
        EXPECT_FALSE(md::linalg::solve(md::exec::fast, a, b).second);
        EXPECT_FALSE(md::linalg::solve(md::exec::balanced, a, b).second);
        const auto [x, ok] = md::linalg::solve(md::exec::accurate, a, b);
        ASSERT_TRUE(ok);
        EXPECT_NEAR(x(0) / t, 1.25, 1e-14);
        EXPECT_NEAR(x(1) / t, -1., 1e-14);
    });
}
} // namespace
