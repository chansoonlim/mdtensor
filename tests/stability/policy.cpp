// SPDX-License-Identifier: Apache-2.0
// Verify the execution policies against the original systems and analytic
// solutions. Neither policy uses another library solve as its reference.
#include "tests/common/gtest.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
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
        if constexpr (policy.accuracy == md::Accuracy::FAST) {
            EXPECT_FALSE(ok(0));
        } else {
            ASSERT_TRUE(ok(0));
            EXPECT_EQ(x(0, 0), 0x1p49 + 2.);
            EXPECT_EQ(x(0, 1), -0x1p49);
        }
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

TEST(SolvePolicy, RoundInverseTailAtTheFirstSubnormalMidpoint) {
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
        const auto [x, ok] = md::linalg::inv(md::exec::balanced, a);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0, 4), 0x1p-120f);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(x(0, 5)), 0x80000000u);
    });
}

TEST(SolvePolicy, ProportionalColumnHasTwoStructuralZeros) {
    using M = md::tensor<float, md::extents<std::size_t, 3, 3>>;
    using V = md::tensor<float, md::extents<std::size_t, 3>>;
    const M a{{.125f, 1.25f, -.125f, 1.5f, -.375f, .125f, .5f, 0, 1.5f}};
    const auto check = [&](auto policy) {
        // Exactly half the middle column and a perturbed control.
        for (float tail : {0.f, .125f}) {
            const V b{
                {.625f + .125f * tail, -.1875f + 1.5f * tail, .5f * tail}};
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
        const auto check = [&](auto policy) {
            const auto [x, ok] = md::linalg::solve(policy, a, b);
            ASSERT_TRUE(ok);
            EXPECT_NEAR(x(0) / t, 1.25, 1e-14);
            EXPECT_NEAR(x(1) / t, -1., 1e-14);
        };
        check(md::exec::balanced);
        check(md::exec::accurate);
    });
}

// A change in exponent alone cannot make an identity system ill-conditioned.
constexpr bool ordinary_range() {
    const Matrix<double> a{{1, 0, 0, 1}};
    const Vector<double> b{{0x1p-300, 1}};
    const auto [x, ok] = md::linalg::solve(a, b);
    return ok && x(0) == b(0) && x(1) == b(1);
}
static_assert(ordinary_range());

TEST(SolvePolicy, ScaleDoesNotRejectWellConditionedEquations) {
    EXPECT_TRUE(ordinary_range());
    const Matrix<double> a{{1, 1, -1, 1}};
    for (double scale : {0x1p-300, 0x1p300, 0x1p-900, 0x1p900}) {
        const Vector<double> b{{3 * scale, scale}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0), scale);
        EXPECT_EQ(x(1), 2 * scale);
    }
}

TEST(SolvePolicy, TinyProductsSurviveCancellationInBothColumnOrders) {
    // x[0] is the negative of the small product in row zero. A row
    // residual measured relative to the two unit terms can miss it.
    const auto check = []<typename T> {
        using M = md::tensor<T, md::extents<std::size_t, 3, 3>>;
        using V = md::tensor<T, md::extents<std::size_t, 3>>;
        for (T c : {T{1}, T{0x1p-40}}) {
            for (int j : {1, 2}) {
                M a{{1, 1, 1, 0, 1, 0, 0, 0, 1}};
                V b{{1, 1, 1}};
                a(0, j) = c;
                b(j) = T{0x1p-80} / c;
                const auto [x, ok] = md::linalg::solve(a, b);
                ASSERT_TRUE(ok);
                EXPECT_EQ(x(0), -T{0x1p-80});
                EXPECT_EQ(x(1), b(1));
                EXPECT_EQ(x(2), b(2));
            }
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(SolvePolicy, LateRetryUsesOriginalAliasedInputs) {
    // The first column fits the bounded pass. The second has a
    // representable result beyond that pass's working range.
    constexpr double t = 0x1p-300;
    const Matrix<double> a{{2, 1, 0, 1}};
    Matrix<double> b{{5, 3 * t, 1, t}};
    const auto [x, ok] = md::linalg::solve(md::exec::balanced, a, b, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0, 0), 2.);
    EXPECT_EQ(x(1, 0), 1.);
    EXPECT_EQ(x(0, 1), t);
    EXPECT_EQ(x(1, 1), t);

    Matrix<double> m{{2, 1, 0, 0x1p300}};
    const auto [inv, valid] = md::linalg::inv(m, m);
    ASSERT_TRUE(valid);
    EXPECT_EQ(inv(0, 0), .5);
    EXPECT_EQ(inv(1, 0), 0.);
    EXPECT_EQ(inv(0, 1), -.5 * t);
    EXPECT_EQ(inv(1, 1), t);
}

TEST(SolvePolicy, PivotedCancellationPreservesEveryComponent) {
    // Two equal columns in the leading block cancel. Elimination may
    // replace their exact difference by a tiny nonzero entry in U.
    using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    using V = md::tensor<double, md::extents<std::size_t, 4>>;
    const M base{{11. / 16, 0, 11. / 16, 0, 15. / 16, 1, 15. / 16, -0x1p-29, 0,
                  0, 1, 0, 0, 0, -0x1p-28, 1}};
    for (double d : {1., 0x1p-57, 0x1p12}) {
        // x[0] + x[2] = 0, x[2] = 1/d, x[3] = x[2]*2^-28
        // and x[1] = x[3]*2^-29. The RHS is exactly e_2.
        const V expected{{-1 / d, 0x1p-57 / d, 1 / d, 0x1p-28 / d}};
        std::array<int, 4> rows{0, 1, 2, 3}, cols = rows;
        do {
            do {
                M a{}, rhs{};
                V b{};
                int column = 0;
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j)
                        a(i, j) = d * base(rows[i], cols[j]);
                    if (rows[i] == 2)
                        column = i;
                    rhs(i, i) = 1;
                }
                b(column) = 1;
                // A FAST success must still recover the small component.
                // Permutations can change lost low bits into exact zeros.
                const auto [xf, accepted] =
                    md::linalg::solve(md::exec::fast, a, b);
                const auto [x, ok] = md::linalg::solve(a, b);
                const auto [y, solved] = md::linalg::solve(a, rhs, rhs);
                const auto [inv, valid] = md::linalg::inv(a);
                ASSERT_TRUE(ok && solved && valid);
                for (int j = 0; j < 4; ++j) {
                    const double target = expected(cols[j]);
                    if (accepted) {
                        EXPECT_NEAR(xf(j) / target, 1., 1e-6);
                    }
                    EXPECT_NEAR(x(j) / target, 1., 1e-13);
                    EXPECT_NEAR(y(j, column) / target, 1., 1e-13);
                    EXPECT_NEAR(inv(j, column) / target, 1., 1e-13);
                }
            } while (std::next_permutation(cols.begin(), cols.end()));
        } while (std::next_permutation(rows.begin(), rows.end()));
    }
}

TEST(SolvePolicy, IndependentEquationsAndStructuralZerosNeedNoRetry) {
    const auto check = []<typename T> {
        using M = md::tensor<T, md::extents<std::size_t, 4, 4>>;
        for (T coupling : {T{0}, T{.5}}) {
            const M a{{2, coupling, 0, 0, coupling, 2, 0, 0, 0, 0, 2, coupling,
                       0, 0, coupling, 2}};
            M x{};
            const auto identity = [](auto i, auto j) { return i == j; };
            ASSERT_TRUE((md::linalg::detail::bounded_solve_columns<T, 4, true>(
                a.to_mdspan(), x.to_mdspan(), identity)));
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    if (i / 2 != j / 2) {
                        EXPECT_EQ(x(i, j), T{0});
                    }
                    EXPECT_NEAR(2 * x(i, j) + coupling * x(i ^ 1, j), T(i == j),
                                4 * std::numeric_limits<T>::epsilon());
                }
            }
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(SolvePolicy, CoupledQuotientsPreserveTheirDifference) {
    // x3=x4=1/h. Each of x0=1/(d * h), x1=x0-1/d needs rounding.
    // Subtracting them separately, or their rounded residuals, can lose
    // the entire x2=x1-x0. The exact value is independent of h.
    using M = md::tensor<double, md::extents<std::size_t, 5, 5>>;
    using V = md::tensor<double, md::extents<std::size_t, 5>>;
    for (double h : {0x1p-57, 0x1p-100, 0x1p-110, 0x1p-300}) {
        for (double d : {3., 5., -3., -5.}) {
            const M a{{d * h, 0, 0, -h, 0, 0, d * h, 0, -h, h * h,
                       h, -h, h, 0, 0, 0, 0, 0, h, 0, 0, 0, 0, -h, h}};
            for (int r = 0; r < 5; ++r) {
                for (int c = 0; c < 5; ++c) {
                    M p{}, rhs{};
                    V b{};
                    for (int i = 0; i < 5; ++i) {
                        rhs(i, i) = 1;
                        for (int j = 0; j < 5; ++j)
                            p((i + r) % 5, (j + c) % 5) = a(i, j);
                    }
                    const int k = (2 + c) % 5, l = (3 + r) % 5;
                    b(l) = 1;
                    auto run = [&](auto policy) {
                        const auto [x, ok] = md::linalg::solve(policy, p, b);
                        const auto [v, valid] = md::linalg::inv(policy, p);
                        ASSERT_TRUE(ok && valid);
                        EXPECT_NEAR(x(k), -1. / d, 1.e-14);
                        EXPECT_NEAR(v(k, l), -1. / d, 1.e-14);
                    };
                    run(md::exec::balanced);
                    run(md::exec::accurate);
                    const auto [x, ok] = md::linalg::solve(p, rhs, rhs);
                    ASSERT_TRUE(ok);
                    EXPECT_NEAR(x(k, l), -1. / d, 1.e-14);
                }
            }
        }
    }
}

TEST(SolvePolicy, CoupledTailAcrossLongChains) {
    // x3=h^-(n-4), xj=h*x(j-1) for j>3, so the last entry is 1.
    // The first three equations must give x2=-1/3 regardless of n.
    for (int n : {7, 14, 60}) {
        const double h = n == 7 ? 0x1p-37 : n == 14 ? 0x1p-11 : .25;
        md::tensor<double, md::dims<2>> a(n, n);
        md::tensor<double, md::dims<1>> b(n);
        a(0, 0) = a(1, 1) = 3;
        a(0, 3) = a(1, 3) = a(2, 1) = -1;
        a(2, 0) = a(2, 2) = a(3, 3) = a(1, n - 1) = 1;
        b(3) = 1;
        for (int j = 4; j < n; ++j) {
            a(j, j - 1) = -h;
            a(j, j) = 1;
            b(3) /= h;
        }
        const auto run = [&](auto policy) {
            const auto [x, ok] = md::linalg::solve(policy, a, b);
            ASSERT_TRUE(ok);
            EXPECT_NEAR(x(2), -1. / 3, 1.e-14);
        };
        run(md::exec::balanced);
        run(md::exec::accurate);
    }
}

TEST(SolvePolicy, RangeCheckPrecedesRoundingAtBothEndpoints) {
    const auto check = []<class T>(T quarter) {
        const Matrix<T> a{{1, -1, 0, 1}};
        const T max = std::numeric_limits<T>::max();
        for (T sign : {T{1}, T{-1}}) {
            for (T delta : {-quarter, T{0}, quarter, 2 * quarter}) {
                const Vector<T> b{{sign * max, sign * delta}};
                auto run = [&](auto policy) {
                    const auto [x, ok] = md::linalg::solve(policy, a, b);
                    ASSERT_EQ(bool(ok), delta <= 0);
                    if (ok) {
                        EXPECT_EQ(x(0), sign * max);
                    }
                };
                run(md::exec::balanced);
                run(md::exec::accurate);
            }
        }
    };
    check(0x1p102f);
    check(0x1p969);

    // The first solution component is max - delta / c. Changing
    // only c can make the LU trial round either side of max.
    const double max = std::numeric_limits<double>::max();
    constexpr std::array<double, 2> pairs[] = {
        {1., 3.}, {3., 3.}, {5., 3.}, {1., 18.}};
    for (auto [c, d] : pairs) {
        const Matrix<double> m{{2, d, c, d * c}};
        for (double delta : {-1., 0., 1., 0x1p966}) {
            const Vector<double> b{{max, delta}};
            const auto run = [&](auto policy) {
                const auto [x, ok] = md::linalg::solve(policy, m, b);
                ASSERT_EQ(bool(ok), delta >= 0);
                if (ok) {
                    EXPECT_EQ(x(0), max);
                }
            };
            run(md::exec::balanced);
            run(md::exec::accurate);
        }
    }

    // The carry in the first equation has size 2^-1720. Even a
    // correctly rounded double residual alone cannot reveal its sign.
    const Matrix<double> a{{0x1p-700, -0x1p-700, 0, 1}};
    for (double delta : {-0x1p-1020, 0x1p-1020}) {
        const Vector<double> b{{max * 0x1p-700, delta}};
        EXPECT_EQ(bool(md::linalg::solve(a, b).second), delta < 0);
        EXPECT_EQ(bool(md::linalg::solve(md::exec::accurate, a, b).second),
                  delta < 0);
    }
}

TEST(SolvePolicy, SmallComponentRecoversAcrossManyExponentRanges) {
    // First two equations couple x0, x1+x2 and x3. A scaled unit RHS
    // fixes x2 and hence x0. Solving the remaining two equations gives
    // x3 = -(26/365)*2^-590 even when x1+x2 rounds to zero.
    using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    using V = md::tensor<double, md::extents<std::size_t, 4>>;
    constexpr double s = 0x1p-300, t = 0x1p-745;
    const M a{{.25 * t, .4375 * s, .4375 * s, -.5625 * s, -1.125 * t,
               -1.5625 * s, -1.5625 * s, -1.25 * s, s, 0, -t, 0, 0, 0, s, 0}};
    const V b{{0, 0, 0, 1}};
    const auto [x, ok] = md::linalg::solve(a, b);
    const auto [inv, valid] = md::linalg::inv(a);
    ASSERT_TRUE(ok && valid);
    constexpr double expected = -(26. / 365) * 0x1p-590;
    EXPECT_NEAR(x(3) / expected, 1., 1e-12);
    EXPECT_NEAR(inv(3, 3) / expected, 1., 1e-12);
}

TEST(SolvePolicy, DenseColumnsUseOriginalInputsWithAliasedDestinations) {
    // (I + J)^-1 = I - J/5 for the 4x4 all-ones matrix J.
    using M = md::tensor<double, md::extents<std::size_t, 4, 4>>;
    M a{}, b{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            a(i, j) = 1 + (i == j);
            b(i, j) = i == j;
        }
    const auto [x, ok] = md::linalg::solve(a, b, b);
    const auto [inv, valid] = md::linalg::inv(a, a);
    ASSERT_TRUE(ok && valid);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const double expected = (i == j) - .2;
            EXPECT_NEAR(x(i, j), expected, 1e-14);
            EXPECT_NEAR(inv(i, j), expected, 1e-14);
        }
}
} // namespace
