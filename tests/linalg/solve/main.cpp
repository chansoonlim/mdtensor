/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/property.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/matvec.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 5}};
    const auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    const auto [x, valid] = md::linalg::solve(a, b);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{-1, 1}};
    EXPECT_MD_ALLCLOSE(x, expected);

    EXPECT_MD_ALLCLOSE(md::linalg::matvec(a, x), b);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 5}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto x = std::get<0>(md::linalg::solve(a, b));

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{-1, 1}};
    STATIC_ASSERT_MD_ALLCLOSE(x, expected);

    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matvec(a, x), b);
}

namespace {

template <typename T, std::size_t... N>
using Fixed = md::tensor<T, md::extents<std::size_t, N...>>;

TEST(Solve, LongDoubleStaticSystem) {
    // Float-only screening must not narrow a wider calculation type.
    constexpr Fixed<long double, 2, 2> a{{1, 1, 1, 2}};
    constexpr Fixed<long double, 2> b{{3, 5}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(std::same_as<typename decltype(result.first)::value_type,
                               long double>);
    static_assert(result.second && result.first(0) == 1 &&
                  result.first(1) == 2);
}

TEST(Solve, FloatRetryPreservesStaticWorkspace) {
    using md::linalg::detail::float_solve_retry;
    using md::linalg::detail::solve_workspace_extents;
    using Matrix = md::mdspan<const float, md::dims<2>>;
    using Vector = md::mdspan<float, md::dims<1>>;
    using KnownRows =
        md::mdspan<const float, md::extents<std::size_t, 5, md::dyn>>;
    using KnownCols =
        md::mdspan<const float, md::extents<std::size_t, md::dyn, 63>>;
    using Output = md::mdspan<float, md::extents<std::size_t, 65>>;
    static_assert(float_solve_retry<md::dyn, Matrix, Vector>::partition_slots ==
                  128);
    static_assert(float_solve_retry<4, Matrix, Vector>::partition_slots == 1);
    static_assert(
        float_solve_retry<md::dyn, KnownRows, Vector>::partition_slots == 10);
    static_assert(
        float_solve_retry<md::dyn, KnownCols, Vector>::partition_slots == 126);
    static_assert(float_solve_retry<64, Matrix, Vector>::partition_slots ==
                  128);
    static_assert(float_solve_retry<md::dyn, Matrix, Output>::partition_slots ==
                  1);

    // With 16-byte long double and 64-bit indices, reserving 128 unused
    // indices would push even an ordinary 80x80 solve over the 64 KiB cap.
    using A = md::mdspan<const float, md::extents<std::size_t, 80, 80>>;
    using Retry = float_solve_retry<md::dyn, A, Vector>;
    constexpr auto reserved = sizeof(std::optional<Retry>);
    using Shape = decltype(solve_workspace_extents<double, md::dyn, reserved>(
        std::declval<A>(), std::declval<Vector>()));
    static_assert(sizeof(long double) > 16 || sizeof(double) > 8 ||
                  sizeof(std::size_t) > 8 || Shape::rank_dynamic() == 0);
}

TEST(Solve, LargeFiniteIntermediates) {
    // NumPy 2.3.5, float32 operands, vector and matrix right-hand sides.
    constexpr float big = 2.e38f;
    constexpr Fixed<float, 2, 2> a{{1, 1, -1, 1}};
    constexpr Fixed<float, 2> b{{big, big}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(
        std::is_same_v<typename decltype(result.first)::value_type, float>);
    static_assert(result.second && result.first(0) == 0 &&
                  result.first(1) == big);

    const Fixed<float, 2, 2> scaled{{big, big, -big, big}};
    const auto [x, valid] = md::linalg::solve(scaled, b);
    ASSERT_TRUE(valid);
    EXPECT_MD_EQ(x, (Fixed<float, 2>{{0, 1}}));

    Fixed<float, 2, 2> rhs{{1, big, 1, big}};
    const auto [view, ok] = md::linalg::solve(a, rhs, rhs);
    ASSERT_TRUE(ok);
    EXPECT_EQ(view.data_handle(), rhs.data());
    EXPECT_MD_EQ(rhs, (Fixed<float, 2, 2>{{0, 0, 1, big}}));
}

TEST(Solve, FloatEndpointSurvivesCancellation) {
    // NumPy 2.3.5, float32. The RHS is exactly a multiple of column 1.
    // Substitution can leave nonzero components around 1e22 in the other
    // two positions, even when the largest component rounds correctly.
    constexpr float top = std::numeric_limits<float>::max();
    constexpr Fixed<float, 3, 3> a{
        {.75f, .25f, .25f, -1.25f, 0, .75f, -.25f, .5f, -.5f}};
    constexpr Fixed<float, 3> b{{top / 4, 0, top / 2}};
    constexpr auto r = md::linalg::solve(a, b);
    static_assert(r.second && r.first(0) == 0 && r.first(1) == top &&
                  r.first(2) == 0);

    for (float v : {top, std::nextafter(top, 0.f)}) {
        Fixed<float, 3, 2> rhs{{v / 4, -v / 4, 0, 0, v / 2, -v / 2}};
        const auto [view, ok] = md::linalg::solve(a, rhs, rhs);
        ASSERT_TRUE(ok);
        EXPECT_EQ(view.data_handle(), rhs.data());
        EXPECT_MD_EQ(rhs, (Fixed<float, 3, 2>{{0, 0, v, -v, 0, 0}}));
    }

    // A genuine small component can share a row with a cancelled one.
    const Fixed<float, 3, 3> coupled{{.25f, -.75f, 0, -.25f, -1, 0, 0, 1, 1}};
    const Fixed<float, 3> rhs{{top / 4, -top / 4, 1}};
    const auto [x, valid] = md::linalg::solve(coupled, rhs);
    ASSERT_TRUE(valid);
    EXPECT_MD_EQ(x, (Fixed<float, 3>{{top, 0, 1}}));

    // x2 needs rounding, whether independent or dependent on x1.
    // Neither equation for x0 and x1 depends on x2.
    for (const float link : {0.f, 1.f}) {
        const Fixed<float, 3, 3> block{
            {.25f, -.75f, 0, -.25f, -1, 0, 0, link, 3}};
        const auto [y, success] = md::linalg::solve(block, rhs);
        ASSERT_TRUE(success);
        EXPECT_MD_EQ(y, (Fixed<float, 3>{{top, 0, 1.f / 3}}));
    }
}

TEST(Solve, FloatEndpointRequiresAnExactCertificate) {
    // NumPy 2.3.5, float32. The first solution is [top/2, -top].
    // Batch 1 needs top*(1+2^-29), less than half an ulp beyond top.
    // In batch 2, rounding x1 to top/2 hides the overflow of x0 in row 0.
    // The validity mask rejects both unrepresentable solutions even if
    // narrowing a wider solution would round it back to a finite value.
    constexpr float top = std::numeric_limits<float>::max();
    const Fixed<float, 3, 2, 2> a{{.5f, .25f, -.9375f, -.96875f, .5f, -0x1p-30f,
                                   0, 1, .25f, .5f, 0, .75f}};
    const Fixed<float, 3, 2, 1> b{
        {0, top / 2, top / 2, top, top / 2, 0x1.7ffffep126f}};
    const auto [x, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid(0));
    EXPECT_EQ(x(0, 0, 0), top / 2);
    EXPECT_EQ(x(0, 1, 0), -top);
    EXPECT_FALSE(valid(1));
    EXPECT_FALSE(valid(2));
}

TEST(Solve, RoundedColumnKeepsExactZeroComponents) {
    // b is proportional to column 0. Its quotient needs rounding to
    // binary32, but the two other components are exactly zero.
    constexpr float h = 0x1p126f;
    constexpr float rounded = static_cast<float>(0x1p129 / 3.);
    constexpr float coeff[] = {.125f, .25f,  .375f, .5f,  .625f,
                               .75f,  .875f, 1,     1.5f, 2};
    for (float c : {.375f, .75f}) {
        const float b = c == .375f ? h : 2 * h;
        const Fixed<float, 3> rhs{{b, b, b}};
        for (float u : coeff) {
            for (float v : coeff) {
                for (float w : coeff) {
                    const Fixed<float, 3, 3> a{{c, u, 0, c, -v, 0, c, 0, w}};
                    const auto [x, ok] = md::linalg::solve(a, rhs);
                    ASSERT_TRUE(ok);
                    EXPECT_EQ(x(0), rounded);
                    EXPECT_EQ(x(1), 0);
                    EXPECT_EQ(x(2), 0);
                }
            }
        }
    }

    constexpr float half = std::numeric_limits<float>::max() / 2;
    constexpr Fixed<float, 3, 3> a{
        {.75f, .25f, .25f, -1.25f, 0, .75f, -.25f, .5f, -.5f}};
    constexpr Fixed<float, 3> b{{half / 4, 0, half / 2}};
    constexpr auto v = md::linalg::solve(a, b);
    static_assert(v.second && v.first(0) == 0 && v.first(1) == half &&
                  v.first(2) == 0);
}

TEST(Solve, MixedScalesPreserveSmallComponents) {
    // The first two equations determine x0 = 2^129 / 3 and x1 = 0.
    // The rounding error in x0 cannot change x2 = 1.
    constexpr float h = 0x1p126f;
    constexpr float rounded = static_cast<float>(0x1p129 / 3.);
    constexpr Fixed<float, 3, 3> a{{.375f, .5f, 0, .375f, -.375f, 0, 0, 1, 1}};
    constexpr Fixed<float, 3> b{{h, h, 1}};
    constexpr auto v = md::linalg::solve(a, b);
    static_assert(v.second && v.first(0) == rounded && v.first(1) == 0 &&
                  v.first(2) == 1);

    Fixed<float, 3, 2> rhs{{h, -h, h, -h, 1, -1}};
    const auto [out, valid] = md::linalg::solve(a, rhs, rhs);
    ASSERT_TRUE(valid);
    EXPECT_EQ(out.data_handle(), rhs.data());
    EXPECT_MD_EQ(rhs, (Fixed<float, 3, 2>{{rounded, -rounded, 0, 0, 1, -1}}));

    // b equals 2^60 times column 0 minus column 2. In the homogeneous
    // third equation the relative residual alone can stay at 1 even as
    // both components converge rapidly to zero.
    constexpr double k = 0x1p60;
    const Fixed<double, 4, 4> m{
        {0, 1, 5, -3, -4, -3, 0, 3, 0, 3, 0, -4, -3, 5, 0, 2}};
    const Fixed<double, 4> d{{-5, -4 * k, 0, -3 * k}};
    const auto [x, ok] = md::linalg::solve(m, d);
    ASSERT_TRUE(ok);
    EXPECT_MD_EQ(x, (Fixed<double, 4>{{k, 0, -1, 0}}));
}

TEST(Solve, MixedScalesInIndependentBlocks) {
    // NumPy 2.3.5, float32. Subtracting the first two equations gives
    // 7*x1 = 0. Rounding x0 = h/3 must never affect x2 = 1. Add a dense
    // independent block both within and beyond the small-system limit.
    constexpr float h = 0x1p90f;
    for (int m : {4, 5}) {
        const int n = m + 3;
        for (int k : {0, m}) {
            std::array<float, 8 * 8> data{};
            std::array<float, 8 * 2> values{};
            md::mdspan<float, md::dims<2>> a(data.data(), n, n);
            md::mdspan<float, md::dims<2>> b(values.data(), n, 2);
            a(k, k) = a(k + 1, k) = 3;
            a(k, k + 1) = 4;
            a(k + 1, k + 1) = -3;
            a(k + 2, k + 1) = a(k + 2, k + 2) = 1;
            b(k, 0) = b(k + 1, 0) = h;
            b(k + 2, 0) = 1;
            b(k, 1) = b(k + 1, 1) = -h;
            b(k + 2, 1) = -1;
            const int r = k == 0 ? 3 : 0;
            for (int i = r; i < r + m; ++i) {
                for (int j = r; j < r + m; ++j)
                    a(i, j) = 1 + (i == j);
                b(i, 1) = m + 1;
            }
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            for (int c : {0, 1}) {
                EXPECT_EQ(x(k, c), (c ? -h : h) / 3);
                EXPECT_EQ(x(k + 1, c), 0);
                EXPECT_EQ(x(k + 2, c), c ? -1 : 1);
                for (int i = r; i < r + m; ++i)
                    EXPECT_EQ(x(i, c), c);
            }
            // Rank validation still applies to the entire matrix.
            a(r, r) = a(r + 1, r) = 1;
            a(r, r + 1) = a(r + 1, r + 1) = 1;
            EXPECT_FALSE(md::linalg::solve(a, b).second);
        }
    }
}

TEST(Solve, MixedScalesInCoupledFourByFour) {
    // The last equation extends the 3x3 chain by x2+x3=2. NumPy 2.3.5
    // also loses the small components for some permutations, so use the
    // analytic solution for every independent row and column ordering.
    constexpr float h = 0x1p90f;
    constexpr Fixed<float, 4, 4> a{
        {3, 4, 0, 0, 3, -3, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1}};
    constexpr Fixed<float, 4> b{{h, h, 1, 2}}, expected{{h / 3, 0, 1, 1}};
    std::array<int, 4> p{0, 1, 2, 3}, q = p;
    do {
        do {
            Fixed<float, 4, 4> m{};
            Fixed<float, 4> rhs{};
            for (int i = 0; i < 4; ++i) {
                rhs(i) = b(p[i]);
                for (int j = 0; j < 4; ++j)
                    m(i, j) = a(p[i], q[j]);
            }
            const auto [x, ok] = md::linalg::solve(m, rhs);
            ASSERT_TRUE(ok);
            for (int j = 0; j < 4; ++j)
                ASSERT_EQ(x(j), expected(q[j]));
        } while (std::next_permutation(q.begin(), q.end()));
    } while (std::next_permutation(p.begin(), p.end()));
}

TEST(Solve, MixedScalesInLongSingletonChains) {
    // Extra singleton columns extend the same system without changing
    // the exact x1 = 0 used by the tail, which gives x2 = x3 = ... = 1.
    constexpr float h = 0x1p90f;
    for (int n : {5, 8, 16}) {
        std::array<float, 16 * 16> data{};
        std::array<float, 16> values{};
        md::mdspan<float, md::dims<2>> a(data.data(), n, n);
        md::mdspan<float, md::dims<1>> b(values.data(), n);
        a(0, 0) = a(1, 0) = 3;
        a(0, 1) = 4;
        a(1, 1) = -3;
        b(0) = b(1) = h;
        for (int i = 2; i < n; ++i) {
            a(i, i - 1) = a(i, i) = 1;
            b(i) = i == 2 ? 1 : 2;
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0), h / 3);
        EXPECT_EQ(x(1), 0);
        for (int i = 2; i < n; ++i)
            EXPECT_EQ(x(i), 1);
    }
}

TEST(Solve, UniformRhsScaleCanStillLoseComponents) {
    // b = H*(col0 + col3)/3. All nonzero entries of b have the same
    // magnitude, yet rounding both quotients can pollute the exact zeros.
    constexpr float h = 0x1p90f;
    constexpr Fixed<float, 4, 4> a{
        {0, -3, 0, 6, -3, -4, 4, -3, 0, -4, 4, 0, 6, -4, -1, -12}};
    constexpr Fixed<float, 4> b{{2 * h, -2 * h, 0, -2 * h}};
    constexpr auto r = md::linalg::solve(a, b);
    static_assert(r.second && r.first(0) == h / 3 && r.first(1) == 0 &&
                  r.first(2) == 0 && r.first(3) == h / 3);
}

TEST(Solve, FourByFourComparesBeforeRounding) {
    // The last three diagonal coefficients have full significands. The
    // tiny perturbation in x0 cannot survive a rounded product of three
    // factors. Test both sides of an endpoint and of a rounding midpoint.
    constexpr float top = std::numeric_limits<float>::max();
    constexpr float d = 0x1.fffffep0f;
    for (float delta : {-0x1p-90f, 0.f, 0x1p-90f}) {
        Fixed<float, 4, 4> a{
            {.5f, delta, 0, 0, 0, d, -1, 0, 0, 0, d, -1, 0, 0, 0, d}};
        const Fixed<float, 4> b{{top / 2, 0, 0, d}};
        const auto [x, valid] = md::linalg::solve(a, b);
        ASSERT_EQ(bool(valid), delta >= 0);
        if (valid) {
            EXPECT_EQ(x(0), top);
        }

        // x1=x2=1 and x3=0, so x0 = 1 + 2^-24 - delta.
        a(0, 0) = 1;
        a(0, 1) = -0x1p-24f;
        a(0, 2) = delta;
        const Fixed<float, 4> rhs{{1, d - 1, d, 0}};
        const auto [y, ok] = md::linalg::solve(a, rhs);
        ASSERT_TRUE(ok);
        EXPECT_EQ(y(0), delta < 0 ? 0x1.000002p0f : 1.f);
    }
}

TEST(Solve, DependentRowsDoNotChangeFloatRange) {
    // x0=r/3 and x1=0. With r=1 the third equation gives
    // x2=top-2*link/3. NumPy 2.3.5 rounds both sides of the boundary
    // to top. Only the true excess must fail, even with x3,x4 attached.
    constexpr float top = std::numeric_limits<float>::max(), h = 0x1p90f;
    std::array<int, 5> rows{0, 1, 2, 3, 4}, cols{4, 3, 2, 1, 0};
    do {
        for (float link : {-1.f, 0.f, 1.f, 3.f}) {
            // With r=h and link=3 the third row cancels exactly, although
            // x0 cannot be represented. Then x2=0 and x3=x4=1.
            const bool cancel = link == 3;
            const float r = cancel ? h : 1, d = cancel ? 1 : .5f;
            const float a[5][5] = {{3, 4, 0, 0, 0},
                                   {3, -3, 0, 0, 0},
                                   {link, 0, d, 0, 0},
                                   {0, 0, d, 1, 0},
                                   {0, 0, 0, d, 1}};
            const float b[5] = {r, r, cancel ? h : top / 2, cancel ? 1.f : 0.f,
                                cancel ? 2.f : 0.f};
            const float ref[5] = {r / 3, 0, cancel ? 0.f : top,
                                  cancel ? 1.f : -top / 2,
                                  cancel ? 1.f : top / 4};
            Fixed<float, 5, 5> m{};
            Fixed<float, 5> rhs{};
            for (int i = 0; i < 5; ++i) {
                rhs(i) = b[rows[i]];
                for (int j = 0; j < 5; ++j)
                    m(i, j) = a[rows[i]][cols[j]];
            }
            const auto [x, ok] = md::linalg::solve(m, rhs);
            ASSERT_EQ(bool(ok), link >= 0);
            if (ok) {
                for (int j = 0; j < 5; ++j)
                    ASSERT_EQ(x(j), ref[cols[j]]);
            }
        }
        std::rotate(cols.begin(), cols.begin() + 1, cols.end());
    } while (std::next_permutation(rows.begin(), rows.end()));
}

TEST(Solve, FloatDependentRowsCarryUnroundedQuotients) {
    // Two more rows propagate x0 = 1/3 to x3 = 1/12. The last equation
    // needs x4 = top - link/6, outside the range only for a negative link.
    constexpr float top = std::numeric_limits<float>::max();
    for (float link : {-1.f, 0.f, 1.f}) {
        const Fixed<float, 5, 5> a{{3, 4,    0, 0, 0, 3,    -3, 0, 0,
                                    0, -.5f, 0, 1, 0, 0,    0,  0, -.5f,
                                    1, 0,    0, 0, 0, link, .5f}};
        const Fixed<float, 5> b{{1, 1, 0, 0, top / 2}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_EQ(bool(ok), link >= 0);
        if (ok) {
            EXPECT_EQ(x(3), 1.f / 12);
            EXPECT_EQ(x(4), top);
        }
    }

    // Non-binary divisions in the tail and a separate dense component
    // must not change the range decision for x4 = top - link/(3*p).
    for (int p : {3, 5}) {
        for (float link : {-1.f, 1.f}) {
            std::array<float, 100> matrix{};
            std::array<float, 10> values{};
            md::mdspan<float, md::dims<2>> a(matrix.data(), 10, 10);
            md::mdspan<float, md::dims<1>> b(values.data(), 10);
            a(0, 0) = a(1, 0) = 3;
            a(0, 1) = 4;
            a(1, 1) = -3;
            b(0) = b(1) = 1;
            a(2, 0) = -1;
            a(2, 2) = p;
            a(3, 2) = -.5f;
            a(3, 3) = 1;
            a(4, 3) = link;
            a(4, 4) = .5f;
            b(4) = top / 2;
            for (int i = 5; i < 10; ++i) {
                for (int j = 5; j < 10; ++j)
                    a(i, j) = 1 + (i == j);
            }
            const auto [x, valid] = md::linalg::solve(a, b);
            ASSERT_EQ(bool(valid), link > 0);
            if (valid) {
                EXPECT_EQ(x(4), top);
                EXPECT_EQ(x(3), 1.f / (6 * p));
            }
        }
    }

    // The common denominator contains 11^8. Its product with top
    // already needs two binary64 terms before adding the small excess.
    for (float link : {-1.f, 1.f}) {
        std::array<float, 121> matrix{};
        std::array<float, 11> values{};
        md::mdspan<float, md::dims<2>> a(matrix.data(), 11, 11);
        md::mdspan<float, md::dims<1>> b(values.data(), 11);
        a(0, 0) = a(1, 0) = 3;
        a(0, 1) = 4;
        a(1, 1) = -3;
        b(0) = b(1) = 1;
        for (int i = 2; i < 10; ++i) {
            a(i, i) = 11;
            a(i, i == 2 ? 0 : i - 1) = -1;
        }
        a(10, 9) = link;
        a(10, 10) = .5f;
        b(10) = top / 2;
        const auto [x, valid] = md::linalg::solve(a, b);
        ASSERT_EQ(bool(valid), link > 0);
        if (valid) {
            EXPECT_EQ(x(10), top);
        }
    }

    // Two independent consumers of x0 both cancel before their sum is
    // used. Verify the same property for opposite, overlapping RHS columns.
    constexpr float h = 0x1p90f;
    const Fixed<float, 5, 5> a{{3, 4, 0, 0, 0, 3, -3, 0, 0, 0, 3, 0, 1,
                                0, 0, 3, 0, 0, 1, 0,  0, 0, 1, 1, 1}};
    Fixed<float, 5, 2> b{{h, -h, h, -h, h, -h, h, -h, 1, -1}};
    const auto [out, ok] = md::linalg::solve(a, b, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(out.data_handle(), b.data());
    EXPECT_MD_EQ(
        b, (Fixed<float, 5, 2>{{h / 3, -h / 3, 0, 0, 0, 0, 0, 0, 1, -1}}));
}

TEST(Solve, CancellationToZeroStillChecksSmallFloatSystem) {
    // x0 = H*(1-c)^3 = -1 for all these binary32 inputs. A double LU
    // can return zero, and NumPy 2.3.5 also depends on the ordering.
    for (int k : {17, 18, 20, 23}) {
        const float c = 1 + std::ldexp(1.f, -k), h = std::ldexp(1.f, 3 * k);
        const Fixed<float, 4, 4> a{
            {1, c, 0, 0, 0, 1, c, 0, 0, 0, 1, c, 0, 0, 0, 1}};
        const Fixed<float, 4> b{{h, 3 * h, 3 * h, h}};
        std::array<int, 4> p{0, 1, 2, 3}, q = p;
        do {
            do {
                Fixed<float, 4, 4> m{};
                Fixed<float, 4> rhs{};
                for (int i = 0; i < 4; ++i) {
                    rhs(i) = b(p[i]);
                    for (int j = 0; j < 4; ++j)
                        m(i, j) = a(p[i], q[j]);
                }
                const auto [x, ok] = md::linalg::solve(m, rhs);
                ASSERT_TRUE(ok);
                const auto zero = std::find(q.begin(), q.end(), 0);
                ASSERT_EQ(x(zero - q.begin()), -1);
            } while (std::next_permutation(q.begin(), q.end()));
        } while (std::next_permutation(p.begin(), p.end()));
    }
}

TEST(Solve, FloatEndpointIsIndependentOfEquationAndVariableOrder) {
    // Eliminating x1 - x2 from the first two rows gives x0 = top.
    // A rounded c/3 cannot certify all rows exactly. The range decision
    // for x0 must still be independent of the ordering of the system.
    constexpr float top = std::numeric_limits<float>::max();
    constexpr Fixed<float, 3, 3> a{{.25f, -.75f, .75f, -.25f, -1, 1, 0, 1, 2}};
    for (float c : {1.f, 3.f}) {
        const Fixed<float, 3> b{{top / 4, -top / 4, c}};
        const Fixed<float, 3> ref{{top, c / 3, c / 3}};
        std::array<int, 3> p{0, 1, 2}, q{0, 1, 2};
        do {
            do {
                Fixed<float, 3, 3> m{};
                Fixed<float, 3> rhs{};
                for (int i = 0; i < 3; ++i) {
                    rhs(i) = b(p[i]);
                    for (int j = 0; j < 3; ++j)
                        m(i, j) = a(p[i], q[j]);
                }
                const auto [x, ok] = md::linalg::solve(m, rhs);
                ASSERT_TRUE(ok);
                for (int j = 0; j < 3; ++j)
                    EXPECT_EQ(x(j), ref(q[j]));
            } while (std::next_permutation(q.begin(), q.end()));
        } while (std::next_permutation(p.begin(), p.end()));
    }
}

TEST(Solve, FloatEndpointBeyondWorkingPrecision) {
    // x0 = top * (1 + d). NumPy 2.3.5 returns top for both signs.
    // The validity flag rejects overflow before rounding to double or
    // float. An equally small change toward zero must remain valid.
    constexpr float top = std::numeric_limits<float>::max();
    for (float d : {0x1p-53f, 0x1p-54f, -0x1p-53f, -0x1p-54f}) {
        const Fixed<float, 2, 2> a{{1, -d, 0, 1}};
        const Fixed<float, 2> b{{top, top}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_EQ(bool(ok), d < 0);
        if (ok) {
            EXPECT_MD_EQ(x, b);
        }

        // Independent rows must not hide an overflow in this block.
        const Fixed<float, 4, 4> block{
            {1, -d, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
        const Fixed<float, 4> rhs{{top, top, 1, 1}};
        const auto [y, valid] = md::linalg::solve(block, rhs);
        ASSERT_EQ(bool(valid), d < 0);
        if (valid) {
            EXPECT_MD_EQ(y, rhs);
        }
    }
}

TEST(Solve, FloatEndpointInCoupledCycles) {
    // x[i]+x[i+1]=b[i] for i<4, x4+c*x0=b4, hence
    // (1+c)*x0=b0-b1+b2-b3+b4. NumPy 2.3.5 float32 rounds the first
    // component to top even for top + 1/2. Use the exact range instead.
    constexpr float top = std::numeric_limits<float>::max();
    constexpr Fixed<float, 5, 5> cycle{{1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1,
                                        1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1}};
    constexpr Fixed<float, 5> over{{top, 0, top, 0, 1}};
    static_assert(!md::linalg::solve(cycle, over).second);

    std::array<int, 5> rows{0, 1, 2, 3, 4}, cols = rows;
    do {
        Fixed<float, 5, 5> a{};
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j)
                a(rows[i], cols[j]) = cycle(i, j);
        }
        // Form delta*f directly so reassociation cannot overflow c*f.
        for (float delta : {0.f, -.5f, .5f}) {
            const float c = 1 + delta;
            a(rows[4], cols[0]) = c;
            // Scaling an equation by three must preserve the range test.
            const float scale = c == .5f ? 3.f : 1.f;
            a(rows[1], cols[1]) = a(rows[1], cols[2]) = scale;
            for (float sign : {-1.f, 1.f}) {
                const float f = sign * top;
                for (float d : {-1.f, 1.f}) {
                    // First RHS gives x0=f. The second gives
                    // x0=f-sign*d/(1+c), out of range only for d<0.
                    Fixed<float, 5, 2> b{};
                    for (int j : {0, 1}) {
                        b(rows[0], j) = b(rows[2], j) = f;
                        b(rows[4], j) = delta * f;
                    }
                    b(rows[1], 1) = scale * sign * d;
                    const auto [x, ok] = md::linalg::solve(a, b, b);
                    ASSERT_EQ(bool(ok), d > 0)
                        << "c=" << c << " sign=" << sign << " d=" << d;
                    if (!ok)
                        continue;
                    const float ref[]{f, sign / (1 + c), c * sign / (1 + c), f,
                                      -f};
                    for (int i = 0; i < 5; ++i) {
                        EXPECT_EQ(x(cols[i], 0), i == 1 || i == 2 ? 0 : ref[i]);
                        EXPECT_EQ(x(cols[i], 1), ref[i]);
                    }
                }
            }
        }
        std::rotate(cols.begin(), cols.begin() + 1, cols.end());
    } while (std::next_permutation(rows.begin(), rows.end()));
}

TEST(Solve, FloatEndpointAfterScalingTwoEquations) {
    // Scaling rows 1 and 3 by p preserves the solution, but p*p needs
    // 25 significant bits. With x4+c*x0=b4, elimination gives
    // (1+c)*x0 = 2*top - b1/p + b4 before mirroring the RHS.
    constexpr float top = std::numeric_limits<float>::max();
    constexpr float p = 1 + 0x1p-12f;
    for (int shift = 0; shift < 5; ++shift) {
        SCOPED_TRACE(shift);
        const auto row = [=](int i) { return (i + shift) % 5; };
        const auto col = [=](int j) { return (j + 2 * shift) % 5; };
        Fixed<float, 5, 5> a{};
        for (int i = 0; i < 4; ++i) {
            a(row(i), col(i)) = a(row(i), col(i + 1)) = i % 2 ? p : 1;
        }
        a(row(4), col(4)) = 1;
        const auto check = [&](float c, float b1, float b4, bool valid,
                               float x1 = 0, float x2 = 0) {
            a(row(4), col(0)) = c;
            for (float sign : {-1.f, 1.f}) {
                Fixed<float, 5> b{};
                b(row(0)) = b(row(2)) = sign * top;
                b(row(1)) = sign * b1;
                b(row(4)) = sign * b4;
                const auto [x, ok] = md::linalg::solve(a, b);
                ASSERT_EQ(bool(ok), valid)
                    << "c=" << c << " b1=" << b1 << " sign=" << sign;
                if (!ok)
                    continue;
                const float ref[]{top, x1, x2, top, -top};
                for (int i = 0; i < 5; ++i)
                    EXPECT_EQ(x(col(i)), sign * ref[i]);
            }
        };
        // x0 differs from top by 0 or ±1/2 for c=1 and 0 or ±2/5 for c=1.5.
        check(1, 0, 0, true);
        check(1, 0, 1, false);
        check(1, p, 0, true, .5f, .5f);
        check(1.5f, 0, top / 2, true);
        check(1.5f, -p, top / 2, false);
        check(1.5f, p, top / 2, true, .4f, .6f);
    }
}

TEST(Solve, FloatEndpointWithIndependentDenominators) {
    // Rows 1 and 3 have unscaled RHS values. Their reduced denominators
    // need more than 27 bits together. Two independent equations must
    // not consume the denominator budget of the coupled component.
    constexpr float f = std::numeric_limits<float>::max();
    constexpr float p = 1 + 0x1p-15f;
    constexpr Fixed<float, 7> b{{f, 1, f, -1, 0, 1, 1}};
    for (float q : {1 + 0x1p-16f, p, 1 + 0x1p-14f}) {
        Fixed<float, 7, 7> a{};
        for (int i = 0; i < 5; ++i) {
            a(i, i) = a(i, (i + 1) % 5) = i == 1 ? p : i == 3 ? q : 1.f;
        }
        a(5, 5) = 0x1.fffff6p0f;
        a(6, 6) = 0x1.fffffap0f;
        const auto [x, valid] = md::linalg::solve(a, b);
        // x0 = F + (1/q - 1/p)/2.
        ASSERT_EQ(bool(valid), p <= q);
        if (valid) {
            EXPECT_EQ(x(0), f);
            EXPECT_NEAR(x(1), (q - p) / (2. * p * q),
                        std::numeric_limits<float>::epsilon());
        }
    }
}

TEST(Solve, FloatEndpointBeforeRoundingSensitiveSystems) {
    // det(A) = (p-q)*u. Equal RHS entries give x0 = x1 = b0/u.
    // LU can err by several float ulps in either direction near max().
    constexpr float u = 0x1p-23f, p = 1 + 10 * u;
    constexpr float f = std::numeric_limits<float>::max();
    for (float q : {p + 10 * u, p + 1000 * u}) {
        const Fixed<float, 2, 2> a{{p, u - p, q, u - q}};
        for (float s : {-1.f, 1.f}) {
            const Fixed<float, 2> b{{s * (u * f), s * (u * f)}};
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            EXPECT_EQ(x(0), s * f);
            EXPECT_EQ(x(1), s * f);
            const Fixed<float, 2> over{{s * 0x1p105f, s * 0x1p105f}};
            EXPECT_FALSE(md::linalg::solve(a, over).second);
        }
    }
}

TEST(Solve, FloatBlockSkipsSingularModulus) {
    // det(A) = 2^31-1, zero modulo the first prime but nonzero over
    // the reals. The second column has an exact integer solution.
    constexpr Fixed<float, 5, 5> a{{
        64, -1, 0, 0, 0, 0,  64, -1, 0, 0, 0, 0,   64,
        -1, 0,  0, 0, 0, 64, -1, -1, 0, 0, 0, 128,
    }};
    constexpr Fixed<float, 5, 2> b{{-1, -1, 63, 63, 63, 63, 63, 63, 127, 128}};
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0, 0), -0x1p-31f);
    EXPECT_EQ(x(0, 1), 0.f);
    // x1 = 1 - 64/(2^31-1) is just below the midpoint to 1.
    // Rounding through double would turn it into a tie.
    constexpr float expected[]{0, 0x1.fffffep-1f, 1 - 0x1p-19f, 1 - 0x1p-13f,
                               1 - 0x1p-7f};
    for (int i = 1; i < 5; ++i) {
        EXPECT_EQ(x(i, 0), expected[i]);
        EXPECT_EQ(x(i, 1), 1.f);
    }
}

TEST(Solve, FloatEndpointWithZeroEliminationWeight) {
    // w = (-3,-1,0,18,15) gives w^T A = (24,0,0,0,0). Before
    // mirroring the RHS, x0 = F + (1-t)/8 and x4 = 1 - 83*(t-1)/128.
    // The three x0 values all round to F. Their range decisions differ.
    constexpr float f = std::numeric_limits<float>::max();
    constexpr Fixed<float, 5, 5> a{{
        0,  5, 2, 3,  -4, 3, -9, -3, 0, 0,  2,  -7, 1,
        -4, 0, 4, -3, 1,  3, -4, -3, 4, -1, -3, 4,
    }};
    constexpr Fixed<float, 5> endpoint{{1, -3, -3, f / 2, f}};
    constexpr auto exact = md::linalg::solve(a, endpoint);
    static_assert(exact.second && exact.first(0) == f && exact.first(4) == 1);
    constexpr int orders[][5]{
        {0, 1, 2, 3, 4}, {0, 1, 2, 4, 3}, {0, 4, 3, 1, 2}};
    for (const auto &p : orders) {
        SCOPED_TRACE(::testing::PrintToString(p));
        Fixed<float, 5, 5> m{};
        for (int i = 0; i < 5; ++i) {
            for (int j = 0; j < 5; ++j)
                m(i, j) = a(i, p[j]);
        }
        for (float s : {-1.f, 1.f}) {
            for (float t : {0.f, 1.f, 2.f}) {
                const Fixed<float, 5> b{
                    {s * t, -3 * s, -3 * s, s * (f / 2), s * f}};
                const auto [x, ok] = md::linalg::solve(m, b);
                ASSERT_EQ(bool(ok), t >= 1) << "t=" << t << " sign=" << s;
                if (!ok)
                    continue;
                const float ref[]{f, f / 2, -f / 2, -f / 2,
                                  1 - 83 * (t - 1) / 128};
                for (int j = 0; j < 5; ++j)
                    EXPECT_EQ(x(j), s * ref[p[j]]);
            }
        }
    }
}

TEST(Solve, FloatEndpointWithThreeRowDenominators) {
    // s_i*(x_i+x_{i+1})=b_i, x6+c*x0=b6. Before mirroring the RHS,
    // x0 = F + delta for delta = d*(2/p+1/q+1/r)/(1+c).
    // For d != 0 the common denominators need 54, 55, 68 or 70 bits.
    constexpr float f = std::numeric_limits<float>::max();
    const auto check = [&](float h, int z, float c) {
        SCOPED_TRACE(::testing::Message()
                     << "h=" << h << " z=" << z << " c=" << c);
        const float p = 1 + h, q = 1 + 3 * h, r = 1 + z * h;
        const float scales[]{1, p, 1, q, r, 1};
        Fixed<float, 7, 7> a{};
        for (int i = 0; i < 6; ++i)
            a(i, i) = a(i, i + 1) = scales[i];
        a(6, 6) = 1;
        a(6, 0) = c;
        const float g = c == .5f ? f / 2 : f;
        for (float s : {-1.f, 1.f}) {
            for (float d : {-1.f, 0.f, 1.f}) {
                const Fixed<float, 7> b{{s * f, -2 * s * d, s * g, -s * d,
                                         s * d, 0,
                                         c == .5f ? 0.f : s * (f / 2)}};
                const auto [x, ok] = md::linalg::solve(a, b);
                ASSERT_EQ(bool(ok), d <= 0) << "d=" << d << " sign=" << s;
                if (!ok)
                    continue;
                const auto delta = d * (2. / p + 1. / q + 1. / r) / (1 + c);
                constexpr float tol = 4 * std::numeric_limits<float>::epsilon();
                EXPECT_EQ(x(0), s * f);
                EXPECT_NEAR(x(1), -s * delta, tol);
                EXPECT_NEAR(x(2), s * (delta - 2. * d / p), tol);
                for (int i = 3; i < 7; ++i)
                    EXPECT_EQ(x(i), i % 2 ? s * g : -s * g);
            }
        }
    };
    for (float h : {0x1p-18f, 0x1p-23f}) {
        for (int z : {-5, 5}) {
            for (float c : {.5f, 1.5f})
                check(h, z, c);
        }
    }
}

TEST(Solve, GrowthWithIndependentZeroRows) {
    // H is a Hadamard matrix. Its growth and the inverse of the leading
    // pair together flag q/48, although 3H x = H q/16 is well conditioned.
    // The trailing pair is homogeneous in the first column. The zero in
    // the last column, however, comes from cancellation in a nonzero RHS.
    constexpr int m = 64, n = m + 4, k = 3;
    constexpr float h = 0x1p-16f;
    std::array<float, n * n> matrix{};
    std::array<float, n * k> values{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    md::mdspan<float, md::dims<2>> b(values.data(), n, k);
    a(0, 0) = a(0, 1) = a(1, 0) = 1;
    a(1, 1) = 1 - h;
    const auto sign = [](unsigned i, unsigned j) {
        return std::popcount(i & j) % 2 ? -1.f : 1.f;
    };
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j)
            a(i + 2, j + 2) = 3 * sign(i, j);
        for (int c = 0; c < k; ++c)
            b(i + 2, c) = ((i == 0 ? m : 0) - 2 * sign(i, c)) / 16;
    }
    a(n - 2, n - 2) = a(n - 2, n - 1) = a(n - 1, n - 2) = 1;
    a(n - 1, n - 1) = -1;
    b(n - 2, 1) = 2;
    b(n - 2, 2) = b(n - 1, 2) = 1;
    for (int c = 0; c < k; ++c)
        b(1, c) = h;
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    for (int c = 0; c < k; ++c) {
        EXPECT_EQ(x(0, c), 1);
        EXPECT_EQ(x(1, c), -1);
        for (int i = 0; i < m; ++i)
            EXPECT_EQ(x(i + 2, c), (i == c ? -1.f : 1.f) / 48);
        EXPECT_EQ(x(n - 2, c), c == 0 ? 0 : 1);
        EXPECT_EQ(x(n - 1, c), c == 1 ? 1 : 0);
    }
}

TEST(Solve, MixedCoefficientsInZeroBlock) {
    // The homogeneous pair is independent of dH x = H q (x = q/d).
    // Modular elimination of the Hadamard block would exceed the
    // constant evaluation budget.
    constexpr auto check = []<bool Pair>() {
        constexpr int m = 32, n = m + (Pair ? 4 : 3), k = 2;
        constexpr float d = 0x1.fffffep+1f * (Pair ? 16 : 1);
        Fixed<float, n, n> a{};
        Fixed<float, n, k> b{};
        for (unsigned i = 0; i < m; ++i) {
            for (unsigned j = 0; j < m; ++j) {
                const int h = std::popcount(i & j) % 2 ? -1 : 1;
                a(i, j) = d * h;
                if (j < k)
                    b(i, j) = (i == 0 ? m : 0) - 2 * h;
            }
        }
        a(m, m) = a(m + 1, m + 1) = a(m + 2, m + 2) = 1;
        a(m, m + 1) = -0x1p-24f;
        // The second RHS activates the mixed pair. Its solution is
        // exactly (1, 1). The independent tail stays zero even if its
        // inverse triggers an amplification warning in the H block.
        if constexpr (Pair) {
            a(m + 2, m + 3) = a(m + 3, m + 2) = 1;
            a(m + 3, m + 3) = 1 - 0x1p-17f;
        }
        b(m, 1) = 1 - 0x1p-24f;
        b(m + 1, 1) = 1;
        const auto [x, ok] = md::linalg::solve(a, b);
        for (int j = 0; j < k; ++j) {
            if (x(m, j) != j || x(m + 1, j) != j || x(m + 2, j) != 0)
                return false;
            if (x(n - 1, j) != 0)
                return false;
            for (int i = 0; i < m; ++i)
                if (x(i, j) != (i == j ? -1.f : 1.f) / d)
                    return false;
        }
        return ok;
    };
    static_assert(check.operator()<false>());
    static_assert(check.operator()<true>());
}

TEST(Solve, ExactFloatRowsAvoidCorrection) {
    // A rounded zero residual is not enough. The tiny product disappears
    // before the unit terms cancel even when accumulating in binary64.
    using md::linalg::detail::float_residual_if_exact;
    constexpr auto exact = [](double t) {
        return float_residual_if_exact(
            2, 1., [=](int j) { return j ? 1. : t; });
    };
    static_assert(exact(0.) == 0 && exact(.5) == -.5);
    static_assert(!exact(0x1p-298));
    volatile double tiny = 0x1p-298;
    EXPECT_FALSE(exact(tiny));

    // Lost terms may cancel exactly. Even if the main sum is zero,
    // never drop a second loss in the accumulation of the tails.
    constexpr auto check = [](double middle, double last) {
        const double terms[] = {0x1p-60, middle, last, 1.};
        return float_residual_if_exact(
            4, 1., [&](int j) { return terms[j]; });
    };
    static_assert(check(0., -0x1p-60) == 0);
    static_assert(!check(0x1p-298, -0x1p-60));
    static_assert(!check(0., -0x1p-61));
    EXPECT_EQ(check(0., -0x1p-60), 0.);
    EXPECT_FALSE(check(tiny, -0x1p-60));

    // H^T H = 64 I. One small entry per column trips the LU warning,
    // but every row of every column can be certified before refinement.
    constexpr unsigned n = 64;
    std::array<float, n * n> matrix{}, values{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    md::mdspan<float, md::dims<2>> b(values.data(), n, n);
    const auto expected = [](unsigned j, unsigned c) {
        if (j == c)
            return 0x1p-19f;
        return std::popcount(j & (j >> 1) & 0x15u) % 2 ? -1.f : 1.f;
    };
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned j = 0; j < n; ++j)
            a(i, j) = std::popcount(i & j) % 2 ? -1.f : 1.f;
        for (unsigned c = 0; c < n; ++c) {
            const auto term = [&](unsigned j) {
                return double(a(i, j)) * expected(j, c);
            };
            double sum = 0;
            for (unsigned j = 0; j < n; ++j)
                sum += term(j);
            b(i, c) = static_cast<float>(sum);
            ASSERT_EQ(float_residual_if_exact(n, b(i, c), term), 0);
        }
    }
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    for (unsigned j = 0; j < n; ++j)
        for (unsigned c = 0; c < n; ++c)
            EXPECT_EQ(x(j, c), expected(j, c));
}

TEST(Solve, MixedScalesRefineThroughZero) {
    // Exact x = (t, t/2, 1-t/2, 1-t/2, 1, 0). A correction to zero
    // can be 100% of an already tiny component. It must not cause the
    // solver to retain a much earlier iterate. F/2 and 2^127 are adjacent.
    constexpr float f = std::numeric_limits<float>::max();
    const Fixed<float, 6, 6> a{{
        0,  0,  1, -1, 1,  -4, -4, 3, -3, -2, 6, -2, 2, 1,  2, 3, -2, -3,
        -2, 10, 2, 4,  -8, 1,  -1, 2, 0,  -2, 2, -2, 3, -2, 0, 3, -3, 2,
    }};
    for (float t : {0x1p100f, f / 2, 0x1p127f, 0x1.8p127f, f}) {
        SCOPED_TRACE(t);
        const Fixed<float, 6> b{{1, 1, 3, -2, t, t / 2}};
        const auto [x, valid] = md::linalg::solve(a, b);
        ASSERT_TRUE(valid);
        EXPECT_EQ(x(0), t);
        EXPECT_EQ(x(1), t / 2);
        EXPECT_EQ(x(2), -t / 2);
        EXPECT_EQ(x(3), -t / 2);
        EXPECT_NEAR(x(4), 1.f, std::numeric_limits<float>::epsilon());
        EXPECT_NEAR(x(5), 0.f, std::numeric_limits<float>::epsilon());
    }
}

TEST(Solve, FloatGrowthPreservesSmallComponent) {
    // Elimination grows the last column by a factor of 1.8 per step.
    // Subtracting the last two equations gives (9/256) * x[17] = 9/256
    // at unit scale. A, b and x are exact in float, even when a floating
    // reference solve loses this component after a column permutation.
    constexpr int n = 19;
    std::array<float, n * n> matrix{};
    std::array<float, n> values{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    md::mdspan<float, md::dims<1>> b(values.data(), n);
    // Dividing column 17 by 2048 leaves b unchanged. The inverse
    // amplifies the growth error even though x[17] is now much larger.
    for (const auto &[scale, factor] :
         {std::pair{1.f, 1.f}, std::pair{1.f, 2048.f},
          std::pair{-0x1p-90f, 1.f}, std::pair{0x1p100f, 1.f}}) {
        const float t = scale * 0x1p23f;
        for (int target : {17, 18, 0}) {
            SCOPED_TRACE(target);
            SCOPED_TRACE(scale);
            SCOPED_TRACE(factor);
            std::array<float, n> expected{};
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n - 2; ++j)
                    a(i, j) = i == j ? 15.f / 16 : i > j ? -.75f : 0;
                a(i, 17) = i == 17 ? 1.f / 32 : i == 18 ? -1.f / 256 : 0;
                a(i, 18) = 1;
                b(i) =
                    i < 17 ? (i % 2 ? -15.f : 27.f) * t / 16 : a(i, 17) * scale;
                a(i, 17) /= factor;
                expected[i] = i % 2 ? -t : t;
            }
            expected[17] = scale * factor;
            expected[18] = .75f * t;
            for (int i = 0; i < n; ++i)
                std::swap(a(i, 17), a(i, target));
            std::swap(expected[17], expected[target]);
            const auto [x, valid] = md::linalg::solve(a, b);
            ASSERT_TRUE(valid);
            for (int i = 0; i < n; ++i)
                EXPECT_EQ(x(i), expected[i]);
        }
    }
}

TEST(Solve, FloatInverseProbeCancellation) {
    // At e = 0, A^T (0,0,0,2,2) = 1. A single probe can miss the
    // small pivot's amplification even when A and b are exact floats.
    constexpr auto check = [](float d, float e) {
        constexpr float t = 0x1p-23f;
        constexpr float u = 35.f / 32, v = 50.f / 32, w = -29.f / 16;
        Fixed<float, 5, 5> a{};
        a(0, 0) = u;
        a(1, 1) = v;
        a(2, 0) = a(2, 1) = w;
        a(2, 2) = d;
        for (int j = 0; j < 3; ++j)
            a(3, j) = a(4, j) = .25f;
        a(3, 3) = 1 + e;
        a(4, 4) = 1 - e;
        a(3, 4) = a(4, 3) = -.5f;
        const Fixed<float, 5> b{{u, -v, d * t, .125f + (t + e) / 4,
                                  .125f + (t - e) / 4}};
        const auto [x, ok] = md::linalg::solve(a, b);
        return ok && x(0) == 1 && x(1) == -1 && x(2) == t &&
               x(3) == .25f && x(4) == .25f;
    };
    static_assert(check(0x1p-17f, 0));
    static_assert(check(0x1p-15f, 0x1p-6f));

    // The same cancellation masks an entire triangular chain. Losing
    // the small component here can change its sign. All RHS entries
    // are exact, since the first m-1 components sum to zero.
    const auto chain = [](int m, float diag, float lower, float e, float t,
                          bool permute, bool nonzero_probe = false) {
        constexpr int capacity = 42;
        const int n = m + 2;
        std::array<float, capacity * capacity> matrix{};
        std::array<float, capacity> expected{}, values{};
        md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
        md::mdspan<float, md::dims<1>> b(values.data(), n);
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < i; ++j)
                a(i, j) = lower;
            a(i, i) = diag;
            a(m, i) = a(m + 1, i) = .25f;
            expected[i] = i == 0 ? 1.f : i < 3 ? -.5f : i % 2 ? 1.f : -1.f;
        }
        expected[m - 1] = t;
        expected[m] = expected[m + 1] = 1;
        a(m, m + 1) = a(m + 1, m) = -.5f;
        a(m, m) = 1 + e;
        a(m + 1, m + 1) = 1 - e;
        if (nonzero_probe) {
            // Choose the last two rows so A^T y = 1 with y[m:m+2] = 2.
            // No entry of y is small, but L still amplifies roundoff.
            constexpr float first[] = {-.25f, .5f, -1.f};
            expected[m] = expected[m + 1] = 1.f / 128;
            for (int j = 0; j < m; ++j) {
                float rem = 1;
                for (int i = j; i < m; ++i) {
                    const bool neg = i == m - 1 || i % 4 < 2;
                    const float y = i < 3 ? first[i] : (neg ? -.25f : .25f);
                    rem -= a(i, j) * y;
                }
                a(m, j) = a(m + 1, j) = rem / 4;
            }
        }
        if (permute) {
            for (int i = 0; i < n; ++i)
                std::swap(a(i, 0), a(i, 1));
            std::swap(expected[0], expected[1]);
        }
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += double(a(i, j)) * expected[j];
            b(i) = static_cast<float>(sum);
            ASSERT_EQ(double(b(i)), sum);
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n; ++i)
            EXPECT_EQ(x(i), expected[i]);
    };
    for (float t : {-0x1p-22f, 0x1p-22f}) {
        chain(40, 35.f / 32, -29.f / 32, 0, t, false);
        chain(40, 35.f / 32, -29.f / 32, 0x1p-14f, t, false);
        chain(40, 35.f / 32, -29.f / 32, 0, t, false, true);
    }
    chain(28, 73.f / 64, -59.f / 64, 7.f / 512, 0x1p-17f, true);
}

TEST(Solve, OpposingFloatColumns) {
    // A unit upper triangular chain doubles a difference at each step.
    // The equal-sign U^T probe cancels in every pair and L is identity.
    // Although d*u contains 2^-54, the two products cancel in the exact
    // RHS. Build that RHS analytically so the test is independent of FMA.
    constexpr int pairs = 34, m = 2 * pairs, n = m + 4;
    constexpr float u = 1.f + 0x1p-23f, d = u / 256;
    for (int shift : {0, 5, 23}) {
        SCOPED_TRACE(shift);
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int i) { return (i + 2 * shift) % n; };
        std::array<float, n * n> matrix{};
        std::array<float, n> values{}, expected{};
        md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
        md::mdspan<float, md::dims<1>> b(values.data(), n);
        for (int i = 0; i < n; ++i)
            a(row(i), col(i)) = 1;
        for (int j = 0; j < 4; ++j)
            b(row(m + j)) = expected[col(m + j)] = j % 2 ? u : 1;
        for (int i = m - 1; i >= 0; --i) {
            const float s = i % 2 ? -1.f : 1.f;
            auto &v = expected[col(i)];
            v = s * (i < 2 ? 0x1p-22f : i < m - 2 ? .25f : 0x1p-20f);
            if (i < m - 2) {
                const int j = i - i % 2 + 2;
                a(row(i), col(j)) = -s;
                a(row(i), col(j + 1)) = s;
                b(row(i)) = v - 2 * s * expected[col(j)];
            } else {
                a(row(i), col(m)) = a(row(i), col(m + 2)) = s / 2;
                a(row(i), col(m + 1)) = -s * d;
                a(row(i), col(m + 3)) = s * d;
                b(row(i)) = v + s;
            }
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n; ++i)
            EXPECT_EQ(x(i), expected[i]);
    }
}

TEST(Solve, OpposingFloatGroups) {
    // For s=(1,-1,-1,1), both sum(s_i) and sum(i*s_i) vanish.
    // With h_i=(n+i)/256, a shared control column can therefore
    // hide the same growing direction from BOTH transposed probes.
    const auto check = [](int groups, int span, float t, int shift, int pad,
                          float last = 0x1p-20f) {
        const int m = 4 * groups, n = m + 4 + 4 * (groups / span) + pad;
        SCOPED_TRACE(::testing::Message() << "n=" << n << " shift=" << shift);
        const auto row = [=](int i) { return (i + shift) % n; };
        const auto col = [=](int i) { return (i + 2 * shift) % n; };
        md::tensor<float, md::dims<2>> a(n, n);
        md::tensor<float, md::dims<1>> b(n), expected(n);
        constexpr float s[] = {1, -1, -1, 1};
        constexpr float u = 1.f + 0x1p-23f, d = u / 256;
        constexpr float tail[] = {.5f, -d, .5f, d};
        for (int i = 0; i < n; ++i)
            a(row(i), col(i)) = 1;
        for (int i = m; i < n - pad; ++i)
            b(row(i)) = expected(col(i)) = i < m + 4 ? (i % 2 ? u : 1)
                                                      : 0x1p-8f;
        for (int i = m - 1; i >= 0; --i) {
            const float sign = s[i % 4], h = (n + i) / 256.f;
            auto &v = expected(col(i));
            v = sign * (i < 4 ? t : i < m - 4 ? .25f : last);
            const int next = i - i % 4 + 4;
            const int control = m + 4 + 4 * (i / (4 * span));
            for (int j = 0; j < 4; ++j) {
                a(row(i), col(next + j)) =
                    sign * (next < m ? -h * s[j] : tail[j]);
                a(row(i), col(control + j)) = j % 2 ? 1 : -1;
            }
            // The control terms sum to zero. In the last group the
            // products d*u and -d*u also cancel before rounding.
            b(row(i)) = v + sign * (next < m ? -4 * h * expected(col(next))
                                              : 1);
        }
        // These entries remove the initial singleton columns without
        // changing b, since the first four components sum to zero.
        if (last == 0x1p-11f)
            for (int j = 0; j < 4; ++j)
                a(row(m + 4), col(j)) = 1.f / 16;
        const auto [x, valid] = md::linalg::solve(a, b);
        ASSERT_TRUE(valid);
        EXPECT_MD_EQ(x, expected);
    };
    // Even when every component exceeds 2^-12 of the peak, the first
    // group can flip sign. Probe the back substitution directly as well.
    check(30, 30, 0x1p-11f, 0, 0, 0x1p-11f);
    for (int shift : {0, 7}) {
        check(28, 28, 0x1p-20f, shift, 0);
        check(21, 1, 0x1p-23f, shift, 0);
        check(27, 27, -0x1p-20f, shift, 1);
    }
}

TEST(Solve, OpposingFloatRows) {
    // Each pair has opposite updates in previous columns. A probe
    // with equal entries in every pair misses their amplification.
    // The second system adds a shared column which favors equal signs.
    const auto check = [](int pairs, int offset, float t) {
        constexpr int cap = 111;
        const int m = 2 * pairs + offset, n = m + 2;
        std::array<float, cap * cap> matrix{};
        std::array<float, cap> values{}, expected{};
        md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
        md::mdspan<float, md::dims<1>> b(values.data(), n);
        a(0, 0) = 35.f / 32;
        expected[0] = 1;
        for (int i = 0; i < pairs; ++i) {
            const float sign = i % 2 ? 1.f : -1.f;
            const float v = i == 0 ? 1.f + offset : i < 3 ? -.5f : sign;
            const int first = offset + 2 * i;
            for (int p = 0; p < 2; ++p) {
                const int r = first + p;
                a(r, r) = 35.f / 32;
                if (offset)
                    a(r, 0) = 25.f / 32;
                const int start = offset ? std::max(1, first - 2) : 0;
                for (int j = start; j < first; ++j)
                    a(r, j) = (r + j) % 2 ? 29.f / 32 : -29.f / 32;
                expected[r] = p ? -v : v;
            }
        }
        for (int j = 0; j < m; ++j)
            a(m, j) = a(m + 1, j) = .25f;
        a(m, m) = a(m + 1, m + 1) = 1;
        a(m, m + 1) = a(m + 1, m) = -.5f;
        expected[m] = expected[m + 1] = 1;
        expected[m - 2] = -t;
        expected[m - 1] = t;
        for (int i = 0; i < n; ++i) {
            double sum = 0;
            for (int j = 0; j < n; ++j)
                sum += double(a(i, j)) * expected[j];
            b(i) = static_cast<float>(sum);
            ASSERT_EQ(b(i), sum);
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n; ++i)
            EXPECT_EQ(x(i), expected[i]);
    };
    check(26, 0, 0x1p-22f);
    check(54, 1, 0x1p-16f);
}

TEST(Solve, SensitiveFloatPreservesIndependentComponents) {
    // The first two rows force x0+x1=0 and x2=1. The third then gives
    // x0=-t/g. Extra rows are independent or coupled through x0+x1.
    const auto check = [](int n, float p, float d, float q, float h, float g,
                          float t) {
        SCOPED_TRACE(n);
        SCOPED_TRACE(t);
        SCOPED_TRACE(q - d);
        std::array<int, 3> c{0, 1, 2};
        do {
            SCOPED_TRACE(::testing::PrintToString(c));
            std::array<float, 12 * 12> matrix{};
            md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
            a(0, c[0]) = a(0, c[1]) = 1;
            a(0, c[2]) = p;
            a(1, c[0]) = a(1, c[1]) = d;
            a(1, c[2]) = q;
            a(2, c[0]) = h + g;
            a(2, c[1]) = h;
            for (int i = 3; i < n; ++i) {
                a(i, i) = 1;
                if (n == 12)
                    a(i, c[0]) = a(i, c[1]) = 1;
            }
            std::array<float, 12> values{p, q, -t};
            std::fill(values.begin() + 3, values.end(), t / 8);
            md::mdspan<float, md::dims<1>> b(values.data(), n);
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            EXPECT_EQ(x(c[0]), -t / g);
            EXPECT_EQ(x(c[1]), t / g);
            EXPECT_EQ(x(c[2]), 1.f);
            for (int i = 3; i < n; ++i)
                EXPECT_EQ(x(i), t / 8);
        } while (std::next_permutation(c.begin(), c.end()));
    };
    constexpr float u = 0x1p-23f, p = 1 + u, d = 1 + 100000 * u;
    for (int n : {3, 6, 12}) {
        // Subtract d times row 0 from row 1. Even when the rank check
        // passes and 1 exceeds the relative cutoff, (q-d)x2 = q-d.
        for (float t : {0x1p22f, 0x1p24f, -0x1p25f}) {
            check(n, 1, d, d + 2 * u, 1, 2, t);
            check(n, 1, d, d + 128 * u, 1, 2, t);
        }
        // x2 can stay above the relative cutoff even after refinement.
        check(n, p, p + 5 * u, p + 6 * u, 2, 3, 0x1p25f);
        // The initial estimate hides the small component at larger scales.
        for (float t : {0x1p64f, 0x1p96f, -0x1p126f})
            check(n, p, d, d + u, 1, 5, t);
    }
}

TEST(Solve, SensitiveFloatBlockWithPermutedRows) {
    // Exact elimination of the independent cycle would exhaust the
    // constant evaluation budget. Its tiny terms cancel for x_i = 1/3.
    static_assert([] {
        constexpr int m = 12;
        constexpr float h = 0x1p-24f, d = 0x1p120f, t = 0x1p-120f;
        Fixed<float, m + 2, m + 2> a{};
        Fixed<float, m + 2> b{};
        a(0, 0) = a(0, 1) = a(1, 0) = 1;
        a(1, 1) = 1 - h;
        b(1) = h;
        for (int i = 0; i < m; ++i) {
            a(i + 2, i + 2) = 3 * d;
            a(i + 2, (i + 1) % m + 2) = t;
            a(i + 2, (i + 2) % m + 2) = -t;
            b(i + 2) = d;
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        if (!ok || x(0) != 1 || x(1) != -1)
            return false;
        for (int i = 2; i < m + 2; ++i)
            if (x(i) != 1.f / 3)
                return false;
        return true;
    }());

    // Interleave a sensitive 3x3 system and the independent, diagonally
    // dominant 3(mI+J), where J is all ones. Vary their scales separately.
    constexpr int m = 8, n = m + 3, k = 9;
    std::array<float, n * n> matrix{};
    std::array<float, n * k> values{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    md::mdspan<float, md::dims<2>> b(values.data(), n, k);
    const auto row = [](int i) { return (3 * i + 1) % n; };
    const auto col = [](int i) { return (5 * i + 2) % n; };
    constexpr float u = 0x1p-23f, p = 1 + u, q = p + 6 * u;
    constexpr float block[3][3]{{1, 1, p}, {q - u, q - u, q}, {3, 1, 0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            a(row(i), col(j)) = block[i][j];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            a(row(i + 3), col(j + 3)) = 3 * (i == j ? m + 1 : 1);

    constexpr float scale[]{1.f, 0x1p-100f, -0x1p80f};
    for (int c = 0; c < k; ++c) {
        const float s = scale[c % 3];
        b(row(0), c) = p * s;
        b(row(1), c) = q * s;
        b(row(2), c) = -0x1p24f * s;
        // One positive component and m-1 negative ones sum to (2-m)/3.
        for (int i = 0; i < m; ++i)
            b(row(i + 3), c) = (2 - m + (i == c % m ? m : -m)) * scale[c / 3];
    }
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    for (int c = 0; c < k; ++c) {
        SCOPED_TRACE(c);
        const float s = scale[c % 3];
        EXPECT_EQ(x(col(0), c), -0x1p23f * s);
        EXPECT_EQ(x(col(1), c), 0x1p23f * s);
        EXPECT_EQ(x(col(2), c), s);
        for (int i = 0; i < m; ++i)
            EXPECT_EQ(x(col(i + 3), c), scale[c / 3] / (i == c % m ? 3 : -3));
    }
}

TEST(Solve, DiagonallyDominantFloatBlock) {
    // The sensitive pair requires a retry. In the other block x_i = 1/3
    // cancels the two tiny terms. With one coordinate scaled by r,
    // solving (R A R)y = R b gives y = inv(R)x for R = diag(r,1,...).
    // Exact elimination would exceed the constant evaluation budget.
    constexpr auto check = [](float r, bool homogeneous = false) {
        constexpr int m = 12;
        constexpr float h = 0x1p-24f, d = 0x1p120f, t = 0x1p-120f;
        Fixed<float, m + 2, m + 2> a{};
        Fixed<float, m + 2> b{};
        a(0, 0) = a(0, 1) = a(1, 0) = 1;
        a(1, 1) = 1 - h;
        b(1) = h;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j)
                a(i + 2, j + 2) = 3 * d;
            if (homogeneous && i == 0) {
                // Negate x_0 so the first equation has zero RHS.
                a(2, 2) = 3 * (m - 1) * d;
                continue;
            }
            // Keep both tiny terms off the negated coordinate.
            const auto other = [&](int k) {
                return homogeneous ? 1 + (i + k - 1) % (m - 1) : i ^ k;
            };
            a(i + 2, i + 2) = 3 * (m - 2) * d;
            a(i + 2, other(1) + 2) = t;
            a(i + 2, other(2) + 2) = -t;
            b(i + 2) = (2 * m - (homogeneous ? 7 : 5)) * d;
        }
        for (int i = 2; i < m + 2; ++i) {
            a(i, 2) *= r;
            a(2, i) *= r;
        }
        b(2) *= r;
        const auto [x, ok] = md::linalg::solve(a, b);
        const float first = (homogeneous ? -1.f : 1.f) / (3 * r);
        if (!ok || x(0) != 1 || x(1) != -1 || x(2) != first)
            return false;
        for (int i = 3; i < m + 2; ++i)
            if (x(i) != 1.f / 3)
                return false;
        return true;
    };
    static_assert(check(1.f));
    // The first row loses strict diagonal dominance after scaling.
    static_assert(check(0.75f));
    static_assert(check(0.75f, true));
}

TEST(Solve, BalancedFloatBlock) {
    // Keep x = 1/3 even when one or two coordinates are scaled.
    // Relative and absolute radii then coincide, and exact elimination
    // exceeds the constexpr budget.
    constexpr auto check = [](float r, float scale, int drop = 0,
                              float s = 1.f) {
        constexpr int m = 12;
        constexpr float h = 0x1p-24f, d = 0x1p120f, t = 0x1p-120f;
        Fixed<float, m + 2, m + 2> a{};
        Fixed<float, m + 2> b{};
        a(0, 0) = a(0, 1) = a(1, 0) = 1;
        a(1, 1) = 1 - h;
        b(1) = h;
        for (int i = 0; i < m; ++i) {
            for (int j = 0; j < m; ++j)
                a(i + 2, j + 2) = 3 * d;
            a(i + 2, i + 2) = (i < 2 ? 36 : 30) * d;
            const float sum = i == 0   ? r * (12 * r + s + 10)
                              : i == 1 ? s * (12 * s + r + 10)
                                       : 17 + r + s;
            b(i + 2) = sum * d;
        }
        // Opposite perturbations cancel in each row.
        for (int i = 2; i < m; ++i) {
            const int j = 2 + (i - 1) % (m - 2);
            a(i + 2, j + 2) = a(j + 2, i + 2) = i % 2 ? t : -t;
        }
        for (int i = 2; i < m + 2; ++i) {
            a(i, 2) *= r;
            a(2, i) *= r;
            a(i, 3) *= s;
            a(3, i) *= s;
        }
        // Changing a diagonal preserves x = 1/3 after adjusting b.
        // Rescaling the complete equation must also preserve the result.
        a(2, 2) -= 3 * drop * d;
        for (int i = 2; i < m + 2; ++i)
            a(2, i) *= scale;
        b(2) = (b(2) - drop * d) * scale;
        const auto [x, ok] = md::linalg::solve(a, b);
        if (!ok || x(0) != 1 || x(1) != -1)
            return false;
        for (int i = 2; i < m + 2; ++i)
            if (x(i) != 1.f / 3)
                return false;
        return true;
    };
    static_assert(check(0.75f, 1.f));
    static_assert(check(0.75f, 2.f));
    static_assert(check(1.f, 1.f, 2));
    static_assert(check(0.75f, 2.f, 0, 0.75f));
    static_assert(check(0.75f, 4.f, 0, 0.75f));
}

TEST(Solve, ScaledFloatMatrixRhs) {
    // A = 3(4I-P) for a cyclic shift P. Scaling only the last RHS by
    // 2^-100 must still fit the compiler's constant evaluation budget.
    static_assert([] {
        constexpr int n = 16, k = 8;
        Fixed<float, n, n> a{};
        Fixed<float, n, k> b{};
        const auto w = [](int i, int c) {
            const int v = i == c ? 0 : 1 + (i + 3 * c) % 7;
            return v * (c == k - 1 ? 0x1p-100f : 1.f);
        };
        for (int i = 0; i < n; ++i) {
            a(i, i) = 12;
            a(i, (i + 1) % n) = -3;
            for (int c = 0; c < k; ++c)
                b(i, c) = 4 * w(i, c) - w((i + 1) % n, c);
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        if (!ok)
            return false;
        for (int i = 0; i < n; ++i)
            for (int c = 0; c < k; ++c)
                if (x(i, c) != w(i, c) / 3)
                    return false;
        return true;
    }());

    // Exercise both sides of the eight-column tile boundary. The
    // solution is s/3 except at the omitted component. The last
    // scale gives a negative subnormal, even with DAZ/FTZ enabled.
    constexpr int n = 6;
    constexpr float scale[]{0x1p100f, -1.f, 0x1p-100f, -0x1p-126f};
    std::array<float, n * n> matrix{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    for (int i = 0; i < n; ++i) {
        a(i, i) = 12;
        a(i, (i + 1) % n) = -3;
    }
    for (int k : {7, 8, 9, 17}) {
        SCOPED_TRACE(k);
        std::array<float, n * 17> values{};
        md::mdspan<float, md::dims<2>> b(values.data(), n, k);
        for (int c = 0; c < k; ++c)
            for (int i = 0; i < n; ++i)
                b(i, c) =
                    scale[c % 4] * (4 * (i != c % n) - ((i + 1) % n != c % n));
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        for (int c = 0; c < k; ++c) {
            const auto bits =
                c % 4 == 3 ? 0x802aaaabu
                           : std::bit_cast<std::uint32_t>(scale[c % 4] / 3);
            for (int i = 0; i < n; ++i) {
                if (i == c % n)
                    EXPECT_EQ(x(i, c), 0.f);
                else
                    EXPECT_EQ(std::bit_cast<std::uint32_t>(x(i, c)), bits);
            }
        }
    }
}

TEST(Solve, SparseFloatMatrixRhs) {
    // A is strictly diagonally dominant. Solving for consecutive column
    // differences should fit GCC's default constant evaluation budget.
    constexpr auto check = [] {
        constexpr int n = 18;
        Fixed<float, n, n> a{}, b{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const int v = (31 * i + 29 * j + 5 * i * j) % 13;
                a(i, j) = 3 * (i == j ? 2 * n : (v < 6 ? 1 : -1));
            }
            for (int j = 0; j < n; ++j)
                b(i, j) = (a(i, j) - a(i, (j + 1) % n)) / 3;
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        return ok && x(0, 0) == 1.f / 3 && x(1, 0) == -1.f / 3 &&
               x(2, 0) == 0 && x(0, n - 1) == -1.f / 3;
    };
    static_assert(check());

    // For A=3(nI+J), where J is all ones, the inverse is (I-J/(2n))/(3n).
    // Alternate sparse solutions with similar RHS columns perturbed by
    // different powers of two. A nonzero tail must not be discarded.
    constexpr int n = 24;
    std::array<float, n * n> matrix{}, values{};
    md::mdspan<float, md::dims<2>> a(matrix.data(), n, n);
    md::mdspan<float, md::dims<2>> b(values.data(), n, n);
    constexpr float delta[]{0, 0x1p-30f, -0x1p-80f};
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i)
            a(i, j) = 3 * (i == j ? n + 1 : 1);
        b(j, j) = n;
        b((j + 1) % n, j) = -n;
        b((j + 2) % n, j) = delta[j % 3];
    }
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    for (int j = 0; j < n; ++j) {
        SCOPED_TRACE(j);
        const double mean = double(delta[j % 3]) / (2 * n);
        for (int i = 0; i < n; ++i)
            EXPECT_EQ(x(i, j), float((b(i, j) - mean) / (3 * n))) << i;
    }
}

TEST(Solve, FloatEndpointKeepsSmallComponentsAfterRefinement) {
    // Exact x = (1, 1 - F/2, -F/2, F/2, F/2, -F, 0).
    // A small correction can look negligible relative to a huge
    // earlier iterate, leaving the first and last components wrong.
    constexpr float f = std::numeric_limits<float>::max();
    const Fixed<float, 7, 7> a{{
        0, 3, -8, -5,  0, 0,  0,   0,   0, 0,  0, 0, -1, -1, 29, 0, 0,
        0, 0, 0,  -29, 0, 20, -55, -35, 0, 0,  0, 0, 0,  0,  0,  1, .5f,
        0, 0, 0,  0,   1, -1, 0,   0,   1, -1, 0, 0, 0,  0,  0,
    }};
    const Fixed<float, 7> b{{3, f, 29, 20, 0, 0, f / 2}};
    const auto [x, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid);
    EXPECT_NEAR(x(0), 1.f, std::numeric_limits<float>::epsilon());
    EXPECT_NEAR(x(6), 0.f, std::numeric_limits<float>::epsilon());
    EXPECT_EQ(x(5), -f);
}

TEST(Solve, FloatEndpointInsideLargerSystems) {
    constexpr float top = std::numeric_limits<float>::max();
    for (float d : {0x1p-54f, -0x1p-54f}) {
        // This 2x2 block gives (+top, -top)/(1-d). A dense, independent
        // 4x4 block must not suppress its range check in either order.
        for (int k : {0, 4}) {
            Fixed<float, 6, 6> a{};
            Fixed<float, 6> b{};
            a(k, k) = a(k + 1, k) = a(k + 1, k + 1) = 1;
            a(k, k + 1) = d;
            b(k) = top;
            const int start = k == 0 ? 2 : 0;
            for (int i = start; i < start + 4; ++i) {
                for (int j = start; j < start + 4; ++j)
                    a(i, j) = 1 + (i == j);
            }
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_EQ(bool(ok), d < 0);
            if (ok) {
                EXPECT_EQ(x(k), top);
                EXPECT_EQ(x(k + 1), -top);
            }
        }

        // The last equation determines the last component exactly.
        // The penultimate one then requires h*(1+d) before rounding.
        const Fixed<float, 4, 4> a{
            {1, -d, 0, 0, 0, 1, -d, 0, 0, 0, 1, -d, 0, 0, 0, 1}};
        std::array<int, 4> p{0, 1, 2, 3}, q{0, 1, 2, 3};
        do {
            do {
                Fixed<float, 4, 4> m{};
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j)
                        m(i, j) = a(p[i], q[j]);
                }
                for (float h : {top, -top}) {
                    const Fixed<float, 4> b{{h, h, h, h}};
                    const auto [v, valid] = md::linalg::solve(m, b);
                    ASSERT_EQ(bool(valid), d < 0);
                    if (valid) {
                        EXPECT_MD_EQ(v, b);
                    }
                }
            } while (std::next_permutation(q.begin(), q.end()));
        } while (std::next_permutation(p.begin(), p.end()));
    }
}

TEST(Solve, FloatMixedScaleMidpoint) {
    // The exact first component is 1 + 2^-24 +/- 2^-66. Binary64 rounds
    // both cases to the same binary32 midpoint. Round the exact quotient.
    for (float d : {0x1p-24f, 0.f, -0x1p-24f}) {
        const Fixed<float, 3, 3> a{{1, -0x1p-24f, -d, 0, 1, 0, 0, 0, 1}};
        const Fixed<float, 3> b{{1, 1, 0x1p-42f}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0), d > 0 ? 1.f + 0x1p-23f : 1.f);
    }
}

TEST(Solve, FloatUnderflowPreservesSignBeforeDivision) {
    // x0 = -2^-1081 / (1 + 2^-1104). Even binary64 rounds it to -0.
    constexpr float d = 0x1p127f, t = 0x1p-149f;
    const Fixed<float, 4, 4> a{
        {d, -t, 0, 0, 0, d, -t, 0, 0, 0, d, -t, t, 0, 0, d}};
    const Fixed<float, 4> b{{0, 0, 0, -0x1p-126f}};
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(std::bit_cast<std::uint32_t>(x(0)), 0x80000000u);
}

TEST(Solve, FloatCycleStraddlesSubnormalMidpoints) {
    // Every component is k * 2^-150 / (1 +/- 2^-67). Binary64 loses
    // the offset from a binary32 midpoint, even with all normal inputs.
    for (int n : {2, 5}) {
        float matrix[25]{}, rhs[5]{};
        md::mdspan<float, md::dims<2>> a(matrix, n, n);
        md::mdspan<float, md::dims<1>> b(rhs, n);
        for (float k : {1.f, -1.f, 3.f, 5.f}) {
            for (int i = 0; i < n; ++i) {
                a(i, i) = 0x1p127f;
                a(i, (i + 1) % n) = k == 3 ? 0x1p60f : -0x1p60f;
                b(i) = k * 0x1p-23f;
            }
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            const auto bits = k < 0 ? 0x80000001u : k == 5 ? 3u : 1u;
            for (int i = 0; i < n; ++i)
                EXPECT_EQ(std::bit_cast<std::uint32_t>(x(i)), bits);
        }
    }
}

TEST(Solve, ExplicitDtypeKeepsSubnormalInputsAndWiderOutput) {
    // The smallest binary32 subnormal is normal in binary64. Comparing
    // in the wider output type also catches conversion to zero under DAZ.
    constexpr double tiny = 0x1p-149;
    Fixed<double, 1> out{};
    const Fixed<double, 1> b{{tiny}};
    for (double d : {1., tiny}) {
        const Fixed<double, 1, 1> a{{d}};
        const auto [x, ok] = md::linalg::solve<float>(a, b, out);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0), d == 1 ? tiny : 1.);
    }
    const Fixed<float, 1, 1> a{{1}};
    const Fixed<float, 1> rhs{{0x1p-149f}};
    const auto [x, ok] = md::linalg::solve<double>(a, rhs, out);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0), tiny);
}

TEST(Solve, ExplicitFloatRoundsInputsBeforeElimination) {
    // Rounding the last diagonal to float makes the system singular.
    constexpr Fixed<double, 2, 2> a{{1., 1., 1., 1. + 0x1p-25}};
    constexpr Fixed<double, 2> b{{1., 1.}};
    static_assert(md::linalg::solve(a, b).second);
    static_assert(!md::linalg::solve<float>(a, b).second);

    // Both right-hand sides round to the same vector in float.
    const Fixed<float, 2, 2> upper{{1.f, 1.f, 0.f, 1.f}};
    const Fixed<double, 2, 2> rhs{{16777217., 16777216., 16777216., 16777216.}};
    Fixed<double, 2, 2> out{};
    const auto [x, ok] = md::linalg::solve<float>(upper, rhs, out);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0, 0), 0.);
    EXPECT_EQ(x(0, 1), 0.);
    EXPECT_EQ(x(1, 0), 16777216.);
}

TEST(Solve, RejectsUnrepresentableSolutionsPerBatch) {
    using limits = std::numeric_limits<float>;
    const Fixed<float, 2, 1, 1> a{{0.5f, 1.f}};
    const Fixed<float, 1> b{{limits::max()}};
    Fixed<double, 2, 1> out{{0., 0.}};
    const auto [x, valid] = md::linalg::solve(a, b, out);
    EXPECT_FALSE(valid(0));
    ASSERT_TRUE(valid(1));
    EXPECT_EQ(x(1, 0), limits::max());

    const Fixed<double, 1, 1> half{{0.5}};
    const Fixed<double, 1> large{{std::numeric_limits<double>::max()}};
    EXPECT_FALSE(md::linalg::solve(half, large).second);

    const Fixed<float, 1, 1> id{{1.f}};
    for (const auto value : {limits::quiet_NaN(), limits::infinity()}) {
        const Fixed<float, 1> rhs{{value}};
        EXPECT_FALSE(md::linalg::solve(id, rhs).second);
    }
}

TEST(Solve, RankIsIndependentOfTheRightHandSide) {
    // NumPy 2.3.5 raises LinAlgError. Four times row 3 equals three times
    // row 2, even though unscaled double LU left a nonzero final pivot.
    constexpr Fixed<float, 3, 3> a{{5, 6, 6, 4, 4, 0, 3, 3, 0}};
    constexpr Fixed<float, 3> inconsistent{{0, 1, 0}};
    static_assert(!md::linalg::solve(a, inconsistent).second);
    for (const auto &b : {inconsistent, Fixed<float, 3>{{5, 4, 3}},
                          Fixed<float, 3>{{0, 0, 0}}}) {
        EXPECT_FALSE(md::linalg::solve(a, b).second);
        EXPECT_FALSE(md::linalg::solve<double>(a, b).second);
    }
}

TEST(Solve, RowScalingPreservesIndependentEquationsPerBatch) {
    // A single float epsilon times the matrix maximum rejects batch 0.
    const Fixed<float, 3, 2, 2> a{
        {1, 0, 0, 1.e-8f, 1, 1, 2, 2, 0, 1, 1.e-8f, 0}};
    Fixed<float, 2> b{{1, 1.e-8f}};
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok(0) && !ok(1) && ok(2));
    for (auto i : {0, 2}) {
        EXPECT_FLOAT_EQ(x(i, 0), 1.f);
        EXPECT_FLOAT_EQ(x(i, 1), 1.f);
    }

    // Small but resolvable pivot after equilibration.
    const Fixed<double, 2, 2> near{{1., 1., 1., 1. + 0x1p-36}};
    const Fixed<double, 2> column{{1., 1. + 0x1p-36}};
    const auto [y, valid] = md::linalg::solve(near, column);
    ASSERT_TRUE(valid);
    EXPECT_EQ(y(0), 0.);
    EXPECT_EQ(y(1), 1.);
}

TEST(Solve, DependentBlockOutsideSmallestPivot) {
    // NumPy 2.3.5 raises LinAlgError, even for a consistent or zero RHS.
    // Row 4 is exactly row 2 + m * row 3.
    using M = Fixed<double, 4, 4>;
    using V = Fixed<double, 4>;
    constexpr double n = 1.e8;
    constexpr V inconsistent{{0, 0, 0, 1}};
    constexpr M singular{
        {1, 1.e9, 0, 0, 0, 1, n, 0, 0, 0, 1, n, 0, 1, n + 1, n}};
    static_assert(!md::linalg::solve(singular, inconsistent).second);
    for (int m : {1, 2, 3, 4}) {
        auto a = singular;
        a(3, 2) = n + m;
        a(3, 3) = m * n;
        for (const V &b : {inconsistent, V{}, V{{1.e9, 1, 0, 1}}}) {
            EXPECT_FALSE(md::linalg::solve(a, b).second);
        }
    }
}

TEST(Solve, ScaleRightHandSidesIndependently) {
    // NumPy 2.3.5. Normalizing row 0 directly would overflow even
    // though the two solution entries are representable.
    using M = Fixed<double, 2, 2>;
    constexpr M a{{.5, .5, -.5, .5}};
    constexpr Fixed<double, 2> b{{1.e308, 0.}};
    constexpr auto v = md::linalg::solve(a, b);
    static_assert(v.second && v.first(0) == b(0) && v.first(1) == b(0));
    M rhs{{1.e308, .5, 0., -.5}};
    const auto [x, ok] = md::linalg::solve(a, rhs, rhs);
    ASSERT_TRUE(ok);
    EXPECT_MD_EQ(x, (M{{1.e308, 1., 1.e308, 0.}}));

    // A scaled RHS must still fail when restoring the answer would overflow.
    constexpr Fixed<double, 1, 1> half{{.5}};
    constexpr Fixed<double, 1> large{{std::numeric_limits<double>::max()}};
    static_assert(!md::linalg::solve(half, large).second);

    // Do not rescale a tiny independent component just because another
    // diagonal equation has a large right-hand side.
    constexpr M id{{1., 0., 0., 1.}};
    constexpr auto tiny = std::numeric_limits<double>::denorm_min();
    constexpr Fixed<double, 2> mixed{{1.e308, tiny}};
    constexpr auto z = md::linalg::solve(id, mixed);
    static_assert(z.second && z.first(1) == tiny);
}

TEST(Solve, IndependentRowsAllowSubnormalRounding) {
    // A large first component used to invalidate the second equation.
    // 2^-1022 / 48 rounds to a subnormal whose relative residual exceeds
    // the ordinary tolerance even at the nearest representable answer.
    constexpr Fixed<double, 2, 2> a{{.75, 0, 0, 48}};
    constexpr Fixed<double, 2> b{{0x1p1023, 0x1p-1022}};
    constexpr auto x = md::linalg::solve(a, b);
    constexpr double small = 0x0.0555555555555p-1022;
    static_assert(x.second && x.first(0) == b(0) / .75 && x.first(1) == small);

    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    if (tiny == 0.)
        return; // Some fast-math runtimes flush subnormals.
    for (const double first : {1., 0x1p1023, -0x1p1023}) {
        const Fixed<double, 2> v{{first, b(1)}};
        const auto [d, ok] = md::linalg::solve(a, v);
        ASSERT_TRUE(ok);
        EXPECT_EQ(d(1), small);

        // A coupled leading block also exercises general residual checks.
        const Fixed<double, 3, 3> block{{.75, 0, 0, .5, 1, 0, 0, 0, 48}};
        const Fixed<double, 3> rhs{{first, 0, -b(1)}};
        const auto [y, valid] = md::linalg::solve(block, rhs);
        ASSERT_TRUE(valid);
        EXPECT_EQ(y(0), first / .75);
        EXPECT_EQ(y(1), -.5 * y(0));
        EXPECT_EQ(y(2), -small);
    }
}

TEST(Solve, PreserveFiniteBoundaryAcrossIndependentBlocks) {
    // The second block requires a wider LU update. The first block
    // still has an exact solution at the binary64 boundary.
    using M = Fixed<double, 4, 4>;
    using V = Fixed<double, 4>;
    constexpr auto top = std::numeric_limits<double>::max();
    constexpr M a{
        {-2, 3, 0, 0, -3, 2, 0, 0, 0, 0, 1, 0x1p-500, 0, 0, 0x1p-600, 1}};
    constexpr V b{{top, -top, 1, 1}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(result.second && result.first(0) == top &&
                  result.first(1) == top);
    for (double d : {0., 0x1p-600, -0x1p-700}) {
        auto matrix = a;
        matrix(3, 2) = d;
        for (double v : {top, -top}) {
            V rhs{{v, -v, 1, 1}};
            const auto [x, ok] = md::linalg::solve(matrix, rhs, rhs);
            ASSERT_TRUE(ok);
            EXPECT_MD_EQ(x, (V{{v, v, 1, 1}}));
        }
        // Halving the leading block would require twice the maximum.
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                matrix(i, j) *= .5;
        EXPECT_FALSE(md::linalg::solve(matrix, b).second);
    }
}

TEST(Solve, IsolatedEquationSurvivesPivoting) {
    using M = Fixed<double, 2, 2>;
    constexpr M a{{4, 0, 3, 3}}, b{{1, 0x1p-1022, 0x1p128, 1}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(result.second && result.first(0, 0) == .25 &&
                  result.first(0, 1) == 0x1p-1024);
    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    for (bool swap : {false, true}) {
        auto matrix = a, rhs = b;
        if (swap) {
            for (int j = 0; j < 2; ++j) {
                std::swap(matrix(0, j), matrix(1, j));
                std::swap(rhs(0, j), rhs(1, j));
            }
        }
        const auto [x, ok] = md::linalg::solve(matrix, rhs, rhs);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0, 0), .25);
        EXPECT_DOUBLE_EQ(x(1, 0), 0x1p128 / 3);
        if (tiny != 0.) {
            EXPECT_EQ(x(0, 1), 0x1p-1024);
        }
        EXPECT_DOUBLE_EQ(x(1, 1), 1. / 3);
    }
}

TEST(Solve, IsolatedPivotAfterEliminatingLargerCoefficients) {
    using M = Fixed<double, 3, 3>;
    using V = Fixed<double, 3>;
    // The exact x[1] is 1/2. Rounding x[2] to 2^78 leaves a larger
    // absolute residual than dropping x[1] from the solution altogether.
    constexpr M a{{4, 0, 0, 5, 2, 0, 4, 3, 4}};
    constexpr V b{{0, 1, 0x1p80}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) == 0 && x.first(1) == .5 &&
                  x.first(2) == 0x1p78);

    md_test::for_cases(0x613au, 96, [](auto &rng) {
        const double d = rng.integer(1, 4);
        M m{{double(rng.integer(1, 5)), 0, 0, double(rng.integer(1, 5)), d, 0,
             double(rng.integer(0, 5)), double(rng.integer(1, 5)),
             double(rng.integer(1, 4))}};
        V rhs{{0, 1, std::ldexp(1., rng.integer(54, 100))}};
        const int j = rng.integer(0, 2);
        for (int k = 0; k < 3; ++k)
            std::swap(m(0, k), m(j, k));
        std::swap(rhs(0), rhs(j));
        const auto [y, valid] = md::linalg::solve(m, rhs, rhs);
        ASSERT_TRUE(valid);
        EXPECT_EQ(y(0), 0);
        EXPECT_DOUBLE_EQ(y(1), 1. / d);
    });
}

TEST(Solve, SingletonColumnIsIndependentOfVariableOrder) {
    using M = Fixed<double, 3, 3>;
    using V = Fixed<double, 3>;
    constexpr M a{{1, 2, 0, 2, 1, 0, 3, 2, 3}};
    constexpr V b{{0, 0, 1}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) == 0 && x.first(1) == 0 &&
                  x.first(2) == 1. / 3);

    // The top-left block is invertible. Its homogeneous solution must
    // stay zero even when the final division is inexact.
    md_test::for_cases(0xb8abu, 128, [](auto &rng) {
        const double i = rng.integer(1, 4), j = rng.integer(1, 4);
        const double p = rng.integer(0, 4), q = rng.integer(1, 4);
        M m{{i, j, 0, p, q, 0, 3, double(rng.integer(0, 4)), 3}};
        const int col = rng.integer(0, 2);
        for (int r = 0; r < 3; ++r)
            std::swap(m(r, col), m(r, 2));
        V rhs{{0, 0, 1}};
        const auto [v, ok] = md::linalg::solve(m, rhs, rhs);
        ASSERT_EQ(bool(ok), i * q != j * p);
        if (!ok)
            return;
        for (int r = 0; r < 3; ++r) {
            EXPECT_DOUBLE_EQ(v(r), r == col ? 1. / 3 : 0.);
        }
    });
}

TEST(Solve, ValidateEachEquationAtTheReturnedSolution) {
    // Changing the third equation cannot change the unique solution of
    // the first two. A large intermediate iterate must not relax their
    // final residual test. Check both columns with an aliased output.
    constexpr Fixed<double, 3, 3> a{{-3, 4, 0, -4, -1, 0, -3, 2, -3}};
    constexpr Fixed<double, 3> b{{0, 0, 0x1p120}};
    constexpr auto ref = md::linalg::solve(a, b);
    static_assert(ref.second && ref.first(0) == 0 && ref.first(1) == 0);
    for (int col : {0, 1, 2}) {
        auto m = a;
        for (int i = 0; i < 3; ++i)
            std::swap(m(i, col), m(i, 2));
        Fixed<double, 3, 2> rhs{{0, 1, 0, -5, 0x1p120, 0x1p200}};
        const auto [v, ok] = md::linalg::solve(m, rhs, rhs);
        ASSERT_TRUE(ok);
        for (int j : {0, 1}) {
            for (int i = 0; i < 3; ++i) {
                const double expected =
                    i == col ? -(j ? 0x1p200 : 0x1p120) / 3 : double(j);
                EXPECT_DOUBLE_EQ(v(i, j), expected);
            }
        }
    }
}

TEST(Solve, PreserveIndependentBlocksThroughRefinement) {
    using M = Fixed<double, 4, 4>;
    using V = Fixed<double, 4>;
    // Pivoting column 3 exposes column 0 as the next singleton.
    const M a{{0, 5, -3, 0, 0, 1, 5, 0, 3, 0, -4, 5, 5, -6, 6, 0}};
    const auto [x, ok] = md::linalg::solve(a, V{{0, 0, 0, 1}});
    ASSERT_TRUE(ok);
    EXPECT_MD_NEAR(x, (V{{.2, 0, 0, -.12}}), 1.e-14);

    // No singleton in either block. The small equations must not be
    // disturbed by the rounding floor in the larger equations.
    const M m{{5, -1, 0, 0, -2, 5, 0, 0, -6, -2, 3, 5, -6, 6, 5, -1}};
    for (double h : {0., 1.}) {
        const auto [y, valid] = md::linalg::solve(m, V{{h, h, 0, 0x1p200}});
        ASSERT_TRUE(valid);
        EXPECT_NEAR(y(0), 6 * h / 23, 1.e-14);
        EXPECT_NEAR(y(1), 7 * h / 23, 1.e-14);
        EXPECT_NEAR(y(2) / 0x1p200, 5. / 28, 1.e-14);
        EXPECT_NEAR(y(3) / 0x1p200, -3. / 28, 1.e-14);
    }
}

TEST(Solve, FloatPreservesIndependentEquationsAfterRounding) {
    // The leading 2x2 block fixes both components at 1 regardless of
    // the last equation. NumPy 2.3.5 with local LAPACK loses this
    // independence to rounding. Test the defining equations directly.
    constexpr Fixed<float, 4, 4> a{
        {5, -1, 0, 0, -2, 5, 0, 0, -6, -2, 3, 5, -6, 6, 5, -1}};
    constexpr Fixed<float, 4> b{{4, 3, 0, 0x1p60f}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) > .99999f && x.first(0) < 1.00001f &&
                  x.first(1) > .99999f && x.first(1) < 1.00001f);
    for (int col : {0, 1, 2, 3}) {
        auto m = a;
        for (int i = 0; i < 4; ++i)
            std::swap(m(i, col), m(i, 3));
        Fixed<float, 4, 2> rhs{{4, -4, 3, -3, 0, 0, 0x1p60f, 0x1p120f}};
        const auto [y, ok] = md::linalg::solve(m, rhs, rhs);
        ASSERT_TRUE(ok);
        for (int i : {0, 1}) {
            EXPECT_NEAR(y(i == col ? 3 : i, 0), 1.f, 1.e-5f);
            EXPECT_NEAR(y(i == col ? 3 : i, 1), -1.f, 1.e-5f);
        }
    }
}

TEST(Solve, IndependentBlocksAcrossTheExponentRange) {
    const Fixed<double, 4, 4> a{
        {5, -1, 0, 0, -2, 5, 0, 0, -6, -2, 3, 5, -6, 6, 5, -1}};
    for (int p : {600, 700, 900, 1020}) {
        const double t = std::ldexp(1., -p), h = std::ldexp(1., p);
        const Fixed<double, 4> b{{4 * t, 3 * t, 0, h}};
        const auto [x, valid] = md::linalg::solve(a, b);
        ASSERT_TRUE(valid);
        EXPECT_NEAR(x(0) / t, 1., 1.e-13);
        EXPECT_NEAR(x(1) / t, 1., 1.e-13);
        EXPECT_NEAR(x(2) / h, 5. / 28, 1.e-13);
        EXPECT_NEAR(x(3) / h, -3. / 28, 1.e-13);
    }
}

TEST(Solve, SelectSmallComponentDespiteLargeRoundingFloor) {
    // The mathematical first component is h - 12, which rounds to h.
    // Making the middle equation exact with that rounded h gives +12
    // instead of the actual last component -3. Assert the mathematical
    // component, independent of the rounding of NumPy's LAPACK backend.
    const auto check = []<class T>(T h, T tol) {
        Fixed<T, 3, 3> a{{-4, -3, 0, -5, -3, 4, 0, 4, 0}};
        const Fixed<T, 3> b{{-4 * h, -5 * h, 64}};
        for (int col : {0, 1}) {
            for (int i = 0; i < 3; ++i)
                std::swap(a(i, 0), a(i, col));
            const auto [x, valid] = md::linalg::solve(a, b);
            ASSERT_TRUE(valid);
            EXPECT_EQ(x(col), h);
            EXPECT_EQ(x(1 - col), 16);
            EXPECT_NEAR(x(2), -3., tol);
        }
        // Here the correction can oscillate by a few ulps instead of
        // converging to an exactly representable component.
        const Fixed<T, 3, 3> m{{5, -1, 4, -6, 0, -5, 0, 0, -6}};
        const Fixed<T, 3> rhs{{5 * h, -6 * h, -96}};
        const auto [v, ok] = md::linalg::solve(m, rhs);
        ASSERT_TRUE(ok);
        EXPECT_NEAR(v(1), -8. / 3, tol);
    };
    check(0x1p60f, 1.e-5f);
    check(0x1p60, 1.e-13);
    check(0x1p200, 1.e-13);
}

TEST(Solve, SmallComponentWithZeroOrIndependentCompanion) {
    // The fourth equation is a linear combination of rows 0 and 1
    // plus 3*x3. Its exact zero must not dominate the correction metric.
    constexpr double h = 0x1p110;
    Fixed<double, 4, 4> a{
        {6, -6, 0, 0, 2, 6, -6, 0, 0, 1, 0, 0, -24, 0, 18, 3}};
    Fixed<double, 4> b{{6 * h, 2 * h, 2, -24 * h}};
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_NEAR(x(2), 8. / 3, 1.e-13);
    EXPECT_NEAR(x(3), 0., 1.e-13);

    // A much larger independent residual must not influence x2 either.
    a(3, 0) = a(3, 2) = 0;
    b(3) = 0x1p900;
    const auto [y, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid);
    EXPECT_NEAR(y(2), 8. / 3, 1.e-13);
}

TEST(Solve, EqualFloatRhsDoesNotHideSmallCoefficient) {
    // The two large terms cancel, leaving exactly 1.
    const Fixed<float, 3, 3> a{{1, -0x1p-60f, 1, 0, 1, 0, 0, 0, 1}};
    const Fixed<float, 3> b{{0x1p60f, 0x1p60f, 0x1p60f}};
    const auto [x, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid);
    EXPECT_EQ(x(0), 1.f);
}

TEST(Solve, DependentHomogeneousEquationsConvergeTogether) {
    // Rows 1, 3 and 4 force x0 = x1 = x3 = 0. Clearing just one
    // equation can invalidate another, especially with flush-to-zero.
    const Fixed<double, 5, 5> a{{0,  4, 3,  2, 4, -4, 4, 0, -7, 0, 3,  7, 3,
                                 -4, 2, -5, 5, 0, 0,  0, 2, 0,  0, -2, 0}};
    const Fixed<double, 5> b{{1, 0, 0, 0, 0}};
    const auto [x, valid] = md::linalg::solve(a, b);
    ASSERT_TRUE(valid);
    EXPECT_MD_NEAR(x, (Fixed<double, 5>{{0, 0, -1. / 3, 0, .5}}), 1.e-14);
}

TEST(Solve, UpperTriangularCancellationBeyondRoundoffBound) {
    // The product (1 + e) * m * (1 - e) is m - 1 before rounding.
    // The correction is needed even when the remaining tail exceeds 24.
    constexpr double m = 0x1p54, e = 0x1p-27;
    constexpr Fixed<double, 3, 3> a{{1, -(1 + e), -1, 0, 1, 0, 0, 0, 1}};
    constexpr Fixed<double, 3> b{{-m, m * (1 - e), 25}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) == 24);
    // A large final term can also hide an earlier cancellation completely.
    for (double tail :
         {24., 25., 32., 512., 0x1p20, 0x1p28 + 1, 0x1p40, 0x1p53}) {
        auto rhs = b;
        rhs(2) = tail;
        const auto [y, valid] = md::linalg::solve(a, rhs);
        ASSERT_TRUE(valid);
        EXPECT_EQ(y(0), tail - 1);
    }
}

TEST(Solve, PreserveCancellationAndTinyProductsInSubstitution) {
    using M = Fixed<double, 3, 3>;
    using V = Fixed<double, 3>;
    constexpr double e = 0x1p-27, m = 0x1p54;
    constexpr M a{{1, -(1 + e), -1, 0, 1, 0, 0, 0, 1}};
    // The product m*(1+e)*(1-e) is m-1 before rounding.
    constexpr V b{{-m, m * (1 - e), .5}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) == -.5);
    md_test::for_cases(0x9136u, 24, [&](auto &rng) {
        const auto s = std::ldexp(1., rng.integer(-900, 900));
        const V rhs{{s * b(0), s * b(1), s * b(2)}};
        const auto [y, ok] = md::linalg::solve(a, rhs);
        ASSERT_TRUE(ok);
        EXPECT_EQ(y(0), -.5 * s);
    });

    // Rounding 2^100 / 3 in an independent block must not mask the fix.
    constexpr Fixed<double, 4, 4> block{
        {1, -(1 + e), -1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 3}};
    const Fixed<double, 4> rhs{{-m, m * (1 - e), .5, 0x1p100}};
    const auto [w, valid] = md::linalg::solve(block, rhs);
    ASSERT_TRUE(valid);
    EXPECT_EQ(w(0), -.5);

    // Two products of half a subnormal unit each add to one full unit.
    constexpr M u{{1, -0x1p-500, -0x1p-500, 0, 1, 0, 0, 0, 1}};
    constexpr V v{{0, 0x1p-575, 0x1p-575}};
    constexpr auto y = md::linalg::solve(u, v);
    static_assert(y.second && y.first(0) == 0x1p-1074);
    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    if (tiny != 0.) {
        const auto [z, ok] = md::linalg::solve(u, v);
        ASSERT_TRUE(ok);
        EXPECT_EQ(z(0), tiny);
    }
}

TEST(Solve, SubnormalCoefficientsAndRightHandSides) {
    // Divide each equation by t. The off-diagonal is +/-1/2, and
    // dropping it would incorrectly select the diagonal shortcut.
    md_test::for_each_denormal_mode([] {
        using M = Fixed<double, 2, 2>;
        using V = Fixed<double, 2>;
        const volatile double normal = 0x1p-1022, half = 0x1p-1023;
        const volatile double last = 0x1p-1074;
        const double t = normal, u = half, v = last;
        for (bool negative : {false, true}) {
            const double a01 = negative ? -u : u;
            const double slope = negative ? -.5 : .5;
            const M a{{t, a01, 0, t}}, b{{t, t, t, u}};
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            EXPECT_EQ(x(0, 0), 1 - slope);
            EXPECT_EQ(x(1, 0), 1);
            EXPECT_EQ(x(0, 1), 1 - slope / 2);
            EXPECT_EQ(x(1, 1), .5);
        }
        // The first row contains only subnormals. Swap the variables
        // and exercise the pivot search at the smallest nonzero scale.
        const auto [y, valid] =
            md::linalg::solve(M{{v, v, t, 0}}, V{{v, -t}});
        ASSERT_TRUE(valid);
        EXPECT_EQ(y(0), -1);
        EXPECT_EQ(y(1), 2);
        EXPECT_FALSE(md::linalg::solve(M{{v, v, t, t}}, V{{v, t}}).second);
        // Include enough consecutive entries for a vectorized row.
        // With gradual underflow, v/v is one but v*(1/v) overflows.
        const Fixed<double, 4, 4> rows{
            {v, v, 0, 0, t, 0, 0, 0, 0, 0, v, 0, 0, 0, 0, v}};
        const auto [z4, ok4] =
            md::linalg::solve(rows, Fixed<double, 4>{{v, -t, v, v}});
        ASSERT_TRUE(ok4);
        EXPECT_MD_EQ(z4, (Fixed<double, 4>{{-1, 2, 1, 1}}));
        // The unrelated second equation cannot be lifted by 2^64.
        const auto [w, scaled] =
            md::linalg::solve(M{{v, v, 0x1p1023, 0}}, V{{v, -0x1p1023}});
        ASSERT_TRUE(scaled);
        EXPECT_EQ(w(0), -1);
        EXPECT_EQ(w(1), 2);
        // Substitution itself can leave a subnormal component.
        const auto [r, small] = md::linalg::solve(M{{1, u, 0, 1}}, V{{t, 1}});
        ASSERT_TRUE(small);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(r(0)),
                  std::bit_cast<std::uint64_t>(u));
        EXPECT_EQ(r(1), 1);
        // Neither the matrix nor the first RHS column demands a retry.
        // The second column includes a subnormal input and result.
        const auto [z, diagonal] =
            md::linalg::solve(M{{t, 0, 0, 2}}, M{{t, -u, 2, t}});
        ASSERT_TRUE(diagonal);
        EXPECT_EQ(z(0, 0), 1);
        EXPECT_EQ(z(1, 0), 1);
        EXPECT_EQ(z(0, 1), -.5);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(z(1, 1)),
                  std::bit_cast<std::uint64_t>(u));
    });
}

TEST(Solve, TinyProductContributesToNormalComponent) {
    // NumPy 2.3.5, float64. The exact term 3t/4 is subnormal, but
    // every nonzero input and result is normal. Test both signs and
    // a second column where the small factor comes from the RHS.
    md_test::for_each_denormal_mode([] {
        volatile double tiny = std::numeric_limits<double>::min();
        const double t = tiny;
        for (double sign : {-1., 1.}) {
            const Fixed<double, 2, 2> a{{1, sign * (3 * t), 0, 1}};
            const Fixed<double, 2> b{{2 * t, .25}};
            const auto [x, ok] = md::linalg::solve(a, b);
            ASSERT_TRUE(ok);
            EXPECT_EQ(x(0), (2 - sign * .75) * t);
            EXPECT_EQ(x(1), .25);
        }
        const Fixed<double, 2, 2> a{{1, .25, 0, 1}};
        const Fixed<double, 2, 2> b{{2 * t, 2, 3 * t, 3}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(0, 0), 1.25 * t);
        EXPECT_EQ(x(0, 1), 1.25);
        EXPECT_EQ(x(1, 0), 3 * t);
        EXPECT_EQ(x(1, 1), 3);
    });
}

TEST(Solve, PreserveTinyColumnBeforeSubstitution) {
    // Each equilibrated right-hand side is half a subnormal unit.
    // Subtraction recovers one full unit, even with binary64 long double.
    constexpr Fixed<double, 2, 2> a{{0x1p512, -0x1p511, 0x1p512, 0x1p511}};
    constexpr Fixed<double, 2> b{{0x1p-563, -0x1p-563}};
    constexpr auto x = md::linalg::solve(a, b);
    static_assert(x.second && x.first(0) == 0 && x.first(1) == -0x1p-1074);
    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    if (tiny != 0.) {
        const auto [y, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_EQ(y(0), 0.);
        EXPECT_EQ(y(1), -tiny);
    }
}

TEST(Solve, PreserveProductsBelowTheWorkingRange) {
    // Elimination creates -2^-1100, yet every nonzero solution entry
    // is normal. The coefficient matrix is close to the identity.
    constexpr Fixed<double, 3, 3> a{{1, 0x1p-500, 0, 0, 1, 0, 0x1p-600, 0, 1}};
    constexpr Fixed<double, 3> b{{0, 0x1p100, 0}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(result.second && result.first(2) == 0x1p-1000);
    md_test::for_cases(0x9134u, 32, [](auto &rng) {
        const int p = rng.integer(480, 600), q = rng.integer(600, 700);
        const auto sign = rng.integer(0, 1) ? 1. : -1.;
        const double u = std::ldexp(sign, -p), v = std::ldexp(1., -q);
        const Fixed<double, 3, 3> m{{1, u, 0, 0, 1, 0, v, 0, 1}};
        Fixed<double, 3> rhs{{0, std::ldexp(1., p + q - 1000), 0}};
        const auto [x, ok] = md::linalg::solve(m, rhs, rhs);
        ASSERT_TRUE(ok);
        EXPECT_EQ(x(2), sign * 0x1p-1000);
    });
}

TEST(Solve, PreserveTinyCoefficientsBeforeBackSubstitution) {
    // NumPy 2.3.5. A normwise check alone cannot see the missing x[0].
    constexpr Fixed<double, 2, 2> a{{1.e18, 1.e-307, 0., 1.e18}};
    constexpr Fixed<double, 2> b{{0., 1.e308}};
    constexpr auto solution = md::linalg::solve(a, b);
    static_assert(solution.second && solution.first(0) < 0.);
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_NEAR(x(0) / -1.e-35, 1., 1.e-12);
    EXPECT_NEAR(x(1) / 1.e290, 1., 1.e-12);

    // Magnitude alone would pivot on 10 rather than the independent row.
    constexpr Fixed<double, 3, 3> swap{
        {10., 1.e18, 1.e-307, 1., 0., 0., 0., 0., 1.}};
    constexpr Fixed<double, 3> rhs{{10., 1., 0.}};
    constexpr auto permuted = md::linalg::solve(swap, rhs);
    static_assert(permuted.second && permuted.first(0) == 1. &&
                  permuted.first(1) == 0. && permuted.first(2) == 0.);
}

TEST(Solve, AmplificationAcrossModeratePivots) {
    // NumPy 2.3.5 raises LinAlgError. All four scaled LU pivots exceed
    // the local small-pivot threshold, but 4*r3 == 3*r0 + 4*r1 + 4*r2.
    using M = Fixed<double, 4, 4>;
    using V = Fixed<double, 4>;
    constexpr M a{{4, 262144, 0, 0, 0, 4, 65536, 0, 0, 0, 1, 65536, 3, 196612,
                   65537, 65536}};
    static_assert(!md::linalg::solve(a, V{}).second);
    for (const V &b : {V{}, V{{0, 0, 0, 1}}, V{{4, 0, 0, 3}}}) {
        EXPECT_FALSE(md::linalg::solve(a, b).second);
        EXPECT_FALSE(md::linalg::solve<float>(a, b).second);
    }
}

TEST(Solve, MixedExponentsInOneColumn) {
    // NumPy 2.3.5. Multiplying 3*d by 0.5 before dividing by d loses a bit.
    constexpr auto d = std::numeric_limits<double>::denorm_min();
    constexpr Fixed<double, 2, 2> a{{d, 0, 0, .75}};
    constexpr Fixed<double, 2> b{{3 * d, 1.e308}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(result.second && result.first(0) == 3);
    const volatile double tiny = d;
    if (tiny == 0.) {
        return; // Some fast-math environments flush subnormals.
    }
    const auto [x, ok] = md::linalg::solve(a, b);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0), 3.);
    EXPECT_DOUBLE_EQ(x(1), 1.e308 / .75);
}

TEST(Solve, RowPermutationAndBinaryRescaling) {
    md_test::for_cases(0x517eu, 96, [](auto &rng) {
        using V = Fixed<double, 4>;
        Fixed<double, 4, 4> a{};
        V expected{}, b{};
        const int shift = rng.integer(0, 3);
        for (int j = 0; j < 4; ++j) {
            expected(j) = rng.integer(-9, 9);
        }
        // A strictly dominant matrix, permuted and scaled by rows.
        // All terms in the construction of b are exactly representable.
        for (int i = 0; i < 4; ++i) {
            const int exponent = rng.integer(-980, 980);
            for (int j = 0; j < 4; ++j) {
                const int v = (i + shift) % 4 == j ? 16 : rng.integer(-3, 3);
                a(i, j) = std::ldexp(double(v), exponent);
                b(i) += a(i, j) * expected(j);
            }
        }
        const auto [x, valid] = md::linalg::solve(a, b, b);
        ASSERT_TRUE(valid);
        EXPECT_MD_NEAR(x, expected, 1.e-12);
    });
}

TEST(Solve, LargeEliminationGrowthPreservesVariableOrder) {
    // NumPy 2.3.5. In the scaled Wilkinson family the last column of U
    // grows as (1 + c)^(n-1) even though the inverse stays small.
    const auto check = [](int n, double c, auto scale, auto value) {
        md::tensor<double, md::dims<2>> a(n, n);
        md::tensor<double, md::dims<1>> b(n), expected(n);
        for (int i = 0; i < n; ++i) {
            expected(i) = value();
        }
        for (int i = 0; i < n; ++i) {
            const auto factor = scale(i);
            b(i) = 0;
            for (int j = 0; j < n; ++j) {
                const double v = i == j || j == n - 1 ? 1. : i > j ? -c : 0.;
                a(i, j) = factor * v;
                b(i) += a(i, j) * expected(j);
            }
        }
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_MD_NEAR(x, expected, 1.e-11);
        for (int i = 0; i < n; ++i) {
            long double residual = -b(i);
            for (int j = 0; j < n; ++j) {
                residual += static_cast<long double>(a(i, j)) * x(j);
            }
            EXPECT_LT(std::abs(residual / a(i, i)), 1.e-10L);
        }
    };
    check(64, 15. / 16, [](int i) { return i ? 2. : 1.; }, [] { return 1; });
    md_test::for_cases(0x5711u, 32, [&](auto &rng) {
        constexpr int sizes[]{32, 48, 56, 64, 80};
        const int n = sizes[rng.integer(0, 4)];
        const double c = 1. - std::ldexp(1., -rng.integer(3, 5));
        check(
            n, c, [&](int) { return std::ldexp(1., rng.integer(-24, 24)); },
            [&] { return rng.integer(-4, 4); });
    });
}

TEST(Solve, CombiningAndPermutingRightHandSidesPreservesEachSolution) {
    // NumPy 2.3.5. Cancellation in row 1 makes this a sensitive check
    // that a second, very large column cannot change the factorization.
    constexpr Fixed<double, 3, 3> a{{5, 0, 0, 3, 5, 1, 0, 0, 1}};
    const auto check = [&](double s, double large) {
        using V = Fixed<double, 3>;
        const V b{{25 * s, 15 * s, -5}}, h{{0, 0, large}};
        const auto [x, ok] = md::linalg::solve(a, b);
        const auto [y, valid] = md::linalg::solve(a, h);
        ASSERT_TRUE(ok && valid);
        EXPECT_EQ(x(0), 5 * s);
        EXPECT_EQ(x(1), 1.); // Check the cancellation itself in both FMA modes.
        EXPECT_EQ(x(2), -5);
        EXPECT_NEAR(y(1) / large, -.2, 1.e-15);
        for (int col : {0, 1}) {
            Fixed<double, 3, 2> rhs{};
            for (int i = 0; i < 3; ++i) {
                rhs(i, col) = b(i);
                rhs(i, 1 - col) = h(i);
            }
            const auto [z, success] = md::linalg::solve(a, rhs, rhs);
            ASSERT_TRUE(success);
            for (int i = 0; i < 3; ++i) {
                EXPECT_DOUBLE_EQ(z(i, col), x(i));
                EXPECT_DOUBLE_EQ(z(i, 1 - col), y(i));
            }
        }
    };
    check(0x1p64, 0x1p1021);
    md_test::for_cases(0x71d5u, 64, [&](auto &rng) {
        const double s = std::ldexp(1., rng.integer(48, 80));
        const double h = std::ldexp(1., rng.integer(1021, 1023));
        check(s, rng.integer(0, 1) ? h : -h);
    });
}

TEST(Solve, RefineZeroComponentsAfterCompletePivoting) {
    // NumPy 2.3.5. Growth in W must not invalidate the independent B
    // block. The first equation of B contains only zero components of x.
    const auto check = [](int n, double c, double y, int shift) {
        md::tensor<double, md::dims<2>> a(n + 3, n + 3);
        md::tensor<double, md::dims<1>> b(n + 3);
        const int off = shift ? 3 : 0;
        const int p = shift ? 0 : n;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(off + i, off + j) = i == j || j == n - 1 ? 1.
                                      : i > j              ? -c
                                                           : 0.;
            }
        }
        constexpr double block[]{-1, 0, -2, 4, 0, 1, 1, 2, -4};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a(p + i, p + j) = block[i * 3 + j];
            }
        }
        b(p + 2) = 2 * y;
        const auto [x, ok] = md::linalg::solve(a, b, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n + 3; ++i) {
            EXPECT_NEAR(x(i) / y, i == p + 1 ? 1. : 0., 1.e-12);
        }
    };
    check(24, 1., 3., 0);
    md_test::for_cases(0x2616u, 48, [&](auto &rng) {
        const int n = rng.integer(23, 40);
        const double c = rng.integer(14, 16) / 16.;
        const double y = std::ldexp(3., rng.integer(-100, 100));
        check(n, c, y, rng.integer(0, 1));
    });
}

TEST(Solve, IndependentRowsPreserveCancellationWithinOneRhs) {
    // With s a power of two the exact solution is [s, 0, h]. NumPy
    // 2.3.5 keeps x[1] invariant but its BLAS also incurs cancellation.
    constexpr Fixed<double, 3, 3> a{{5, 0, 0, 3, 5, 0, 0, 0, 1}};
    constexpr Fixed<double, 3> b{{5 * 0x1p64, 3 * 0x1p64, 0x1p1020}};
    constexpr auto solution = md::linalg::solve(a, b);
    static_assert(solution.second && solution.first(1) == 0.);
    md_test::for_cases(0xc011u, 64, [&](auto &rng) {
        const double s = std::ldexp(1., rng.integer(40, 100));
        const double h = std::ldexp(1., rng.integer(1018, 1023));
        for (const double last : {1., h, -h}) {
            const Fixed<double, 3> rhs{{5 * s, 3 * s, last}};
            const auto [x, valid] = md::linalg::solve(a, rhs);
            ASSERT_TRUE(valid);
            EXPECT_MD_EQ(x, (Fixed<double, 3>{{s, 0., last}}));
        }
        // A second independent extreme can force wider exponents. It
        // must not change the precision of the first two equations.
        constexpr Fixed<double, 4, 4> block{
            {5, 0, 0, 0, 3, 5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
        constexpr double small = 0x1p-1022;
        const Fixed<double, 4> both{{5 * s, 3 * s, h, small}};
        const auto [mixed, ok] = md::linalg::solve(block, both);
        ASSERT_TRUE(ok);
        EXPECT_MD_EQ(mixed, (Fixed<double, 4>{{s, 0., h, small}}));
    });
}

TEST(Solve, RefinementKeepsIndependentZeroEquations) {
    // NumPy 2.3.5. Multiplying one column by three must only scale
    // its solution. Elimination growth in W must not affect that block.
    const auto check = [](int n, double k) {
        md::tensor<double, md::dims<2>> a(n + 3, n + 3);
        md::tensor<double, md::dims<1>> b(n + 3);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(i, j) = i == j || j == n - 1 ? 1 : i > j ? -1 : 0;
            }
        }
        constexpr double block[]{0, 0, 4, 0, 4, 1, -3, -1, -5};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                a(n + i, n + j) = block[3 * i + j];
            }
        }
        b(n + 2) = -3 * k;
        const auto [x, ok] = md::linalg::solve(a, b, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n + 3; ++i) {
            EXPECT_NEAR(x(i) / k, i == n ? 1. : 0., 1.e-13);
        }
    };
    check(16, 3.);
    md_test::for_cases(0xc081u, 32, [&](auto &rng) {
        const auto n = rng.integer(14, 30);
        const auto k = std::ldexp(3., rng.integer(-100, 100));
        check(n, k);
    });
}

TEST(Solve, SubstitutionHasRoomForGrowthAndTinyProducts) {
    // The RHS is a multiple of the last column. The exact solution
    // is finite even when the unscaled forward solve overflows.
    const auto check = [](int n, double k) {
        md::tensor<double, md::dims<2>> w(n, n);
        md::tensor<double, md::dims<1>> b(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                w(i, j) = i == j || j == n - 1 ? 1 : i > j ? -1 : 0;
            }
            b(i) = k;
        }
        const auto [x, ok] = md::linalg::solve(w, b);
        ASSERT_TRUE(ok);
        for (int i = 0; i < n; ++i) {
            EXPECT_EQ(x(i), i == n - 1 ? k : 0.);
        }
    };
    check(7, 0x1p1023);
    md_test::for_cases(0xc082u, 32, [&](auto &rng) {
        const auto n = rng.integer(7, 18);
        const auto k = std::ldexp(1., rng.integer(1014, 1023));
        check(n, k);
    });

    // NumPy 2.3.5. The tiny coefficient times a normal solution is
    // representable even though a common downscale loses the product.
    constexpr Fixed<double, 3, 3> a{{1, 0x1p-900, 0, 0, 1, 0, 0, 0, 1}};
    constexpr Fixed<double, 3> b{{0, 0x1p-172, 0x1p1021}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(result.second && result.first(0) == -0x1p-1072);
    const volatile double tiny = std::numeric_limits<double>::denorm_min();
    if (tiny != 0.) {
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_MD_EQ(x, (Fixed<double, 3>{{-0x1p-1072, b(1), b(2)}}));
    }
}

TEST(Solve, LargestFiniteColumnSurvivesSubstitution) {
    // b is a multiple of the last column. NumPy 2.3.5 (local LAPACK)
    // overflows at max(), but the solution is exactly representable.
    constexpr Fixed<double, 4, 4> a{
        {1, -1, 1, 1, 1, 1, 0, 0, 1, 0, -1, -1, 1, 0, 0, -1}};
    constexpr double top = std::numeric_limits<double>::max();
    constexpr Fixed<double, 4> b{{top, 0., -top, -top}};
    constexpr auto ref = md::linalg::solve(a, b);
    static_assert(ref.second && ref.first(3) == top);
    md_test::for_cases(0x9131u, 32, [&](auto &rng) {
        const double k = rng.integer(0, 1) ? top : -top;
        const int col = rng.integer(0, 1);
        const int shift = rng.integer(1, 32);
        Fixed<double, 4, 2> rhs{};
        for (int i = 0; i < 4; ++i) {
            rhs(i, col) = k * a(i, 3);
            rhs(i, 1 - col) = std::ldexp(rhs(i, col), -shift);
        }
        const auto [x, ok] = md::linalg::solve(a, rhs, rhs);
        ASSERT_TRUE(ok);
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(x(i, col), i == 3 ? k : 0.);
            EXPECT_EQ(x(i, 1 - col), i == 3 ? std::ldexp(k, -shift) : 0.);
        }
    });
}

TEST(Solve, RefineSensitiveColumnFromOriginalEquations) {
    // NumPy 2.3.5, d = 2^-46. The stored RHS equals the row sums.
    // A conventional residual can round to zero before convergence.
    const auto check = [](double d, double scale) {
        const Fixed<double, 2, 2> a{{3., 3. + d, 4., 4.}};
        const Fixed<double, 2> b{{(6. + d) * scale, 8. * scale}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_MD_EQ(x, (Fixed<double, 2>{{scale, scale}}));
    };
    check(0x1p-46, 1.);
    md_test::for_cases(0x9132u, 32, [&](auto &rng) {
        const double d = std::ldexp(1., -rng.integer(30, 46));
        check(d,
              std::ldexp(rng.integer(0, 1) ? 1. : -1., rng.integer(-40, 40)));
    });
}

} // namespace
