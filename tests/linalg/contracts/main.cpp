/**
 * @file
 * @brief Regression checks for factorization shapes and contraction dtypes.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"
#include "tests/common/property.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/full.hpp"
#include "mdtensor/linalg/linalg.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace la = md::linalg;

template <typename T, std::size_t... N>
using Fixed = md::tensor<T, md::extents<std::size_t, N...>>;

template <typename M>
concept has_inv = requires(const M &a) { la::inv(a); };

template <typename M>
concept has_cholesky = requires(const M &a) { la::cholesky(a); };

template <typename M, typename B>
concept has_solve = requires(const M &a, const B &b) { la::solve(a, b); };

TEST(FactorizationShape, StaticExtents) {
    using Square = Fixed<double, 2, 2>;
    using Rect = Fixed<double, 2, 3>;
    using Vec = Fixed<double, 2>;
    static_assert(!has_inv<Rect> && !has_cholesky<Rect>);
    static_assert(!has_inv<Vec> && !has_cholesky<Vec>);
    static_assert(!has_solve<Rect, Vec> && !has_solve<Vec, Vec>);
    static_assert(!has_solve<Square, Fixed<double, 3>>);
    static_assert(!has_solve<Square, Fixed<double, 4, 3, 1>>);
    static_assert(!has_solve<Square, double>);
    static_assert(has_solve<Square, Rect>);
    static_assert(has_solve<Fixed<double, 4, 2, 2>, Vec>);
    static_assert(has_inv<Square> && has_cholesky<Square>);
}

TEST(FactorizationShape, RejectBeforeWriting) {
    // NumPy 2.3.5 requires square A and matching RHS rows. Shape errors
    // are separate from the per-matrix numerical validity flag.
    using Matrix = md::tensor<double, md::dims<2>>;
    using Vector = md::tensor<double, md::dims<1>>;
    const Matrix rect{{4., 0., 8., 0., 9., 7.}, 2, 3};
    const Matrix a{{4., 0., 0., 9.}, 2, 2};
    const Vector b{{4., 18.}, 2};
    auto out = md::full(rect.extents(), 33.);
    auto x = md::full(b.extents(), 33.);
    EXPECT_THROW((void)la::inv(rect, out), std::invalid_argument);
    EXPECT_MD_EQ(out, 33.);
    EXPECT_THROW((void)la::cholesky(rect, true, out), std::invalid_argument);
    EXPECT_MD_EQ(out, 33.);
    EXPECT_THROW((void)la::solve(rect, b, x), std::invalid_argument);
    EXPECT_MD_EQ(x, 33.);
    for (std::size_t rows : {1u, 3u}) {
        const auto rhs = md::full(rows, 4.);
        auto result = md::full(rows, 33.);
        EXPECT_THROW((void)la::solve(a, rhs, result), std::invalid_argument);
        EXPECT_MD_EQ(result, 33.);
        const auto batch = md::full(md::dims<3>{2, rows, 3}, 4.);
        auto dst = md::full(batch.extents(), 33.);
        EXPECT_THROW((void)la::solve(a, batch, md::noalias(dst)),
                     std::invalid_argument);
        EXPECT_MD_EQ(dst, 33.);
    }
}

TEST(FactorizationShape, RhsColumnCountUsesItsOwnIndexType) {
    const md::tensor<double, md::extents<std::uint8_t, 1, 1>> a{{2.}};
    const auto rhs = md::full(md::dims<2>{1, 257}, 4.);
    auto out = md::full(rhs.extents(), 33.);
    const auto [result, ok] = la::solve(a, rhs, out);
    ASSERT_TRUE(ok);
    EXPECT_EQ(result.data_handle(), out.data());
    EXPECT_MD_EQ(out, 2.);
}

template <typename D, typename A, typename B>
concept can_matmul = requires(const A &a, const B &b) {
    md::matmul<D>(a, b);
};

template <typename D, typename A, typename B>
concept can_matvec = requires(const A &a, const B &b) {
    md::matvec<D>(a, b);
};

template <typename D, typename A, typename B>
concept can_vecmat = requires(const A &a, const B &b) {
    md::vecmat<D>(a, b);
};

template <typename A, typename B, typename Out = std::nullopt_t>
concept has_dot = requires(const A &a, const B &b, Out &&out) {
    md::dot(a, b, std::forward<Out>(out));
};

template <typename A, typename B, typename Out>
concept has_matmul_out = requires(const A &a, const B &b, Out &&out) {
    md::matmul(a, b, std::forward<Out>(out));
};

template <typename T> struct Wrapper {
    T values;
    auto to_mdspan() { return values.to_mdspan(); }
    auto to_mdspan() const { return values.to_mdspan(); }
};

TEST(Contraction, RejectImpossibleStaticShapesInConstraints) {
    using M = Fixed<float, 2, 3>;
    using V = Fixed<float, 3>;
    using W = Fixed<float, 2>;
    using A = Fixed<float, 4, 2, 3>;
    using B = Fixed<float, 5, 3, 2>;
    static_assert(!can_matmul<void, M, W> && !can_matmul<void, V, M>);
    static_assert(!can_matvec<void, V, V> && !can_vecmat<void, V, V>);
    static_assert(!can_matvec<void, M, W> && !can_vecmat<void, V, M>);
    static_assert(!can_matmul<void, A, B> && !has_dot<M, W>);
    static_assert(!can_matmul<void, M, float> && has_dot<M, float>);
    static_assert(can_matvec<void, M, Fixed<float, 5, 3>>);
    static_assert(can_vecmat<void, Fixed<float, 5, 2>, M>);
    static_assert(has_dot<A, B, Fixed<float, 4, 2, 5, 2> &>);
    static_assert(!has_dot<A, B, Fixed<float, 4, 5, 2, 2> &>);
    static_assert(!has_matmul_out<M, V, V &> && !has_dot<float, M, V &>);
    static_assert(has_matmul_out<M, V, W &> && has_dot<V, V, float &>);
}

TEST(Contraction, MatmulOutputCannotExpandTheInputBatch) {
    // NumPy 2.3.5 broadcasts (1,2,2) to an out batch of four. Here the
    // operands alone determine the result shape, even with a dynamic out.
    using Batch = Fixed<std::int32_t, 1, 2, 2>;
    using Expanded = Fixed<std::int32_t, 4, 2, 2>;
    static_assert(has_matmul_out<Batch, Batch, Batch &>);
    static_assert(!has_matmul_out<Batch, Batch, Expanded &>);
    const Batch x{{2, 2, 2, 2}};
    auto out = md::full(md::dims<3>{4, 2, 2}, std::int32_t{-1});
    EXPECT_THROW((void)md::matmul(x, x, out), std::invalid_argument);
    EXPECT_MD_EQ(out, -1);
    Batch exact{};
    EXPECT_MD_EQ(md::matmul(x, x, exact), 8);
}

TEST(Contraction, DotWiderOutputOnlyChangesStorage) {
    // NumPy 2.3.5 requires an int32 out. We also allow a double buffer,
    // while preserving the modular int32 product and accumulation.
    using Batch = Fixed<std::int32_t, 1, 2, 2>;
    using Wide = Fixed<double, 1, 2, 1, 2>;
    static_assert(has_dot<Batch, Batch, Wide &>);
    const Batch x{{50000, 50000, 50000, 50000}};
    Wide out{};
    const auto result = md::dot(x, x, out);
    EXPECT_EQ(result.data_handle(), out.data());
    EXPECT_MD_EQ(out, 705032704.);
    EXPECT_MD_EQ(md::dot<double>(x, x, out), 5000000000.);
}

TEST(Contraction, FloatCancellationBeforeFinalRounding) {
    // NumPy 2.3.5 (local BLAS) returns zero for the float32 dot with
    // ones. With twos it returns NaN from overflowing products. Widening
    // the products as well as the sum preserves exact cancellation in both.
    constexpr Fixed<float, 4> x{{2e38f, 2e38f, -2e38f, -2e38f}};
    constexpr Fixed<float, 4> ones{{1, 1, 1, 1}};
    static_assert(std::is_same_v<decltype(md::dot(x, ones)), float>);
    static_assert(md::dot(x, ones) == 0.f);
    EXPECT_EQ(md::matmul(x, ones), 0.f);
    const Fixed<float, 1, 4> a{{2e38f, 2e38f, -2e38f, -2e38f}};
    const Fixed<float, 4, 1> b{{2, 2, 2, 2}};
    EXPECT_EQ(md::matmul(a, b)(0, 0), 0.f);
    EXPECT_EQ(md::matvec(a, ones)(0), 0.f);
    EXPECT_EQ(md::vecmat(x, b)(0), 0.f);
}

struct ReadOnlyEntry {
    double value;
    constexpr explicit ReadOnlyEntry(double x) : value(x) {}
    ReadOnlyEntry(const ReadOnlyEntry &) = delete;
    constexpr operator const double &() const { return value; }
};

template <bool by_value> struct ProductReader {
    using offset_policy = ProductReader;
    using element_type = const double;
    using reference = std::conditional_t<by_value, double, const ReadOnlyEntry &>;
    using data_handle_type = const ReadOnlyEntry *;
    constexpr reference access(data_handle_type p, std::size_t i) const {
        return p[i];
    }
    constexpr data_handle_type offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

TEST(Contraction, PreserveAccessorValuesAndReferences) {
    // Exercise the function bodies. A requires-expression alone cannot
    // detect an accidental copy in the row and column lambdas.
    const ReadOnlyEntry data[]{ReadOnlyEntry(1), ReadOnlyEntry(2),
                               ReadOnlyEntry(3), ReadOnlyEntry(4)};
    const auto check = [&]<bool by_value>() {
        using Shape = md::extents<std::size_t, 2, 2>;
        using View = md::core::mdspan<const double, Shape,
                                       md::core::stdex::layout_right,
                                       ProductReader<by_value>>;
        const View a(data, typename View::mapping_type{},
                     ProductReader<by_value>{});
        const Fixed<double, 2> v{{1., 1.}};
        const Fixed<double, 2, 2> square{{7., 10., 15., 22.}};
        Fixed<double, 2> out{};
        Fixed<double, 2, 2> matrix{};
        EXPECT_MD_EQ(md::matvec(a, v, md::noalias(out)),
                     (Fixed<double, 2>{{3., 7.}}));
        EXPECT_MD_EQ(md::vecmat(v, a, md::noalias(out)),
                     (Fixed<double, 2>{{4., 6.}}));
        EXPECT_MD_EQ(md::matmul(a, a, md::noalias(matrix)), square);
        EXPECT_MD_EQ(md::dot(a, a, md::noalias(matrix)), square);
    };
    check.template operator()<false>();
    check.template operator()<true>();
}

TEST(Contraction, ConstantMatmulWithinDefaultStepBudget) {
    // Keep ordinary products inexpensive during constant evaluation.
    constexpr auto a = md::full(md::extents<std::size_t, 20, 20>{}, 2.);
    constexpr auto square = md::matmul(a, a);
    static_assert(square(0, 0) == 80. && square(19, 19) == 80.);
}

TEST(Contraction, FusedUpdatesCannotHideProductOverflow) {
    // NumPy 2.3.5 BLAS may lose the small term in this order. All four
    // kernels should recover it when the middle product overflows.
    constexpr double m = std::numeric_limits<double>::max();
    constexpr Fixed<double, 4> x{{-m, m, 1., -m}}, y{{1., 2., 1., 1.}};
    static_assert(md::dot(x, y) == 1.);
    md_test::for_cases(0xfd08u, 48, [](auto &rng) {
        const double sign = rng.integer(0, 1) ? 1. : -1.;
        const double peak = sign * std::numeric_limits<double>::max();
        const double t = rng.integer(-100, 100);
        const double w = rng.integer(-9, 9);
        const Fixed<double, 4> left{{-peak, peak, t, -peak}};
        const Fixed<double, 4> right{{1., 2., w, 1.}};
        const Fixed<double, 1, 4> row{{-peak, peak, t, -peak}};
        const Fixed<double, 4, 1> col{{1., 2., w, 1.}};
        EXPECT_EQ(md::dot(left, right), t * w);
        EXPECT_EQ(md::matvec(row, right)(0), t * w);
        EXPECT_EQ(md::vecmat(left, col)(0), t * w);
        EXPECT_EQ(md::matmul(row, col)(0, 0), t * w);
    });
}

TEST(Contraction, DoubleRecoversOverflowingProductsAndPartialSums) {
    // NumPy 2.3.5 (local BLAS) returns max and 0 respectively. A fused
    // multiply-add alone fixes only the first example.
    constexpr double m = std::numeric_limits<double>::max();
    constexpr Fixed<double, 2> x{{-m, m}}, y{{1., 2.}};
    constexpr Fixed<double, 16> terms{{m, m, -m, -m}};
    constexpr Fixed<double, 16> ones{{1, 1, 1, 1, 1, 1, 1, 1,
                                     1, 1, 1, 1, 1, 1, 1, 1}};
    static_assert(md::dot(x, y) == m);
    static_assert(md::matmul(terms, ones) == 0.);
    EXPECT_EQ(md::dot(x, y), m);
    EXPECT_EQ(md::dot(terms, ones), 0.);

    const Fixed<double, 1, 16> row{{m, m, -m, -m}};
    const Fixed<double, 16, 1> col{{1, 1, 1, 1, 1, 1, 1, 1,
                                    1, 1, 1, 1, 1, 1, 1, 1}};
    EXPECT_EQ(md::matvec(row, ones)(0), 0.);
    EXPECT_EQ(md::vecmat(terms, col)(0), 0.);
    EXPECT_EQ(md::matmul(row, col)(0, 0), 0.);
}

TEST(Contraction, DoubleCancellationPreservesSmallTerms) {
    // The two outer products cancel exactly, even if each exceeds
    // binary64 range. Scaling every product alike could lose the middle.
    md_test::for_cases(0xd078u, 96, [](auto &rng) {
        const double m = std::numeric_limits<double>::max();
        const double large = m / rng.integer(1, 128);
        const double scale = m / rng.integer(1, 128);
        const double tail = rng.integer(-16, 16) * 0x1p-900;
        const double weight = rng.integer(-8, 8);
        const Fixed<double, 3> x{{large, tail, -large}};
        const Fixed<double, 3> y{{scale, weight, scale}};
        const Fixed<double, 1, 3> row{{large, tail, -large}};
        const Fixed<double, 3, 2> cols{{scale, 2, weight, 1, scale, -2}};
        const double expected = tail * weight;
        EXPECT_EQ(md::dot(x, y), expected);
        EXPECT_EQ(md::matvec(row, y)(0), expected);
        EXPECT_EQ(md::vecmat(x, cols)(0), expected);
        const auto mm = md::matmul(row, cols);
        EXPECT_EQ(mm(0, 0), expected);
        EXPECT_EQ(mm(0, 1), 4 * large);
    });
}

TEST(Contraction, NonfiniteDoubleInputsRetainNativeSemantics) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr Fixed<double, 2> x{{-inf, 1}}, y{{1, 1}};
    static_assert(md::dot(x, y) == -inf);
    EXPECT_EQ(md::dot(x, y), -inf);
    const Fixed<double, 2> mixed{{inf, -inf}}, z{{nan, 1}};
    EXPECT_MD_EQ_NAN(md::dot(mixed, y), nan);
    EXPECT_MD_EQ_NAN(md::dot(z, y), nan);
}

TEST(Contraction, FloatRoundsOperandsAndResultEvenWithDoubleOutput) {
    // 2^24 + 1 rounds down in float. Converting after the sum instead
    // of before each product would leave a spurious unit in the first row.
    const Fixed<double, 2, 2> a{{16777217., -16777216., 16777216., 1.}};
    Fixed<double, 2> v{{1., 1.}}, out{};
    static_cast<void>(md::dot<float>(a, v, out));
    EXPECT_EQ(out(0), 0.);
    EXPECT_EQ(out(1), 16777216.);
    // The second row still needs the original v(0).
    static_cast<void>(md::matvec<float>(a, v, v));
    EXPECT_EQ(v(0), 0.);
    EXPECT_EQ(v(1), 16777216.);
}

TEST(Contraction, OppositeFloatProductsPreserveExactMiddleTerm) {
    // All three terms and their partial sums fit exactly in double.
    // Generate strided columns with a second independent dot product.
    md_test::for_cases(0xd074u, 64, [](auto &rng) {
        const float large = 0x1p27f * rng.integer(1, 16);
        const float small = rng.integer(-16, 16);
        const float weight = rng.integer(1, 16);
        const float scale = rng.integer(-16, 16);
        const Fixed<float, 3> x{{large, small, -large}};
        const Fixed<float, 3> y{{weight, scale, weight}};
        const Fixed<float, 1, 3> row{{large, small, -large}};
        const Fixed<float, 3, 2> cols{{weight, 1, scale, 1, weight, 1}};
        const float expected = small * scale;
        EXPECT_EQ(md::dot(x, y), expected);
        EXPECT_EQ(md::matvec(row, y)(0), expected);
        const auto vm = md::vecmat(x, cols);
        const auto mm = md::matmul(row, cols);
        EXPECT_EQ(vm(0), expected);
        EXPECT_EQ(vm(1), small);
        EXPECT_EQ(mm(0, 0), expected);
        EXPECT_EQ(mm(0, 1), small);
    });
}

TEST(Contraction, FloatMatvecIndependentRowsAndRemainders) {
    constexpr Fixed<float, 5, 3> a{{0x1p28f, 1, -0x1p28f, 0, 2, 0, 0, 3,
                                   0, 0, 4, 0, 0x1p28f, 5, -0x1p28f}};
    constexpr Fixed<float, 3> ones{{1, 1, 1}};
    constexpr Fixed<float, 5> expected{{1, 2, 3, 4, 5}};
    STATIC_ASSERT_MD_EQ(md::matvec(a, ones), expected);

    md_test::for_cases(0x4d56u, 96, [](auto &rng) {
        const int n = rng.integer(3, 23);
        auto storage = md::full(md::dims<2>{n, n}, 0.);
        auto matrix = md::transpose(storage);
        auto v = md::full(n, 1.f);
        auto reference = md::full(n, 0.f);
        for (int j = 1; j < n - 1; j++) {
            v(j) = rng.integer(-8, 8);
        }
        for (int i = 0; i < n; i++) {
            // The extra unit is lost at operand conversion. All remaining
            // products and partial sums are exactly representable in double.
            matrix(i, 0) = 0x1p28 + 1;
            matrix(i, n - 1) = -0x1p28;
            for (int j = 1; j < n - 1; j++) {
                matrix(i, j) = rng.integer(-8, 8);
            }
            double sum = 0;
            for (int j = 0; j < n; j++) {
                sum += static_cast<float>(matrix(i, j)) * double(v(j));
            }
            reference(i) = static_cast<float>(sum);
        }
        EXPECT_MD_EQ(md::matvec<float>(matrix, v, v), reference);
    });
}

TEST(Contraction, RequireExplicitViewsAndWritableOutputs) {
    using M = Fixed<float, 2, 2>;
    using V = Fixed<float, 2>;
    using I = Fixed<int, 2>;
    static_assert(!has_dot<Wrapper<M>, V> && !has_dot<M, Wrapper<V>>);
    static_assert(!has_dot<M, V, Wrapper<V> &>);
    static_assert(!has_matmul_out<M, V, Wrapper<V> &>);
    static_assert(!has_matmul_out<M, V, I &> && !has_dot<M, V, I &>);
    static_assert(!has_matmul_out<M, V, V> && !has_dot<M, V, const V &>);
    const Wrapper<M> a{M{{1, 2, 3, 4}}};
    const V b{{0, 1}}, expected{{2, 4}};
    Wrapper<V> out{};
    EXPECT_MD_EQ(md::dot(a.to_mdspan(), b, md::noalias(out.to_mdspan())),
                 expected);
    EXPECT_MD_EQ(md::matmul(a.to_mdspan(), b, md::always_copy(out.to_mdspan())),
                 expected);
}

TEST(Contraction, CheckEachOperandBeforeDispatch) {
    // NumPy 2.3.5 uses same_kind for explicit matrix product dtypes.
    using M = Fixed<float, 2, 2>;
    using V = Fixed<float, 2>;
    using I = Fixed<int, 2, 2>;
    using J = Fixed<int, 2>;
    static_assert(!can_matmul<int, M, I> && !can_matmul<int, I, M>);
    static_assert(!can_matmul<int, V, V> && !can_matmul<int, M, J>);
    static_assert(!can_matmul<int, J, M> && !can_matmul<unsigned, I, I>);
    static_assert(!can_matvec<int, M, J> && !can_matvec<int, I, V>);
    static_assert(!can_vecmat<int, V, I> && !can_vecmat<int, J, M>);
    static_assert(can_matmul<float, I, M> && can_matmul<void, V, V>);
    static_assert(can_matvec<double, M, J> && can_vecmat<float, J, M>);
    constexpr M x{{1.75f, 0, 0, 1}}, scale{{2, 0, 0, 2}};
    static_assert(md::matmul(x, scale)(0, 0) == 3.5f);
}

TEST(Contraction, DotValidatesExplicitIntegralConversionBeforeWrites) {
    static_assert(md::dot<int>(2.9, 3.9) == 6);
    const Fixed<float, 2> v{{1.f, std::numeric_limits<float>::quiet_NaN()}};
    Fixed<int, 2> out{{4, 5}};
    EXPECT_THROW((void)md::dot<int>(2, v, out), std::invalid_argument);
    EXPECT_EQ(out(0), 4);
    EXPECT_EQ(out(1), 5);
    EXPECT_THROW((void)md::dot<int>(v, v), std::invalid_argument);
    EXPECT_THROW((void)md::dot<int>(1., 2147483648.), std::invalid_argument);
}

constexpr bool modular_contractions(std::int32_t x) {
    // NumPy 2.3.5, int32. The first case overflows in the product and
    // the second only in the sum of two representable products.
    using I = std::int32_t;
    const Fixed<I, 1, 1> m{{x}};
    const Fixed<I, 1> v{{x}};
    constexpr I product = -1794967296;
    const Fixed<I, 1, 2> row{{std::numeric_limits<I>::max(), 1}};
    const Fixed<I, 2, 1> col{{1, 1}};
    const Fixed<I, 2> ones{{1, 1}};
    constexpr I sum = std::numeric_limits<I>::min();
    return md::dot(m, m)(0, 0) == product &&
           md::matmul(m, m)(0, 0) == product &&
           md::matvec(m, v)(0) == product && md::vecmat(v, m)(0) == product &&
           md::matmul(row, col)(0, 0) == sum && md::matvec(row, ones)(0) == sum &&
           md::vecmat(ones, md::transpose(row))(0) == sum;
}

TEST(Contraction, ModularProductsAndSums) {
    static_assert(modular_contractions(50000));
    EXPECT_TRUE(modular_contractions(50000));

    constexpr Fixed<std::uint16_t, 1, 1> u{{65535}};
    static_assert(md::matmul(u, u)(0, 0) == 1);
    constexpr Fixed<bool, 1, 2> b{{true, true}};
    static_assert(md::matmul(b, md::transpose(b))(0, 0));
    static_assert(md::matmul<int>(b, md::transpose(b))(0, 0) == 2);
}

TEST(Norm, SimdSupportsStridesEmptyAxesAndOverlap) {
    constexpr auto simd = md::Backend::SIMD;
    Fixed<double, 2, 2> a{{3., 0., 4., 5.}};
    EXPECT_MD_EQ((la::norm<void, simd>(md::transpose(a))), 5.);
    const auto empty = md::full(md::dims<2>{2, 0}, 0.);
    EXPECT_MD_EQ((la::norm<void, simd>(empty)), 0.);
    auto dst = md::submdspan(a, 1, md::full_extent);
    const auto expected = la::norm(a);
    static_cast<void>(la::norm<void, simd>(a, dst));
    EXPECT_MD_NEAR(dst, expected, 1e-14);
}
} // namespace
