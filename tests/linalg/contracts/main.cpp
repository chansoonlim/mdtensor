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

#include <bit>
#include <cfenv>
#include <cmath>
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

struct WideFloatReader {
    using element_type = const float;
    using reference = double;
    using data_handle_type = const double *;
    using offset_policy = WideFloatReader;

    double access(const double *p, std::size_t i) const { return p[i]; }
    const double *offset(const double *p, std::size_t i) const { return p + i; }
};

TEST(FactorizationShape, DeclaredDtypePrecedesPromotionAndAliasing) {
    // NumPy 2.3.5 sees identical rows after conversion to float32.
    using E = md::extents<std::size_t, 2, 2>;
    using V = md::mdspan<const float, E, md::core::stdex::layout_right,
                         WideFloatReader>;
    const double data[]{1., 1., 1., 1. + 0x1p-25};
    const V a(data, V::mapping_type{}, WideFloatReader{});
    const Fixed<double, 2> b{{0., 1.}};
    Fixed<double, 2> x{};
    Fixed<double, 2, 2> inverse{};
    EXPECT_FALSE(la::solve<double>(a, b).second);
    EXPECT_FALSE(la::inv<double>(a).second);
    const auto check = [&]<md::AliasMode mode>() {
        EXPECT_FALSE(la::solve<double>(a, b, md::with_alias_mode<mode>(x)).second);
        EXPECT_FALSE(la::inv<double>(a, md::with_alias_mode<mode>(inverse)).second);
    };
    check.template operator()<md::AliasMode::AUTO>();
    check.template operator()<md::AliasMode::NO_ALIAS>();
    check.template operator()<md::AliasMode::ALWAYS_COPY>();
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
concept can_matmul = requires(const A &a, const B &b) { md::matmul<D>(a, b); };

template <typename D, typename A, typename B>
concept can_matvec = requires(const A &a, const B &b) { md::matvec<D>(a, b); };

template <typename D, typename A, typename B>
concept can_vecmat = requires(const A &a, const B &b) { md::vecmat<D>(a, b); };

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

template <class T> struct ReadOnlyEntry {
    T value;
    constexpr explicit ReadOnlyEntry(T x) : value(x) {}
    ReadOnlyEntry(const ReadOnlyEntry &) = delete;
    constexpr operator const T &() const { return value; }
};

template <class T, bool by_value> struct ProductReader {
    using offset_policy = ProductReader;
    using element_type = const T;
    using reference = std::conditional_t<by_value, T, const ReadOnlyEntry<T> &>;
    using data_handle_type = const ReadOnlyEntry<T> *;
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
    const auto check = []<class T, bool by_value>() {
        using Entry = ReadOnlyEntry<T>;
        const Entry data[]{Entry(1), Entry(2), Entry(3), Entry(4)};
        using Shape = md::extents<std::size_t, 2, 2>;
        using Reader = ProductReader<T, by_value>;
        using View = md::core::mdspan<const T, Shape,
                                      md::core::stdex::layout_right, Reader>;
        const View a(data, typename View::mapping_type{}, Reader{});
        const Fixed<T, 2> v{{1, 1}};
        const Fixed<T, 2, 2> square{{7, 10, 15, 22}};
        Fixed<T, 2> out{};
        Fixed<T, 2, 2> matrix{};
        EXPECT_MD_EQ(md::matvec(a, v, md::noalias(out)), (Fixed<T, 2>{{3, 7}}));
        EXPECT_MD_EQ(md::vecmat(v, a, md::noalias(out)), (Fixed<T, 2>{{4, 6}}));
        EXPECT_MD_EQ(md::matmul(a, a, md::noalias(matrix)), square);
        EXPECT_MD_EQ(md::dot(a, a, md::noalias(matrix)), square);
        EXPECT_MD_EQ(md::dot(a, 1.), a);
        EXPECT_MD_EQ(md::dot<int>(a, a), square);
    };
    check.template operator()<double, false>();
    check.template operator()<double, true>();
    check.template operator()<int, false>();

    // Convert through the accessor's element type. A direct conversion
    // from the proxy can lose the low factor under DAZ or FTZ.
    const auto cross = []<class T, class Calc>() {
        using Entry = ReadOnlyEntry<T>;
        using Reader = ProductReader<T, false>;
        using Shape = md::extents<std::size_t, 1>;
        using View = md::mdspan<const T, Shape, md::core::stdex::layout_right,
                                Reader>;
        const volatile T tiny = 0x1p-149;
        const Entry data[]{Entry(tiny)};
        const View v(data, typename View::mapping_type{}, Reader{});
        const Fixed<float, 1> y{{0x1p127f}};
        EXPECT_EQ(md::dot<Calc>(v, y), 0x1p-22);
        EXPECT_EQ(md::dot<Calc>(y, v), 0x1p-22);
    };
    cross.operator()<float, double>();
    cross.operator()<double, float>();
}

TEST(Contraction, ValidateThroughAccessorBeforeWriting) {
    using Entry = ReadOnlyEntry<double>;
    using Reader = ProductReader<double, false>;
    using Shape = md::extents<std::size_t, 2>;
    using View =
        md::mdspan<const double, Shape, md::core::stdex::layout_right, Reader>;
    const Entry data[]{Entry(2.5),
                       Entry(std::numeric_limits<double>::infinity())};
    const View a(data, typename View::mapping_type{}, Reader{});
    Fixed<int, 2> out{{11, 12}};
    EXPECT_THROW((void)md::dot<int>(a, 1., out), std::invalid_argument);
    EXPECT_MD_EQ(out, (Fixed<int, 2>{{11, 12}}));
}

TEST(Contraction, ConstantMatmulWithinDefaultStepBudget) {
    // Keep ordinary products inexpensive during constant evaluation.
    constexpr auto a = md::full(md::extents<std::size_t, 20, 20>{}, 2.);
    constexpr auto square = md::matmul(a, a);
    static_assert(square(0, 0) == 80. && square(19, 19) == 80.);
}

template <class V>
void check_products(const V &x, const V &y, double expected) {
    constexpr auto N = V::static_extent(0);
    Fixed<double, 1, N> row{};
    Fixed<double, N, 1> col{};
    for (std::size_t k = 0; k < N; ++k) {
        row(0, k) = x(k);
        col(k, 0) = y(k);
    }
    EXPECT_EQ(md::dot(x, y), expected);
    EXPECT_EQ(md::matvec(row, y)(0), expected);
    EXPECT_EQ(md::vecmat(x, col)(0), expected);
    EXPECT_EQ(md::matmul(row, col)(0, 0), expected);
}

TEST(Contraction, FiniteProductsCanHideCancellation) {
    // NumPy 2.3.5 (local BLAS). The exact product of 1+e and 1-e is
    // 1-e^2. Rounding it first loses the entire result of the dot.
    constexpr double e = 0x1p-27, m = 0x1p54;
    constexpr Fixed<double, 2> x{{-m, m * (1 + e)}}, y{{1, 1 - e}};
    static_assert(md::dot(x, y) == -1.);
    check_products(x, y, -1.);
    md_test::for_cases(0xfa91u, 32, [=](auto &rng) {
        const double scale =
            std::ldexp(rng.integer(0, 1) ? 1. : -1., rng.integer(-900, 900));
        const Fixed<double, 2> u{{scale * (1 + e), -scale}}, v{{1 - e, 1}};
        check_products(u, v, -scale * 0x1p-54);
    });
}

TEST(Contraction, FiniteRemainderCanHaveTheWrongSign) {
    // The first two products sum to -1 exactly, but to zero if rounded
    // separately. A nonzero tail must not hide the lost product bits.
    constexpr double e = 0x1p-27, m = 0x1p54;
    constexpr Fixed<double, 3> x{{-m, m * (1 + e), .5}}, y{{1, 1 - e, 1}};
    static_assert(md::dot(x, y) == -.5);
    check_products(x, y, -.5);

    md_test::for_cases(0xc01du, 48, [&](auto &rng) {
        const double s =
            std::ldexp(rng.integer(0, 1) ? 1. : -1., rng.integer(-950, 950));
        const double tail = s * rng.integer(1, 15) / 8;
        const Fixed<double, 3> a{{-m * s, m * s * (1 + e), tail}};
        check_products(a, y, tail - s);
        // Exercise a lost addend with exactly representable products.
        const Fixed<double, 4> b{{m * s, s, -m * s, -tail}};
        const Fixed<double, 4> ones{{1, 1, 1, 1}};
        check_products(b, ones, s - tail);
    });
}

TEST(Contraction, SmallFiniteResidualAcrossProductScales) {
    // The two leading products add to -1 exactly. Both sides of the
    // former 24-unit cutoff must preserve it for every contraction.
    constexpr double e = 0x1p-27, m = 0x1p54;
    constexpr Fixed<double, 3> x{{-m, m * (1 + e), 25}}, y{{1, 1 - e, 1}};
    static_assert(md::dot(x, y) == 24.);
    for (double t : {23., 24., 25., 32., 512., 0x1p20}) {
        for (int exp : {-950, -42, 0, 51, 950}) {
            const double s = std::ldexp(1., exp);
            const Fixed<double, 3> a{{-m * s, m * (1 + e) * s, t * s}};
            check_products(a, y, (t - 1) * s);
        }
    }

    // A representable subnormal total can consist of rounded products.
    constexpr Fixed<double, 3> a{{0x1p-1022, 0x1p-1022, 0x1p-1022}};
    constexpr Fixed<double, 3> b{{0x1p-53, 0x1p-53, 0x1p-49}};
    static_assert(md::dot(a, b) ==
                  9 * std::numeric_limits<double>::denorm_min());
}

TEST(Contraction, FloatCancellationWithNonzeroTail) {
    constexpr float m = 0x1p54f;
    constexpr Fixed<float, 4> x{{m, 1, -m, -.5f}}, ones{{1, 1, 1, 1}};
    static_assert(md::dot(x, ones) == .5f);
    // Four interleaved rows plus a scalar remainder exercise both paths.
    constexpr Fixed<float, 5, 4> rows{{m, 1,   -m, -.5f, 0, 1, 2, 3, -m, -1,
                                       m, .5f, 0,  0,    0, 0, m, 1, -m, -.5f}};
    constexpr Fixed<float, 5> expected{{.5f, 6, -.5f, 0, .5f}};
    STATIC_ASSERT_MD_EQ(md::matvec(rows, ones), expected);
    EXPECT_MD_EQ(md::matvec(rows, ones), expected);

    md_test::for_cases(0xc01eu, 48, [&](auto &rng) {
        const float s =
            std::ldexp(rng.integer(0, 1) ? 1.f : -1.f, rng.integer(-100, 60));
        const Fixed<float, 4> a{{m * s, s, -m * s, -.5f * s}};
        const Fixed<float, 1, 4> row{{m * s, s, -m * s, -.5f * s}};
        const Fixed<float, 4, 1> col{{1, 1, 1, 1}};
        EXPECT_EQ(md::dot(a, ones), .5f * s);
        EXPECT_EQ(md::matvec(row, ones)(0), .5f * s);
        EXPECT_EQ(md::vecmat(a, col)(0), .5f * s);
        EXPECT_EQ(md::matmul(row, col)(0, 0), .5f * s);
    });

    // The replay must respect the input conversion requested by dot<float>.
    constexpr Fixed<double, 4> a{{m, 1. + 0x1p-25, -m, -1.}};
    static_assert(md::dot<float>(a, ones) == 0.f);
    EXPECT_EQ(md::dot<float>(a, ones), 0.f);
}

TEST(Contraction, RoundDirectlyToFloatAtMidpoints) {
    constexpr float top = std::numeric_limits<float>::max();
    constexpr float unit = std::numeric_limits<float>::denorm_min();
    constexpr Fixed<float, 6> x{
        {0x1p80f, -0x1p80f, top, 0x1p103f, -0x1.8p74f, 0x1p73f}};
    constexpr Fixed<float, 6> y{{0x1p80f, 0x1p80f, 1, 1, 1, 1}};
    // Just below the overflow midpoint. Rounding to double first loses
    // the -2^74 remainder and a second rounding would return infinity.
    static_assert(md::dot(x, y) == top);
    constexpr Fixed<float, 6> u{
        {0x1p-60f, -0x1p-60f, 0x1p-75f, 0x1.8p-102f, -0x1p-102f, 0}};
    constexpr Fixed<float, 6> v{
        {0x1p-60f, 0x1p-60f, 0x1p-75f, 0x1p-101f, 0x1p-102f, 1}};
    static_assert(md::dot(u, v) == unit);
    const auto check = [](auto a, const auto &b, float expected) {
        Fixed<float, 1, 6> row{};
        Fixed<float, 6, 1> col{};
        for (int sign : {1, -1}) {
            for (int i = 0; i < 6; ++i) {
                a(i) *= sign;
                row(0, i) = a(i);
                col(i, 0) = b(i);
            }
            EXPECT_EQ(md::dot(a, b), sign * expected);
            EXPECT_EQ(md::matvec(row, b)(0), sign * expected);
            EXPECT_EQ(md::vecmat(a, col)(0), sign * expected);
            EXPECT_EQ(md::matmul(row, col)(0, 0), sign * expected);
        }
    };
    check(x, y, top);
    const volatile float tiny = unit;
    if (tiny != 0.f)
        check(u, v, unit);
    const Fixed<float, 6> ones{{1, 1, 1, 1, 1, 1}};
    for (float tail : {-0x1p-54f, 0.f, 0x1p-54f}) {
        const Fixed<float, 6> a{{0x1p30f, -0x1p30f, 1, 0x1p-24f, tail, 0}};
        check(a, ones, tail > 0 ? 0x1.000002p0f : 1.f);
    }
    // The same rounding hazard needs no large leading cancellation.
    constexpr Fixed<float, 3> a{{1, 0x1p-24f, 0x1p-54f}}, b{{1, 1, 1}};
    static_assert(md::dot(a, b) == 0x1.000002p0f);
}

TEST(Contraction, SubnormalFactorsPreserveNormalResults) {
    // NumPy 2.3.5 and the exact result agree. DAZ can discard the first
    // product entirely and reverse the sign. Force actual runtime loads.
    const auto check = []<class T>(T large, T tail) {
        const volatile T tiny = std::numeric_limits<T>::denorm_min();
        const volatile T scale = large;
        const Fixed<T, 2> x{{tiny, 1}}, y{{scale, -tail}};
        EXPECT_EQ(md::dot(x, y), tail);
        EXPECT_EQ(md::dot(y, x), tail);
        EXPECT_EQ(md::matmul(x, y), tail);
        EXPECT_EQ(md::dot(x(0), y(0)), 2 * tail);
        const T inf = std::numeric_limits<T>::infinity();
        EXPECT_EQ(md::dot(x(0), -inf), -inf);
        EXPECT_EQ(md::dot(Fixed<T, 2>{{-inf, 1}}, x), -inf);
        const Fixed<T, 2, 1> col{{scale, -tail}};
        EXPECT_EQ(md::vecmat(x, col)(0), tail);

        // Cross the 256-term block boundary. Four direct float rows use
        // interleaved accumulators and the last row uses the scalar kernel.
        Fixed<T, 5, 257> a{};
        Fixed<T, 257> b{};
        b(0) = scale;
        b(256) = -tail;
        for (int i = 0; i < 5; ++i) {
            a(i, 0) = tiny;
            a(i, 256) = 1;
        }
        const md::mdspan<const T, md::dims<2>> column(b.data(), 257, 1);
        EXPECT_MD_EQ(md::matvec(a, b), tail);
        EXPECT_MD_EQ(md::matmul(a, column), tail);
        EXPECT_MD_EQ(md::dot(a, b), tail);
    };
    check(0x1p127f, 0x1p-23f);
    check(0x1p1023, 0x1p-52);
}

TEST(Contraction, UnderflowAndWiderStorage) {
    // Two subnormal products add up to a normal result. A subnormal
    // partial sum must also survive until the following normal product.
    const auto check = []<class T, class Bits>() {
        const volatile T small = std::numeric_limits<T>::min();
        const Fixed<T, 2> x{{small, small}}, halves{{T(.5), T(.5)}};
        EXPECT_EQ(md::dot(x, halves), small);
        const Fixed<T, 1> one{{small}}, half{{T(.5)}};
        const Bits unit = std::bit_cast<Bits>(T(small));
        EXPECT_EQ(std::bit_cast<Bits>(md::dot(one, half)), unit / 2);
        EXPECT_EQ(std::bit_cast<Bits>(md::dot(one(0), half(0))), unit / 2);
        const Fixed<T, 3> a{{std::bit_cast<T>(unit + 4), -small, 2 * small}};
        const Fixed<T, 3> b{{1, 1, 1}};
        // Crossing the binade boundary doubles the ulp.
        EXPECT_EQ(std::bit_cast<Bits>(md::dot(a, b)), 2 * unit + 2);
    };
    check.operator()<float, std::uint32_t>();
    check.operator()<double, std::uint64_t>();

    const volatile float tiny = std::numeric_limits<float>::denorm_min();
    const Fixed<float, 1> x{{tiny}}, y{{1.5f}};
    EXPECT_EQ(md::dot<double>(x, y), 1.5 * 0x1p-149);
    double out{};
    static_cast<void>(md::dot(x, y, out));
    EXPECT_EQ(out, 0x1p-148); // Rounded to even in float before storage.
    const volatile double low = 0x1p-149;
    const Fixed<double, 1> narrow{{low}};
    static_cast<void>(md::dot<float>(narrow, y, out));
    EXPECT_EQ(out, 0x1p-148);
    const Fixed<float, 5, 1> rows{{tiny, tiny, tiny, tiny, tiny}};
    Fixed<double, 5> wide{};
    static_cast<void>(md::matvec(rows, y, wide));
    EXPECT_MD_EQ(wide, 0x1p-148);
}

TEST(Contraction, FloatRoundingChecksDoNotRaiseExceptions) {
#if defined(FE_UNDERFLOW) && defined(FE_INEXACT)
    const volatile float one = 1.f;
    const Fixed<float, 2> y{{one, one}};
    for (float v : {1.f, 0x1p-120f}) {
        const Fixed<float, 2> x{{v, v == 1.f ? v : -v}};
        std::fenv_t saved;
        if (std::feholdexcept(&saved) != 0)
            GTEST_SKIP();
        const volatile float result = md::dot(x, y);
        const auto raised = std::fetestexcept(FE_UNDERFLOW | FE_INEXACT);
        ASSERT_EQ(std::fesetenv(&saved), 0);
        EXPECT_EQ(raised, 0);
        EXPECT_EQ(result, v == 1.f ? 2.f : 0.f);
    }
#else
    GTEST_SKIP();
#endif
}

TEST(Contraction, DoubleRoundingChecksDoNotRaiseExceptions) {
#if defined(FE_UNDERFLOW) && defined(FE_INEXACT)
    // Every product and sum is exact, including in the normal binades
    // where multiplying by a relative error bound can underflow.
    const volatile double one = 1.;
    const Fixed<double, 9> y{{one, one, one, one, one, one, one, one, one}};
    for (double v : {0x1.0000000000001p-1022, 0x1.0000000000001p-1010,
                     0x1.0000000000001p0}) {
        const Fixed<double, 9> x{{v}};
        std::fenv_t saved;
        if (std::feholdexcept(&saved) != 0)
            GTEST_SKIP();
        const volatile double result = md::dot(x, y);
        const auto raised = std::fetestexcept(FE_UNDERFLOW | FE_INEXACT);
        ASSERT_EQ(std::fesetenv(&saved), 0);
        EXPECT_EQ(raised, 0);
        EXPECT_EQ(result, v);
    }
#else
    GTEST_SKIP();
#endif
}

template <class T> struct CountingReader {
    using offset_policy = CountingReader;
    using element_type = const T;
    using reference = T;
    using data_handle_type = const T *;
    std::size_t *reads;
    T access(const T *p, std::size_t i) const {
        ++*reads;
        return p[i];
    }
    const T *offset(const T *p, std::size_t i) const { return p + i; }
};

TEST(Contraction, PaddingDotKeepsOnePass) {
    using Shape = md::dims<1>;
    using View = md::mdspan<const double, Shape, md::core::stdex::layout_right,
                            CountingReader<double>>;
    // Padding must not change the cancellation threshold at 8 or
    // effectively double the length in the error bound at powers of two.
    for (std::size_t n : {8, 9, 64, 65, 65536, 65537}) {
        const double tail = n <= 9 ? 0x1p-25 : n <= 65 ? 0x1.8p-25 : 0x1.8p-15;
        auto x = md::full(Shape{n}, 0.);
        for (int i = 0; i < 8; ++i)
            x(i) = i % 2 ? -1. : 1.;
        x(7) += tail;
        const auto y = md::full(Shape{n}, 1.);
        std::size_t reads = 0;
        const View a(x.data(), typename View::mapping_type{Shape{n}},
                     CountingReader<double>{&reads});
        EXPECT_EQ(md::dot(a, y), tail);
        EXPECT_EQ(reads, n);
    }
}

TEST(Contraction, ZeroPaddingAcrossTheLengthBound) {
    // At 33 terms the length-dependent bound can trigger an exact retry.
    // Both lengths should retain at least 20 reliable bits, even if the
    // shorter contraction rounds away all 29 half-ulp addends.
    constexpr double exact = 1. + 0x1p-6 + 29 * 0x1p-27;
    for (int n : {32, 33}) {
        auto x = md::full(md::dims<1>{n}, 0.);
        const auto y = md::full(md::dims<1>{n}, 1.);
        x(0) = 0x1p26;
        for (int i = 1; i < 31; ++i) {
            if (i != 16)
                x(i) = 0x1p-27;
        }
        x(31) = -0x1p26 + 1. + 0x1p-6;
        const md::mdspan<const double, md::dims<2>> a(x.data(), 1, n);
        const md::mdspan<const double, md::dims<2>> b(y.data(), n, 1);
        const double result = md::dot(x, y);
        EXPECT_NEAR(result, exact, exact * 0x1p-20);
        EXPECT_EQ(la::matvec(a, y)(0), result);
        EXPECT_EQ(la::vecmat(x, b)(0), result);
        EXPECT_EQ(la::matmul(a, b)(0, 0), result);
    }
}

TEST(Contraction, ACancelledLeadingSumCanUseTheSignedRemainder) {
    using Shape = md::dims<1>;
    using View = md::mdspan<const float, Shape, md::core::stdex::layout_right,
                            CountingReader<float>>;
    constexpr std::size_t n = 8191;
    auto x = md::full(Shape{n}, 1.f);
    const auto y = md::full(Shape{n}, 1.f);
    for (std::size_t i = 2; i < n; i += 2)
        x(i) = -1;
    for (const float tail : {0x1p-55f, -0x1p-55f}) {
        x(1) = tail;
        std::size_t reads = 0;
        const View a(x.data(), View::mapping_type{Shape{n}},
                     CountingReader<float>{&reads});
        EXPECT_EQ(md::dot(a, y), tail);
        EXPECT_LE(reads, 2 * n);
    }
}

TEST(Contraction, LongAlternatingDotKeepsOnePass) {
    // Count source reads instead of imposing a timing threshold.
    const auto check = []<class T>(std::size_t n) {
        using Shape = md::dims<1>;
        using View = md::mdspan<const T, Shape, md::core::stdex::layout_right,
                                CountingReader<T>>;
        auto x = md::full(Shape{n}, T{1});
        const auto y = md::full(Shape{n}, T{1});
        if constexpr (std::same_as<T, float>) {
            // A lost addend is far too small to affect float rounding.
            x(1) = 0x1p-55f;
            for (std::size_t i = 2; i < n; i += 2)
                x(i) = -1;
        } else {
            // Padding a bounded partial sum with zero changes no product.
            for (std::size_t i = 1; i < n; i += 2)
                x(i) = -1;
            if (n % 2 == 0)
                x(n - 1) = 0;
        }
        std::size_t reads = 0;
        const View a(x.data(), typename View::mapping_type{Shape{n}},
                     CountingReader<T>{&reads});
        EXPECT_EQ(md::dot(a, y), T{1});
        EXPECT_EQ(reads, n);
    };
    check.template operator()<float>(8192);
    check.template operator()<float>(8194);
    check.template operator()<double>(65535);
    check.template operator()<double>(65536);
}

TEST(Contraction, AccumulationErrorGrowsWithLength) {
    const md::dims<1> shape{4096};
    auto x = md::full(shape, 0x1p-43);
    const auto ones = md::full(shape, 1.);
    for (int i = 0; i < 1024; ++i) {
        x(i) = 1;
        x(3071 + i) = -1;
    }
    // Neighbouring tails used to land on opposite sides of a fixed cutoff.
    for (double t : {0x1p-26, 0x1.0000000000001p-26, 0x1p-22}) {
        x(4095) = t;
        EXPECT_EQ(md::dot(x, ones), t + 2047 * 0x1p-43);
    }
    auto a = md::full(shape, 1.f);
    const auto b = md::full(shape, 1.f);
    a(0) = 0x1p53f;
    a(4094) = -0x1p53f;
    for (float t : {0x1p28f, 0x1.000002p28f}) {
        a(4095) = t;
        EXPECT_EQ(md::dot(a, b), t + 4093.f);
    }
}

TEST(Contraction, ExactOrthogonalityWithinConstantEvaluationBudget) {
    constexpr auto a = md::full(md::extents<std::size_t, 24, 24>{}, 1.f);
    constexpr auto b = [] {
        auto m = md::full(md::extents<std::size_t, 24, 24>{}, 1.f);
        for (int i = 1; i < 24; i += 2)
            for (int j = 0; j < 24; ++j)
                m(i, j) = -1.f;
        return m;
    }();
    constexpr auto zeros = md::matmul(a, b);
    static_assert(zeros(0, 0) == 0.f && zeros(23, 23) == 0.f);
    EXPECT_MD_EQ(md::matmul(a, b), zeros);
}

TEST(Contraction, ReassociationCannotHidePartialOverflow) {
    // NumPy 2.3.5 (local BLAS). The small term is nonzero even when
    // vector lanes cancel large terms before combining partial sums.
    const auto check = [](int j, double t) {
        const double peak = std::numeric_limits<double>::max();
        Fixed<double, 32> x{{peak, peak}}, y{};
        x(j) = t;
        x(j + 1) = x(j + 2) = -peak;
        for (int i = 0; i < 32; ++i)
            y(i) = 1.;
        check_products(x, y, t);
    };
    check(2, 1.);
    md_test::for_cases(0xfa92u, 32, [&](auto &rng) {
        const int j = rng.integer(2, 29);
        check(j, rng.integer(1, 31));
    });
}

TEST(Contraction, RoundAcrossSeparatedExponentRanges) {
    // After exact cancellation, a term far below the retained bits
    // can break a midpoint tie. A zero tail must still round to even.
    constexpr double peak = std::numeric_limits<double>::max();
    constexpr Fixed<double, 5> weights{{2., 2., 1., 1., 1.}};
    constexpr Fixed<double, 5> tie{{peak, -peak, 1., 0x1p-53, 0.}};
    static_assert(md::dot(tie, weights) == 1.);
    constexpr Fixed<double, 4> tiny{{peak, -peak, 0x1p-1022, 0x1p-1022}};
    constexpr Fixed<double, 4> scale{{2., 2., 0x1p-53, 0x1p-53}};
    static_assert(md::dot(tiny, scale) ==
                  std::numeric_limits<double>::denorm_min());
    md_test::for_cases(0xfa93u, 32, [&](auto &rng) {
        const bool above = rng.integer(0, 1) != 0;
        const double tail =
            std::ldexp(above ? 1. : -1., -rng.integer(55, 1000));
        const Fixed<double, 5> x{{peak, -peak, 1., 0x1p-53, tail}};
        check_products(x, weights, above ? 0x1.0000000000001p0 : 1.);
    });
}

TEST(Contraction, ResolveDoubleRangeBoundariesBeforeReturning) {
    constexpr double m = std::numeric_limits<double>::max();
    constexpr double inf = std::numeric_limits<double>::infinity();
    // DBL_MAX + 2^970 is the overflow midpoint. Sequential additions
    // can individually round away both halves. Preserve a finite
    // result immediately below the midpoint as well.
    constexpr Fixed<double, 3> x{{m, 0x1p969, 0x1p969}}, y{{1, 1, 1}};
    constexpr Fixed<double, 3> finite{{m, 0x1p969, 0x1.fffffffffffffp968}};
    static_assert(md::dot(x, y) == inf);
    static_assert(md::dot(finite, y) == m);
    check_products(x, y, inf);
    check_products(finite, y, m);
    // Two products that round to zero can move a normal result into
    // the subnormal range.
    constexpr Fixed<double, 3> a{{0x1p-1022, -0x1p-537, -0x1p-537}};
    constexpr Fixed<double, 3> b{{1, 0x1p-538, 0x1p-538}};
    static_assert(md::dot(a, b) == 0x0.fffffffffffffp-1022);
    check_products(a, b, 0x0.fffffffffffffp-1022);

    for (std::size_t n : {8, 9, 65535, 65536}) {
        const auto ones = md::full(md::dims<1>{n}, 1.);
        for (double sign : {-1., 1.}) {
            auto v = md::full(md::dims<1>{n}, sign * 0x1p969);
            v(0) = sign * m;
            EXPECT_EQ(md::dot(v, ones), sign * inf);
            std::swap(v(0), v(n - 1));
            EXPECT_EQ(md::dot(v, ones), sign * inf);
        }
    }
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
    constexpr Fixed<double, 16> ones{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    static_assert(md::dot(x, y) == m);
    static_assert(md::matmul(terms, ones) == 0.);
    EXPECT_EQ(md::dot(x, y), m);
    EXPECT_EQ(md::dot(terms, ones), 0.);

    const Fixed<double, 1, 16> row{{m, m, -m, -m}};
    const Fixed<double, 16, 1> col{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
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
    constexpr Fixed<float, 5, 3> a{{0x1p28f, 1, -0x1p28f, 0, 2, 0, 0, 3, 0, 0,
                                    4, 0, 0x1p28f, 5, -0x1p28f}};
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
           md::matmul(row, col)(0, 0) == sum &&
           md::matvec(row, ones)(0) == sum &&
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
