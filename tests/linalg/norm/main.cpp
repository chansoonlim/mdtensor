/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/norm.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

namespace md = mdtensor;

TEST(stack, norm) {
    using T = double;

    constexpr auto x = md::tensor<T, md::extents<std::size_t, 2>>{{3, 4}};
    constexpr auto x_norm = md::linalg::norm(x);

    constexpr auto x_norm_expect = 5;

    STATIC_ASSERT_MD_ALLCLOSE(x_norm, x_norm_expect);
    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(heap, norm) {
    using T = double;

    const auto x = md::tensor<T, md::dims<1>>{{3, 4}, md::dims<1>{2}};
    const auto x_norm = md::linalg::norm(x);

    const auto x_norm_expect = 5;

    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(stack, zero) {
    using T = double;

    constexpr auto x = md::tensor<T, md::extents<std::size_t, 2>>{{0, 0}};
    constexpr auto x_norm = md::linalg::norm(x);

    constexpr auto x_norm_expect = 0;

    STATIC_ASSERT_MD_ALLCLOSE(x_norm, x_norm_expect);
    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(heap, zero) {
    using T = double;

    const auto x = md::tensor<T, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto x_norm = md::linalg::norm(x);

    const auto x_norm_expect = 0;

    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(Norm, PromoteIntegersBeforeSquaring) {
    constexpr md::tensor<std::uint8_t, md::extents<std::size_t, 2, 2>> x{
        {16, 0, 12, 16}};
    constexpr auto n = md::linalg::norm(x);
    static_assert(std::is_same_v<typename decltype(n)::value_type, double>);
    static_assert(decltype(n)::rank() == 1 &&
                  decltype(n)::static_extent(0) == 2);
    static_assert(n(0) == 16. && n(1) == 20.);
    STATIC_ASSERT_MD_EQ((md::linalg::norm(md::exec::simd, x)), n);

    md::tensor<double, md::extents<std::size_t, 2>> out{};
    EXPECT_MD_EQ(md::linalg::norm(x, out), n);
    EXPECT_MD_EQ((md::linalg::norm(md::exec::simd, x, out)), n);
    constexpr md::tensor<std::int32_t, md::extents<std::size_t, 2>> large{
        {300000, 400000}};
    static_assert(md::linalg::norm(large) == 500000.);
    static_assert(md::linalg::norm(md::exec::simd, large) == 500000.);

    constexpr md::tensor<int, md::extents<std::size_t, 2>> v{{1, 1}};
    static_assert(std::is_same_v<decltype(md::linalg::norm<int>(v)), double>);
    STATIC_ASSERT_MD_NEAR(md::linalg::norm<int>(v), 1.4142135623730951, 1e-14);
}

namespace {
template <typename T>
concept has_norm = requires(const T &x) { md::linalg::norm(x); };

template <typename In, typename Out, typename D = void>
concept norm_into = requires(const In &x, Out &&out) {
    md::linalg::norm<D>(x, std::forward<Out>(out));
};
} // namespace

TEST(Norm, CheckOutputConstraints) {
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 3>>;
    using TaggedInput = decltype(md::noalias(std::declval<Matrix &>()));
    static_assert(!has_norm<TaggedInput>);
    using Vector = md::tensor<double, md::extents<std::size_t, 2>>;
    using View = md::mdspan<double, md::dims<1>>;
    using Narrow = md::mdspan<float, md::dims<1>>;
    using WrongSize = md::mdspan<double, md::extents<std::size_t, 3>>;

    struct Adapter {
        View view;
        constexpr View to_mdspan() const { return view; }
    };
    struct InvalidAdapter {
        int to_mdspan() const;
    };
    static_assert(!norm_into<Matrix, InvalidAdapter &>);
    static_assert(!has_norm<InvalidAdapter>);
    static_assert(!norm_into<Matrix, volatile View &>);
    static_assert(norm_into<Matrix, Adapter &>);
    static_assert(!norm_into<Matrix, Adapter>);
    static_assert(norm_into<Matrix, Vector &>);
    static_assert(norm_into<Matrix, View> && norm_into<Matrix, const View &>);
    static_assert(norm_into<Matrix, decltype(md::always_copy(View{}))>);
    static_assert(!norm_into<Matrix, Vector>);
    static_assert(!norm_into<Matrix, const Vector &>);
    static_assert(!norm_into<Matrix, md::mdspan<const double, md::dims<1>>>);
    static_assert(!norm_into<Matrix, md::mdspan<double, md::dims<2>>>);
    static_assert(!norm_into<Matrix, WrongSize &>);
    using Tagged = decltype(md::noalias(std::declval<WrongSize>()));
    static_assert(!norm_into<Matrix, Tagged>);

    // An explicit integral dtype still computes the norm in double.
    static_assert(!norm_into<Matrix, Narrow> &&
                  !norm_into<Matrix, Narrow, int>);
    static_assert(norm_into<Matrix, Narrow, float>);
    static_assert(norm_into<Matrix, Narrow, const float &>);
    static_assert(norm_into<Matrix, View, float>);
    static_assert(norm_into<Vector, double &>);
    static_assert(!norm_into<Vector, const double &>);
    static_assert(!norm_into<Vector, double>);
    static_assert([] {
        const Vector x{{3, 4}};
        double out{};
        const auto result = md::linalg::norm(x, md::noalias(out));
        static_assert(decltype(result)::rank() == 0);
        return result.data_handle() == &out && out == 5.;
    }());
}

TEST(Norm, ValidateDynamicOutputBeforeWriting) {
    const md::tensor<double, md::dims<2>> x{{3, 4, 5, 12}, 2, 2};
    using View = md::mdspan<double, md::dims<1>>;
    std::array<double, 3> out{-1., -2., -3.};
    const auto before = out;
    EXPECT_THROW(static_cast<void>(md::linalg::norm(x, View(out.data(), 3))),
                 std::invalid_argument);
    EXPECT_EQ(out, before);
    const auto result = md::linalg::norm(x, md::noalias(View(out.data(), 2)));
    static_assert(std::is_same_v<decltype(result), const View>);
    EXPECT_EQ(result.data_handle(), out.data());
    EXPECT_EQ(out[0], 5.);
    EXPECT_EQ(out[1], 13.);
    EXPECT_EQ(out[2], -3.);
}

TEST(Norm, RequireLastAxis) {
    // NumPy 2.3.5, axis=-1 requires a vector axis, even if it is empty.
    static_assert(!has_norm<md::mdspan<float, md::dims<0>>>);
    static_assert(!has_norm<float>);
    static_assert(
        has_norm<md::mdspan<const float, md::extents<std::size_t, 0>>>);
    static_assert(has_norm<md::mdspan<const float, md::dims<1>>>);
    static_assert(has_norm<md::tensor<int, md::extents<std::size_t, 2, 3>>>);
}

TEST(Norm, ReduceOnlyLastAxis) {
    // NumPy 2.3.5, np.linalg.norm(x, axis=-1) with x.dtype == int32.
    const md::tensor<std::int32_t, md::dims<3>> x{
        {1, 1, 3, 4, 0, 0, 12, 16}, 2, 2, 2};
    const md::tensor<double, md::dims<2>> expected{
        {1.4142135623730951, 5., 0., 20.}, 2, 2};
    EXPECT_MD_NEAR(md::linalg::norm(x), expected, 1e-14);
    EXPECT_MD_NEAR((md::linalg::norm(md::exec::simd, x)), expected, 1e-14);
}

TEST(Norm, WiderOutputPreservesFloatCalculation) {
    const md::tensor<double, md::dims<2>> x{{16777217., 0., 1., 1.}, 2, 2};
    const auto ref = md::linalg::norm<float>(x);
    static_assert(std::is_same_v<typename decltype(ref)::value_type, float>);
    EXPECT_EQ(ref(0), 16777216.f);
    md::tensor<double, md::extents<std::size_t, 2>> out{};
    static_cast<void>(md::linalg::norm<float>(x, out));
    EXPECT_MD_EQ(out, ref);
    static_cast<void>(md::linalg::norm<float>(md::exec::simd, x, out));
    EXPECT_MD_EQ(out, ref);
}

TEST(Norm, FloatBlockBoundaries) {
    // The leading square is 2^24. A linear float32 accumulator loses
    // every one that follows. Compare with the exact sum in double.
    constexpr auto check = []<std::size_t N>() {
        md::tensor<float, md::extents<std::size_t, N>> x{};
        x(0) = 4096.f;
        for (std::size_t i = 1; i < N; ++i) {
            x(i) = 1.f;
        }
        const auto ref = md::sqrt(16777216. + (N - 1));
        const auto n = md::linalg::norm(x);
        return n > ref - .003 && n < ref + .003 &&
               n == md::linalg::norm(md::exec::simd, x);
    };
    static_assert(check.template operator()<127>());
    static_assert(check.template operator()<128>());
    static_assert(check.template operator()<129>());
}

TEST(Norm, LongFloatVectors) {
    // NumPy 2.3.5, np.linalg.norm(x, axis=-1), dtype float32.
    std::vector<float> data(65537, .1f);
    const auto check = [&](std::size_t n, float expected) {
        const md::mdspan<const float, md::dims<1>> x(data.data(), n);
        static_assert(std::is_same_v<decltype(md::linalg::norm(x)), float>);
        EXPECT_MD_ALLCLOSE(md::linalg::norm(x), expected);
        EXPECT_MD_ALLCLOSE((md::linalg::norm(md::exec::simd, x)), expected);
    };
    check(4096, 6.4f);
    check(65536, 25.6f);
    std::fill(data.begin(), data.end(), 1.f);
    data.front() = 4096.f;
    check(data.size(), 4103.99023f);
    std::swap(data.front(), data.back());
    check(data.size(), 4103.99219f);
}

TEST(Norm, StridedVectorsWithOverlappingOutput) {
    constexpr std::size_t n = 65536;
    std::vector<float> data(2 * n, 1.f);
    for (std::size_t i = 0; i < n; ++i) {
        data[2 * i] = .1f;
    }
    const md::mdspan<float, md::dims<2>> rows(data.data(), n, 2);
    const auto x = md::transpose(rows);
    const auto y = md::linalg::norm(x);
    EXPECT_MD_ALLCLOSE(y(0), 25.6f);
    EXPECT_EQ(y(1), 256.f);

    // Writing the first result early would change the second vector.
    md::mdspan<float, md::dims<1>> out(data.data() + 1, 2);
    static_cast<void>(md::linalg::norm(md::exec::simd, x, out));
    EXPECT_MD_ALLCLOSE(out(0), 25.6f);
    EXPECT_EQ(out(1), 256.f);
}

TEST(Norm, FloatSpecialValues) {
    using limits = std::numeric_limits<float>;
    std::array<float, 129> data{};
    const md::mdspan<const float, md::dims<1>> empty(data.data(), 0);
    const auto zero = md::linalg::norm(empty);
    EXPECT_EQ(zero, 0.f);
    EXPECT_FALSE(std::signbit(zero));

    const md::mdspan<const float, md::dims<1>> x(data.data(), data.size());
    data.front() = -0.f;
    EXPECT_FALSE(std::signbit(md::linalg::norm(x)));
    // As with NumPy float32, square in the calculation type.
    data.back() = 2e20f;
    EXPECT_EQ(md::linalg::norm(x), limits::infinity());
    EXPECT_EQ(md::linalg::norm<double>(x), double(data.back()));
    data.back() = -limits::infinity();
    EXPECT_EQ(md::linalg::norm(x), limits::infinity());
    data.front() = limits::quiet_NaN();
    EXPECT_TRUE(std::isnan(md::linalg::norm(md::exec::simd, x)));
}

namespace {
struct ScaledReader {
    using offset_policy = ScaledReader;
    using element_type = const float;
    using reference = float;
    using data_handle_type = const float *;
    std::size_t *reads;
    float access(data_handle_type p, std::size_t i) const {
        ++*reads;
        return 2.f * p[i];
    }
    data_handle_type offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};
} // namespace

TEST(Norm, ReadEachAccessorValueOnce) {
    using E = md::extents<std::size_t, 129>;
    using L = md::core::stdex::layout_right;
    std::array<float, 129> data{};
    data.front() = 3.f;
    data.back() = 4.f;
    std::size_t reads = 0;
    const md::mdspan<const float, E, L, ScaledReader> x(
        data.data(), L::mapping<E>{}, ScaledReader{&reads});
    const auto n = md::linalg::norm(md::exec::simd, x);
    EXPECT_EQ(n, 10.f);
    EXPECT_EQ(reads, data.size());
}

TEST(Norm, TinySquaresPreserveNormalLengths) {
    // NumPy 2.3.5 norm(axis=-1). The squares are subnormal even though
    // both the inputs and the lengths are normal in the calculation dtype.
    const auto check = []<class T>(T x) {
        using V = md::tensor<T, md::extents<std::size_t, 2>>;
        using M = md::tensor<T, md::extents<std::size_t, 2, 2>>;
        const V v{{x, T{0}}};
        const M m{{x, T{0}, 3 * x, 4 * x}};
        const auto y = md::linalg::norm(m);
        return md::linalg::norm(v) == x &&
               md::linalg::norm(md::exec::simd, v) == x && y(0) == x &&
               y(1) == 5 * x;
    };
    static_assert(check(0x1p-70f) && check(0x1p-520));
    md_test::for_each_denormal_mode([&] {
        volatile float x = 0x1p-70f;
        volatile double y = 0x1p-520;
        EXPECT_TRUE(check(x));
        EXPECT_TRUE(check(y));

        // Preserve the dtype of each square, including rounding to zero.
        using V = md::tensor<float, md::extents<std::size_t, 2>>;
        volatile float tiny = 0x1p-149f;
        const V v{{tiny, 0}};
        EXPECT_EQ(md::linalg::norm(v), 0.f);
        EXPECT_EQ(md::linalg::norm<double>(v), 0x1p-149);
        // A normal square can also have significant subnormal neighbors.
        volatile float unit = 0x1p-63f;
        const V mixed{{unit, unit / 2}};
        EXPECT_EQ(md::linalg::norm(mixed), std::sqrt(1.25f) * unit);

        using E = md::extents<std::size_t, 2>;
        using L = md::core::stdex::layout_right;
        const float data[]{3 * x, 4 * x};
        std::size_t reads = 0;
        const md::mdspan<const float, E, L, ScaledReader> reader(
            data, L::mapping<E>{}, ScaledReader{&reads});
        EXPECT_EQ(md::linalg::norm(reader), 10 * x);
        EXPECT_EQ(reads, 2u);
    });
}

TEST(Norm, RoundHalfUnitSquaresBeforeAccumulation) {
    // In binary32, a*a rounds to one subnormal unit, b*b to zero.
    // An FMA with that first unit instead rounds 1.5 to two units.
    md_test::for_each_denormal_mode([] {
        const volatile float a = 0x1.6a09e6p-75f, b = 0x1p-75f;
        for (const int n : {2, 9, 17, 65, 129}) {
            SCOPED_TRACE(n);
            std::vector<float> data(n);
            data.front() = a;
            data.back() = -b;
            const md::mdspan<const float, md::dims<1>> x(data.data(), n);
            const auto check = [&](auto policy) {
                EXPECT_EQ(md::linalg::norm(policy, x), a);
                auto half = data;
                for (auto &v : half)
                    v *= .5f;
                using E = md::dims<1>;
                using L = md::core::stdex::layout_right;
                std::size_t reads = 0;
                const md::mdspan<const float, E, L, ScaledReader> reader(
                    half.data(), L::mapping<E>{E{n}}, ScaledReader{&reads});
                EXPECT_EQ(md::linalg::norm(policy, reader), a);
                EXPECT_EQ(reads, data.size());
            };
            check(md::exec::fast);
            check(md::exec::balanced);
            check(md::exec::accurate);
        }
    });
}

TEST(Norm, RoundSquaresBeforeCheckingOverflow) {
    // NumPy 2.3.5 norm(axis=-1) rounds both squares before adding.
    // Contracting the last product can change the result class either way.
    md_test::for_each_denormal_mode([] {
        const auto check = []<class T>(T x, T y, T expected) {
            const volatile T a = x, b = y;
            for (int n : {2, 7, 8, 64, 65, 128, 129}) {
                SCOPED_TRACE(n);
                std::vector<T> data(n);
                data.front() = a;
                data.back() = -b;
                for (int pass = 0; pass < 2; ++pass) {
                    const md::mdspan<const T, md::dims<1>> v(data.data(), n);
                    const auto run = [&](auto p) {
                        EXPECT_EQ(md::linalg::norm(p, v), expected);
                        if (n == 2) {
                            using E = md::extents<std::size_t, 2>;
                            const md::mdspan<const T, E> fixed(data.data());
                            EXPECT_EQ(md::linalg::norm(p, fixed), expected);
                        }
                    };
                    run(md::exec::fast);
                    run(md::exec::balanced);
                    run(md::exec::accurate);
                    std::swap(data.front(), data.back());
                }
            }
        };
        check(0x1.a4bdbap56f, 0x1.fffd4cp63f, 0x1.fffffep63f);
        // Both are exact integers. An explicit float calculation must
        // round the same squares after converting from uint64.
        const volatile std::uint64_t hi = std::uint64_t(0x1.fffd4cp63f);
        std::uint64_t data[]{std::uint64_t(0x1.a4bdbap56f), hi};
        const md::mdspan<std::uint64_t, md::dims<1>> x(data, 2);
        EXPECT_EQ(md::linalg::norm<float>(x), 0x1.fffffep63f);

        check(0x1.3111fp58f, 0x1.ffe946p63f,
              std::numeric_limits<float>::infinity());
        check(0x1.f75104d551d69p498, 0x1.ffffffc227085p511,
              0x1.fffffffffffffp511);
        check(0x1.2599ed7c6fbd2p500, 0x1.fffffeaf46496p511,
              std::numeric_limits<double>::infinity());
    });
}

TEST(Norm, ShortFastRowsRespectErrorBudgetAndOutputPolicy) {
    using md::Accuracy;
    using md::linalg::detail::use_direct_norm;
    static_assert(use_direct_norm<Accuracy::FAST>(64));
    static_assert(!use_direct_norm<Accuracy::FAST>(65));
    static_assert(!use_direct_norm<Accuracy::BALANCED>(64));
    static_assert(!use_direct_norm<Accuracy::ACCURATE>(64));

    constexpr md::tensor<float, md::extents<std::size_t, 2>> v{{3, 4}};
    static_assert(md::linalg::norm(md::exec::fast, v) == 5);
    md_test::for_each_denormal_mode([] {
        for (std::size_t n : {6, 7, 63, 64, 65}) {
            SCOPED_TRACE(n);
            std::vector<float> data(2 * n, 1.f);
            data[0] = 4096.f;
            const volatile float tiny = 0x1p-70f;
            for (auto i = n; i < 2 * n; ++i)
                data[i] = tiny;
            const md::mdspan<const float, md::dims<2>> x(data.data(), 2, n);
            md::tensor<float, md::extents<std::size_t, 2>> out{};
            const auto check = [&](auto policy) {
                const auto y = md::linalg::norm(policy, x, md::noalias(out));
                EXPECT_EQ(y.data_handle(), out.data());
                constexpr double eps = std::numeric_limits<float>::epsilon();
                const auto ref = std::sqrt(16777216. + (n - 1));
                EXPECT_NEAR(out(0), ref, 32 * eps * ref);
                EXPECT_NEAR(out(1) * 0x1p70, std::sqrt(double(n)), 32 * eps);
            };
            check(md::exec::fast);
            check(md::exec::balanced);
            check(md::exec::accurate);
        }
    });
}
