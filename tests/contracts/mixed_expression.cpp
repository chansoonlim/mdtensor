// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/optimized_add.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace lazy = md::lazy;
using View = md::mdspan<float, md::dims<1>>;
using Route = md::tuning::ExpressionRoute;
using Model = md::tuning::ExpressionModel;

template <class T>
concept Sine = requires(T &&x) { lazy::sin(std::forward<T>(x)); };
template <class T>
concept Product =
    requires(T &&x, View &v) { lazy::multiply(v, std::forward<T>(x)); };
template <class T>
concept Finite = requires(T expr, View &v) {
    lazy::prepare({}, md::tuning::AddWorkload::first(), expr, v);
};

using Owner = md::tensor<float, md::dims<1>>;
using V = View &;
using Sum = decltype(lazy::add(std::declval<V>(), std::declval<V>()));
using Mul = decltype(lazy::multiply(std::declval<V>(), std::declval<V>()));
using MulAdd = decltype(lazy::add(std::declval<Mul>(), std::declval<V>()));
static_assert(Sine<const Owner &> && Product<const View &> && Sine<Mul>);
static_assert(!Sine<View> && !Product<Owner> && !Sine<const Owner>);
static_assert(!Product<md::mdspan<double, md::dims<1>> &>);
static_assert(Finite<Sum> && !Finite<Mul> && !Finite<MulAdd>);

template <std::size_t N>
using Fixed = md::mdspan<float, md::extents<std::size_t, N>>;
template <class T>
concept Tunable = requires(Model model, View &v, T &a) {
    lazy::optimize(model, lazy::add(lazy::multiply(a, v), v), v);
};
static_assert(Tunable<View> && !Tunable<Fixed<7>>);

TEST(FixedExpression, EvaluatesSmallOverlappingOutputsBeforeAnyWrite) {
    auto test = []<std::size_t N>() {
        std::array<float, N + 1> x{};
        md::tensor<float, md::extents<std::size_t, N>> y, z;
        for (std::size_t i = 0; i < N; ++i) {
            x[i] = float(i);
            y(i) = 2.f;
            z(i) = 3.f;
        }
        Fixed<N> a{x.data()}, out{x.data() + 1};
        lazy::eval(lazy::add(lazy::multiply(a, y), z), out);
        for (std::size_t i = 0; i < N; ++i)
            EXPECT_EQ(out(i), 2 * float(i) + 3.f);
        View short_view{x.data(), N - 1};
        EXPECT_THROW(lazy::eval(lazy::sin(lazy::add(short_view, y)), out),
                     std::invalid_argument);
        EXPECT_EQ(out(0), 3.f);
        volatile float next = 0x1.000002p0f, prev = 0x1.fffffcp-1f;
        for (std::size_t i = 0; i < N; ++i) {
            x[i] = next;
            y(i) = prev;
            z(i) = -1.f;
        }
        lazy::eval(lazy::add(lazy::multiply(a, y), z), out);
        for (std::size_t i = 0; i < N; ++i)
            EXPECT_EQ(out(i), 0.f);
    };
    test.template operator()<6>();
    test.template operator()<7>();
    test.template operator()<64>();
    test.template operator()<65>();
}

struct MixedExpression : testing::Test {
    static constexpr std::size_t n = 67;
    std::array<float, n + 1> x{}, y{}, z{}, w{}, dst{};
    View a{x.data(), n}, b{y.data(), n}, c{z.data(), n}, d{w.data(), n};
    View out{dst.data(), n};
    md::tuning::Environment env{1234, 1};
#ifdef MDTENSOR_USE_OPENMP
    const int original = omp_get_max_threads(), dynamic = omp_get_dynamic();
    void SetUp() override {
        omp_set_dynamic(0);
        if (omp_get_thread_limit() >= 2 && omp_get_max_active_levels() > 0)
            env.workers = 2;
        omp_set_num_threads(env.workers);
    }
    void TearDown() override {
        omp_set_num_threads(original);
        omp_set_dynamic(dynamic);
    }
#endif

    void check(auto expr, auto verify) {
        auto miss = lazy::optimize(Model{}, expr, out);
        ASSERT_EQ(miss.choice().route, Route::automatic);
        dst.fill(-123.f);
        ASSERT_EQ(miss.execute(), 0u);
        EXPECT_EQ(dst.back(), -123.f);
        for (std::size_t i = 0; i < n; ++i)
            verify(i, dst[i]);
        auto run = [&](md::Backend backend, unsigned team) {
            SCOPED_TRACE(static_cast<int>(backend));
            for (auto route : {Route::direct, Route::prepared, Route::fused}) {
                SCOPED_TRACE(static_cast<int>(route));
                dst.fill(-123.f);
                auto plan = lazy::detail::trial_plan(
                    env, {route, backend, team}, expr, out);
                ASSERT_EQ(plan.choice().route, route);
                ASSERT_EQ(plan.execute(), team);
                EXPECT_EQ(dst.back(), -123.f);
                for (std::size_t i = 0; i < n; ++i)
                    verify(i, dst[i]);
            }
        };
        run(md::Backend::NATIVE, 1);
        run(md::Backend::SIMD, 1);
#ifdef MDTENSOR_USE_OPENMP
        if (env.workers == 2)
            run(md::Backend::OPENMP, 2);
#endif
    }

    // A single measured fused SIMD row, with the current team cap.
    Model model(std::uint64_t key) const {
        std::vector<unsigned char> bytes{'M', 'D', 'T', 'E',
                                         'X', 'P', '0', '1'};
        auto put = [&](std::uint64_t value, unsigned width = 4) {
            for (unsigned i = 0; i < width; ++i)
                bytes.push_back(static_cast<unsigned char>(value >> (8 * i)));
        };
        put(env.fingerprint, 8);
        put(env.workers);
        put(1);
        put(key, 8);
        put(n, 8);
        put(3);
        put(2);
        put(1);
        put(0);
        put(90, 8);
        put(100, 8);
        put(md::tuning::detail::AddWire::crc32(bytes));
        return Model::decode(bytes, env);
    }
};

TEST(MixedAuto, RechecksLengthsAndRootAliasesAcrossSerialBoundaries) {
    for (unsigned n : {7, 31, 32, 33, 127, 128, 129}) {
        SCOPED_TRACE(n);
        std::vector<float> x(n + 1), y(n, 2.f), z(n, -1.f);
        View a{x.data(), n}, b{y.data(), n}, out{z.data(), n};
        // The repeated input is fully consumed before the root writes y.
        // A shifted overlap with a direct root operand still needs staging.
        auto sum = lazy::add(b, b);
        auto left = lazy::optimize(Model{}, lazy::subtract(a, sum), out);
        auto right = lazy::optimize(Model{}, lazy::subtract(sum, a), out);
        auto moved = std::move(left);
        ASSERT_EQ(moved.scratch_size(), n);
        for (int shift : {0, 1, -1}) {
            SCOPED_TRACE(shift);
            for (bool reverse : {false, true}) {
                std::fill(y.begin(), y.end(), 2.f);
                for (unsigned i = 0; i <= n; ++i)
                    x[i] = float(i);
                a = View{x.data() + (shift < 0), n};
                out = View{shift ? x.data() + (shift > 0) : y.data(), n};
                ASSERT_EQ(reverse ? right.execute() : moved.execute(), 0u);
                for (unsigned i = 0; i < n; ++i) {
                    const float value = float(i + (shift < 0)) - 4.f;
                    EXPECT_EQ(out(i), reverse ? -value : value);
                }
            }
        }
        out = View{z.data(), n};
        std::fill(z.begin(), z.end(), -1.f);
        b = View{y.data(), n - 1};
        EXPECT_THROW(moved.execute(), std::invalid_argument);
        for (auto value : z)
            EXPECT_EQ(value, -1.f);
    }
}

TEST_F(MixedExpression, KeepsRoundingBetweenMultiplyAndAdd) {
    // An FMA gives -2^-46 here. Two float operations give zero.
    x.fill(0x1.000002p0f);
    y.fill(0x1.fffffcp-1f);
    z.fill(-1.f);
    check(lazy::add(lazy::multiply(a, b), c),
          [](auto, float value) { EXPECT_EQ(value, 0.f); });
}

TEST_F(MixedExpression, PreservesOperandOrderAndSpecialValues) {
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = 1.f;
        y[i] = float(i);
        z[i] = 3.f;
        w[i] = 2.f;
    }
    w[0] = w[2] = 0.f;
    x[1] = std::numeric_limits<float>::quiet_NaN();
    x[3] = std::numeric_limits<float>::max();
    check(lazy::divide(lazy::add(a, lazy::subtract(b, c)), d),
          [](auto i, float value) {
              if (i == 0)
                  EXPECT_EQ(value, -std::numeric_limits<float>::infinity());
              else if (i == 1 || i == 2)
                  EXPECT_TRUE(std::isnan(value));
              else if (i == 3)
                  EXPECT_EQ(value, std::numeric_limits<float>::max() / 2);
              else
                  EXPECT_EQ(value, (float(i) - 2.f) / 2.f);
          });
    for (std::size_t i = 0; i < n; ++i)
        x[i] = float(i) / 8.f;
    volatile std::uint32_t negative_zero = 0x80000000u;
    x[0] = std::bit_cast<float>(std::uint32_t{negative_zero});
    check(lazy::sin(lazy::sin(a)), [&](auto i, float value) {
        if (!i) {
            EXPECT_EQ(std::bit_cast<std::uint32_t>(value), 0x80000000u);
        }
        EXPECT_NEAR(value, std::sin(std::sin(double(x[i]))), 2.e-7);
    });
}

TEST_F(MixedExpression, KeepsSubnormalResultsAcrossUnaryAndBinaryNodes) {
    md_test::for_each_denormal_mode([&] {
        volatile float base = 0x1p-126f, tiny = 0x1p-128f;
        std::fill_n(x.begin(), n, float(base));
        y.fill(.5f);
        std::fill_n(z.begin(), n, float(tiny));
        check(lazy::divide(lazy::sin(lazy::multiply(a, b)), c),
              [](auto, float value) { EXPECT_EQ(value, 2.f); });
    });
}

TEST_F(MixedExpression, RequiresExactOperationTagsAndRechecksStorage) {
    // Second encoding of an add tree, one multiply, unknown operation,
    // missing child, trailing child, and incomplete three-bit token.
    for (auto key : {74753, 1409, 1793, 13443, 107521, (13441 << 1) | 1})
        EXPECT_FALSE(model(key).valid()) << key;
    ASSERT_TRUE(model(0x36db6db6db6db6d1ULL).valid());
    ASSERT_TRUE(model(56).valid());
    ASSERT_TRUE(model(76801).valid());
    auto expr = lazy::add(lazy::multiply(a, b), c);
    auto miss = lazy::optimize(model(56), expr, out);
    EXPECT_EQ(miss.choice().route, Route::automatic);
    auto plan = lazy::optimize(model(76801), expr, out);
    ASSERT_EQ(plan.choice().route, Route::fused);
    EXPECT_EQ(plan.scratch_size(), 0u);
    x.fill(2.f);
    y.fill(3.f);
    z.fill(4.f);
    ASSERT_EQ(miss.execute(), 0u);
    EXPECT_EQ(dst[0], 10.f);
    a = View{w.data(), n};
    w.fill(5.f);
    ASSERT_EQ(plan.execute(), 1u);
    EXPECT_EQ(dst[0], 19.f);
    dst.fill(-42.f);
    c = View{z.data(), n - 1};
    EXPECT_THROW(static_cast<void>(plan.execute()), std::invalid_argument);
    EXPECT_THROW(lazy::eval(expr, out), std::invalid_argument);
    for (auto value : dst)
        EXPECT_EQ(value, -42.f);
    c = View{z.data(), n};
    out = View{z.data() + 1, n};
    ASSERT_EQ(plan.execute(), 0u);
    for (std::size_t i = 0; i < n; ++i)
        EXPECT_EQ(out(i), 19.f);
    View empty{x.data(), 0};
    lazy::eval(lazy::sin(lazy::subtract(empty, empty)), empty);
    EXPECT_EQ(x[0], 2.f);
}
} // namespace
