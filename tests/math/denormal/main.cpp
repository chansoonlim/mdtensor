/**
 * @file
 * @brief Normal results and masks with subnormal operands or intermediates.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/logic/logic.hpp"
#include "mdtensor/math/math.hpp"
#endif

namespace md = mdtensor;

namespace {

template <typename T> auto bits(T v) {
    using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    return std::bit_cast<U>(v);
}

template <typename T> void check_distance() {
    // NumPy 2.3.5, explicitly typed arrays and tolerances. The inputs and
    // the negative remainder are normal. x-y and fmod(x,y) are not.
    using L = std::numeric_limits<T>;
    constexpr T base = T{4} * L::min();
    constexpr T step = T{4} * L::denorm_min();
    volatile T lower = base, upper = base + step, half = L::epsilon() / 2;
    const T x = upper, y = lower;
    EXPECT_FALSE(md::equal(x, y));
    for (T r : {T{}, static_cast<T>(half)}) {
        EXPECT_FALSE(md::isclose(x, y, r, T{0}));
        EXPECT_FALSE(md::allclose(x, y, r, T{0}));
    }
    EXPECT_TRUE(md::isclose(x, y, L::epsilon(), T{0}));
    EXPECT_TRUE(md::isclose(x, y, T{0}, step));
    EXPECT_FALSE(md::isclose(x, y, T{0}, step / 2));
    EXPECT_EQ(bits(md::remainder(x, -y)), bits(step - base));
    EXPECT_EQ(bits(md::remainder(-x, y)), bits(base - step));
    EXPECT_EQ(bits(md::remainder(x, y)), bits(step));
}

template <typename T> void check_mask() {
    using L = std::numeric_limits<T>;
    volatile T input = L::denorm_min();
    const T q = input;
    EXPECT_EQ(md::sign(q), 1);
    EXPECT_EQ(md::sign(-q), -1);
    EXPECT_FALSE(md::equal(q, T{}));
    EXPECT_TRUE(md::less(-q, T{}));
    EXPECT_FALSE(md::less_equal(q, -q));
    EXPECT_FALSE(md::isclose(q, T{}, T{}, T{}));
    EXPECT_FALSE(md::logical_not(q));
    EXPECT_TRUE(md::logical_and(q, -q));
    EXPECT_TRUE(md::logical_or(T{}, q));
    EXPECT_TRUE(md::logical_xor(q, T{}));
    using Shape = md::extents<std::size_t, 2>;
    const md::tensor<T, Shape> x{{q, -q}}, zero{{0, 0}};
    EXPECT_TRUE(md::all(x));
    EXPECT_TRUE(md::any(x));
    EXPECT_FALSE(md::array_equal(x, zero));
    EXPECT_TRUE(md::all(x, md::axes<0>{}));
    EXPECT_FALSE(md::any(zero, x));
    T out = 33;
    (void)md::add(T{2}, T{3}, out, q);
    EXPECT_EQ(out, 5);
    md::tensor<int, Shape> y{{1, 2}};
    (void)md::add(y, 2, y, x);
    EXPECT_EQ(y(0), 3);
    EXPECT_EQ(y(1), 4);
}

template <typename T> void check_math() {
    using L = std::numeric_limits<T>;
    constexpr T unit = L::denorm_min();
    constexpr T product = unit * L::max(), sum = unit + L::min();
    volatile T input = unit, large = L::max(), normal = L::min();
    const T q = input, m = large, t = normal;
    constexpr T reciprocal = T{1} / L::max();
    EXPECT_EQ(bits(md::divide(T{1}, m)), bits(reciprocal));
    EXPECT_EQ(bits(md::divide(T{-1}, m)), bits(-reciprocal));
    EXPECT_EQ(bits(md::atan2(T{1}, m)), bits(reciprocal));
    EXPECT_EQ(bits(md::atan2(T{-1}, m)), bits(-reciprocal));
    EXPECT_EQ(md::divide(q, q), T{1});
    EXPECT_EQ(md::divide(-q, q), T{-1});
    EXPECT_EQ(md::multiply(q, m), product);
    EXPECT_EQ(md::multiply(-m, q), -product);
    EXPECT_EQ(bits(md::add(q, t)), bits(sum));
    EXPECT_EQ(bits(md::subtract(t, -q)), bits(sum));
    EXPECT_EQ(bits(md::minimum(-q, T{})), bits(-unit));
    EXPECT_EQ(bits(md::maximum(q, T{})), bits(unit));
    EXPECT_EQ(bits(md::minimum(-q, t)), bits(-unit));
    EXPECT_EQ(bits(md::maximum(q, -t)), bits(unit));
    EXPECT_TRUE(md::isinf(md::divide(q, T{0})));
    EXPECT_TRUE(md::isnan(md::divide(q, L::quiet_NaN())));
    EXPECT_EQ(bits(md::divide(q, L::infinity())), bits(T{0}));
    EXPECT_EQ(bits(md::sin(q)), bits(unit));
    EXPECT_EQ(bits(md::tan(-q)), bits(-unit));
    EXPECT_NEAR(md::atan2(q, q), std::numbers::pi_v<T> / T{4},
                2 * L::epsilon());
    EXPECT_TRUE(md::isnan(md::remainder(q, L::quiet_NaN())));
    constexpr T root = md::sqrt(unit);
    EXPECT_NEAR(md::sqrt(q) / root, 1, 2 * L::epsilon());
    constexpr T log = md::log(unit);
    EXPECT_NEAR(md::log(q), log, std::abs(log) * 2 * L::epsilon());
}

} // namespace

TEST(Denormal, WidenOnlyAfterCalculation) {
    md_test::for_each_denormal_mode([] {
        volatile float base = 0x1p-126f, next = 0x1.000002p-126f;
        const float x = base, y = next;
        double dst = 0;
        (void)md::subtract(y, x, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::add(y, -x, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::multiply(x, 0.5f, dst);
        EXPECT_EQ(dst, 0x1p-127);
        (void)md::divide(x, 2.f, dst);
        EXPECT_EQ(dst, 0x1p-127);
        (void)md::remainder(y, x, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::atan2(x, 2.f, dst);
        EXPECT_EQ(dst, 0x1p-127);

        volatile float small = 0x1p-149f;
        const float t = small;
        (void)md::positive(t, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::negative(t, dst);
        EXPECT_EQ(dst, -0x1p-149);
        (void)md::absolute(-t, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::maximum(t, 0.f, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::minimum(-t, 0.f, dst);
        EXPECT_EQ(dst, -0x1p-149);
        (void)md::clip(t, 0.f, 1.f, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::sin(t, dst);
        EXPECT_EQ(dst, 0x1p-149);
        (void)md::tan(-t, dst);
        EXPECT_EQ(dst, -0x1p-149);
    });
}

TEST(Denormal, ExtremeAnglesRetainTheirQuadrant) {
    md_test::for_each_denormal_mode([] {
        const auto check = []<class T>() {
            volatile T tiny = std::numeric_limits<T>::denorm_min();
            volatile T large = std::numeric_limits<T>::max();
            constexpr auto pi = std::numbers::pi_v<T>;
            EXPECT_EQ(md::atan2(T(tiny), -T(large)), pi);
            EXPECT_EQ(md::atan2(-T(tiny), -T(large)), -pi);
            EXPECT_EQ(md::atan2(-T(large), T(tiny)), -pi / 2);
            EXPECT_EQ(md::atan2(T(large), -T(tiny)), pi / 2);
        };
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

TEST(Denormal, RemainderZeroTakesDivisorSign) {
    // NumPy 2.3.5. Compare the stored sign even under relaxed math.
    const auto check = []<typename T>() {
        volatile T a = 2, b = -1;
        EXPECT_EQ(bits(md::remainder(T(a), T(b))), bits(-T{0}));
        EXPECT_EQ(bits(md::remainder(-T(a), -T(b))), bits(T{0}));
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

template <md::Backend backend> void check_compare_loop() {
    using E = md::extents<std::size_t, 37>;
    constexpr auto tiny = std::numeric_limits<float>::denorm_min();
    volatile float sub = tiny, nan = std::numeric_limits<float>::quiet_NaN();
    const float cases[]{-sub, -0.f, 0.f, sub, nan};
    md::tensor<float, E> a{}, b{};
    for (std::size_t i = 0; i < a.size(); ++i)
        a(i) = cases[i % 5];
    constexpr auto policy = md::exec::accurate.on<backend>();
    const auto lt = md::less(policy, a, b);
    const auto le = md::less_equal(policy, a, b);
    const auto gt = md::greater(policy, a, b);
    const auto ge = md::greater_equal(policy, a, b);
    const auto eq = md::equal(policy, a, b);
    const auto ne = md::not_equal(policy, a, b);
    const auto close = md::isclose(policy, a, b, 0.f, 0.f);
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto k = i % 5;
        EXPECT_EQ(lt(i), k == 0);
        EXPECT_EQ(le(i), k <= 2);
        EXPECT_EQ(gt(i), k == 3);
        EXPECT_EQ(ge(i), k >= 1 && k <= 3);
        EXPECT_EQ(eq(i), k == 1 || k == 2);
        EXPECT_EQ(ne(i), !eq(i));
        EXPECT_EQ(close(i), eq(i));
    }
}

TEST(Denormal, ComparisonDispatchPreservesUnorderedValuesAndTails) {
    md_test::for_each_denormal_mode([] {
        check_compare_loop<md::Backend::AUTO>();
        check_compare_loop<md::Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
        check_compare_loop<md::Backend::OPENMP>();
#endif
    });
}

TEST(Denormal, NormalDistancesAndFloorRemainder) {
    md_test::for_each_denormal_mode([] {
        check_distance<float>();
        check_distance<double>();
    });
}

TEST(Denormal, CompareAndSelectBeforeReading) {
    md_test::for_each_denormal_mode([] {
        check_mask<float>();
        check_mask<double>();
    });
}

TEST(Denormal, NumericMaskUsesStoredMagnitudeAcrossLanes) {
    const auto check = []<class T>() {
        using U = decltype(bits(T{}));
        using E = md::extents<std::size_t, 17>;
        constexpr U high = U{1} << (std::numeric_limits<T>::digits - 1);
        constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
        volatile U inputs[] = {0, sign, 1, sign | 1, high - 1,
                               sign | (high - 1), high, sign | high};
        md_test::for_each_denormal_mode([&] {
            md::tensor<T, E> values{};
            md::tensor<int, E> result{};
            for (std::size_t i = 0; i < 17; ++i) {
                const U raw = inputs[(i + 2) % 8];
                values(i) = std::bit_cast<T>(raw);
                result(i) = -7;
            }
            const auto zero = md::logical_not(md::exec::simd, values);
            const auto signs = md::sign(values);
            (void)md::add(md::exec::simd, 2, 3, result, values);
            for (std::size_t i = 0; i < 17; ++i) {
                const auto j = (i + 2) % 8;
                EXPECT_EQ(zero(i), j < 2);
                EXPECT_EQ(signs(i), j < 2 ? 0 : (j % 2 ? -1 : 1));
                EXPECT_EQ(result(i), j < 2 ? -7 : 5);
            }
        });
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(Denormal, PreserveNormalResults) {
    md_test::for_each_denormal_mode([] {
        check_math<float>();
        check_math<double>();
        volatile float input = std::numeric_limits<float>::denorm_min();
        const float x = input;
        EXPECT_TRUE(md::equal(x, 0x1p-149));
        EXPECT_EQ(md::multiply<double>(x, 0x1p149), 1.);
        EXPECT_EQ(md::sqrt<double>(x), std::sqrt(0x1p-149));
    });
}

TEST(Denormal, SubnormalProductUsesOriginalRoundingBoundary) {
    // NumPy 2.3.5. Scaling to normal range gives an apparent halfway
    // case. The true product is just above (float) or below (double).
    md_test::for_each_denormal_mode([] {
        volatile float a = 0x1.6480e6p-5f, b = 0x1.babdfep-126f;
        volatile double c = -0x1.54a0a0932b253p-4, d = 0x1.1bea98ae0b4abp-1020;
        EXPECT_EQ(bits(md::multiply(float(a), float(b))),
                  bits(0x1.3447ap-130f));
        EXPECT_EQ(bits(md::multiply(double(c), double(d))),
                  bits(-0x0.5e716ddf1ab09p-1022));
    });
}

TEST(Denormal, SimdAndNativeAgreeAfterRuntimeModeChange) {
    using E = md::extents<std::size_t, 32>;
    using L = std::numeric_limits<float>;
    md_test::for_each_denormal_mode([] {
        volatile float tiny = L::denorm_min(), base = L::min();
        md::tensor<float, E> x{}, y{};
        for (std::size_t i = 0; i < x.size(); ++i) {
            x(i) = tiny;
            y(i) = base;
        }
        const auto sum = md::add(md::exec::simd, x, y);
        const auto ratio = md::divide(md::exec::simd, x, x);
        const auto diff = md::subtract(md::exec::native, sum, y);
        constexpr float expected = L::denorm_min() + L::min();
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_EQ(bits(sum(i)), bits(expected));
            EXPECT_EQ(ratio(i), 1);
            EXPECT_EQ(bits(diff(i)), bits(L::denorm_min()));
        }
    });
}

#ifdef MDTENSOR_USE_OPENMP
TEST(Denormal, ReusedTeamKeepsPartialRowsAndTails) {
    // Existing worker threads need not inherit subsequent caller mode changes.
    // Cover both an uneven partition and fewer rows than workers.
    using L = std::numeric_limits<float>;
    md_test::for_each_denormal_mode([] {
        volatile float tiny = L::denorm_min(), base = L::min();
        const auto run = [&](auto shape) {
            md::tensor<float, decltype(shape)> a(shape), b(shape);
            for (std::size_t i = 0; i < a.size(); ++i) {
                a.data()[i] = tiny;
                b.data()[i] = base;
            }
            const auto sum = md::add(md::exec::openmp, a, b);
            for (std::size_t i = 0; i < sum.size(); ++i)
                EXPECT_EQ(bits(sum.data()[i]),
                          bits(L::min() + L::denorm_min()));
        };
        run(md::dims<1>{37});
        run(md::dims<2>{3, 37});
    });
}
#endif
