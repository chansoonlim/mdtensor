/**
 * @file
 * @brief test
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
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/math/divide.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;
using namespace md::operators;

TEST(run_time, 1) {
    const auto out = md::divide(2.0, 4.0);

    std::cout << "out: " << out << std::endl;

    ASSERT_EQ(out, 0.5);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = md::divide(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {std::numeric_limits<double>::quiet_NaN(), 1., 1.,
         std::numeric_limits<double>::infinity(), 4., 2.5,
         std::numeric_limits<double>::infinity(), 7., 4.}};
    ASSERT_MD_ALLCLOSE(out, expected, 1e-05, 1e-08, true);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = x1 / x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {std::numeric_limits<double>::quiet_NaN(), 1., 1.,
         std::numeric_limits<double>::infinity(), 4., 2.5,
         std::numeric_limits<double>::infinity(), 7., 4.}};
    ASSERT_MD_ALLCLOSE(out, expected, 1e-05, 1e-08, true);
}

TEST(compile_time, 1) {
    constexpr auto out = md::divide(2.0, 4.0);

    std::cout << "out: " << out << std::endl;

    static_assert(out == 0.5);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();

    // NOTE: (0.0 / 0.0) is not a constant expression
    const auto out = md::divide(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {std::numeric_limits<double>::quiet_NaN(), 1., 1.,
         std::numeric_limits<double>::infinity(), 4., 2.5,
         std::numeric_limits<double>::infinity(), 7., 4.}};
    ASSERT_MD_ALLCLOSE(out, expected, 1e-05, 1e-08, true);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();

    // NOTE: (0.0 / 0.0) is not a constant expression
    const auto out = x1 / x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {std::numeric_limits<double>::quiet_NaN(), 1., 1.,
         std::numeric_limits<double>::infinity(), 4., 2.5,
         std::numeric_limits<double>::infinity(), 7., 4.}};
    ASSERT_MD_ALLCLOSE(out, expected, 1e-05, 1e-08, true);
}

namespace {
template <typename T, md::Backend backend>
void check_broadcast_division() {
    // NumPy 2.3.5 gives the same result for scalar and array divisors.
    // All inputs and quotients here are normal, but the reciprocal of
    // the divisor would be subnormal under fast-math.
    constexpr auto large = T{2} / std::numeric_limits<T>::min();
    static_assert(md::divide(large / 2, large) == T{0.5});
    using Vector = md::tensor<T, md::extents<std::size_t, 256>>;
    Vector a{}, b{}, expected{};
    for (T value : {large, -large}) {
        volatile T source = value;
        const T divisor = source;
        const md::tensor<T, md::extents<std::size_t, 1>> one{{divisor}};
        for (std::size_t i = 0; i < a.size(); ++i) {
            a(i) = i % 2 ? large : large / 2;
            b(i) = divisor;
            expected(i) = (value > 0 ? 1 : -1) * (i % 2 ? T{1} : T{0.5});
        }
        constexpr auto policy = md::exec::accurate.on<backend>();
        EXPECT_MD_EQ((md::divide(policy, a, b)), expected);
        EXPECT_MD_EQ((md::divide(policy, a, one)), expected);
        EXPECT_MD_EQ((md::divide(policy, a, divisor)), expected);
    }
}

TEST(Divide, BroadcastRangeBoundaries) {
    // NumPy float32/float64 round these exact quotients to max(). A
    // rounded reciprocal can instead send the whole vector to infinity.
    const auto check = []<class T>(T x, T y) {
        using L = std::numeric_limits<T>;
        using E = md::extents<std::size_t, 512>;
        constexpr T t = L::min();
        constexpr T tiny = t / 4;
        md_test::for_each_denormal_mode([&] {
            volatile T source = x, divisor = y, small = tiny;
            const T a = source, d = divisor, b = small;
            md::tensor<T, E> values{};
            for (std::size_t i = 0; i < values.size(); ++i)
                values(i) = i % 2 ? a : -a;
            const auto result = md::divide(values, d);
            for (std::size_t i = 0; i < values.size(); ++i)
                ASSERT_EQ(result(i), i % 2 ? L::max() : -L::max());

            // Check genuine overflow, infinities and division by zero
            // separately. A blanket clamp to max() would be incorrect.
            values(0) = L::max();
            values(1) = L::infinity();
            values(2) = 0;
            const md::tensor<T, md::extents<std::size_t, 1>> one{{-d}};
            const auto other = md::divide(values, one);
            EXPECT_EQ(other(0), -L::infinity());
            EXPECT_EQ(other(1), -L::infinity());
            EXPECT_EQ(other(3), -L::max());
            const auto zero = md::divide(values, T{0});
            EXPECT_TRUE(std::isnan(zero(2)));
            EXPECT_EQ(zero(3), L::infinity());

            for (std::size_t i = 0; i < values.size(); ++i)
                values(i) = i % 3 == 0 ? t : i % 3 == 1 ? -t : 0;
            const auto quotient = md::divide(values, b);
            for (std::size_t i = 0; i < values.size(); ++i)
                ASSERT_EQ(quotient(i), i % 3 == 0 ? 4 : i % 3 == 1 ? -4 : 0);

            using U = std::conditional_t<sizeof(T) == 4, std::uint32_t,
                                         std::uint64_t>;
            constexpr U sign =
                U{1} << (std::numeric_limits<U>::digits - 1);
            volatile T negative_zero = std::bit_cast<T>(sign);
            values(0) = negative_zero;
            values(1) = T{0};
            const auto zeros = md::divide(values, -b);
            EXPECT_EQ(std::bit_cast<U>(zeros(0)), U{0});
            EXPECT_EQ(std::bit_cast<U>(zeros(1)), sign);
            EXPECT_EQ(std::bit_cast<U>(md::divide(T{0}, -b)), sign);

            // Promotion from unsigned exposes a known numerator sign.
            md::tensor<unsigned, E> integers{};
            integers(1) = 1;
            const auto promoted = md::divide<T>(integers, b);
            for (std::size_t i = 0; i < integers.size(); ++i)
                ASSERT_EQ(promoted(i), i == 1 ? L::infinity() : 0);
            if constexpr (std::is_same_v<T, float>) {
                volatile T near_min = 0x1.f00002p-124f;
                for (std::size_t i = 0; i < integers.size(); ++i)
                    integers(i) = 31;
                const auto high = md::divide<T>(integers, T(near_min));
                for (std::size_t i = 0; i < integers.size(); ++i)
                    ASSERT_EQ(high(i), L::max());
            }
        });
    };
    check(0x1.bffffep+118f, 0x1.cp-10f);
    check(0x1.a3fffffffffffp+1018, 0x1.a4p-6);
}

TEST(Divide, LargeBroadcastDivisors) {
    check_broadcast_division<float, md::Backend::AUTO>();
    check_broadcast_division<double, md::Backend::AUTO>();
    check_broadcast_division<float, md::Backend::SIMD>();
    check_broadcast_division<double, md::Backend::NATIVE>();
#ifdef MDTENSOR_USE_OPENMP
    check_broadcast_division<float, md::Backend::OPENMP>();
    check_broadcast_division<double, md::Backend::OPENMP>();
#endif
}
} // namespace
