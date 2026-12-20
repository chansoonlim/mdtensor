/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <limits>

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
        EXPECT_MD_EQ((md::divide<void, backend>(a, b)), expected);
        EXPECT_MD_EQ((md::divide<void, backend>(a, one)), expected);
        EXPECT_MD_EQ((md::divide<void, backend>(a, divisor)), expected);
    }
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
