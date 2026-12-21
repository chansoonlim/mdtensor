/**
 * @file
 * @brief Normal operands can still underflow during triangular substitution.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/property.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace {
namespace md = mdtensor;
using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
using Vector = md::tensor<double, md::extents<std::size_t, 2>>;

// A correct estimate may be one ulp below min(). Decode that binade
// without multiplying a subnormal operand with DAZ enabled.
double in_units(double x) {
    const auto bits = std::bit_cast<std::uint64_t>(x);
    const auto fraction = bits & 0x7fffffffffffffffULL;
    if (fraction < (1ULL << 52)) {
        return static_cast<double>(fraction) *
               (bits >> 63 ? -0x1p-52 : 0x1p-52);
    }
    return x * 0x1p1022;
}

TEST(Stability, NormalRhsCanLoseAnEntireComponent) {
    md_test::for_each_denormal_mode([] {
        const volatile double tiny = 0x1p-1022;
        const double t = tiny;
        const Matrix a{{1, .125, -.75, .75}};
        const Vector b{{1.125 * t, -1.6875 * t}};
        const auto [x, ok] = md::linalg::solve(a, b);
        ASSERT_TRUE(ok);
        EXPECT_NEAR(in_units(x(0)), 1.25, 1e-14);
        EXPECT_NEAR(in_units(x(1)), -1., 1e-14);

        // The other column uses ordinary units and the same factorization.
        const Matrix rhs{{1.125, b(0), -1.6875, b(1)}};
        const auto [y, valid] = md::linalg::solve(a, rhs);
        ASSERT_TRUE(valid);
        EXPECT_NEAR(y(0, 0), 1.25, 1e-14);
        EXPECT_NEAR(y(1, 0), -1., 1e-14);
        EXPECT_NEAR(in_units(y(0, 1)), y(0, 0), 1e-14);
        EXPECT_NEAR(in_units(y(1, 1)), y(1, 0), 1e-14);
    });
}

TEST(Stability, InverseOfLargeTriangleRetainsSubnormalEntries) {
    md_test::for_each_denormal_mode([] {
        const volatile double large = 0x1.8p1022;
        const double h = large;
        const auto [x, ok] = md::linalg::inv(Matrix{{h, h, 0, h}});
        ASSERT_TRUE(ok);
        // Check h*inv(A), allowing rounding in the subnormal binade.
        EXPECT_NEAR(1.5 * in_units(x(0, 0)), 1., 1e-14);
        EXPECT_NEAR(1.5 * in_units(x(0, 1)), -1., 1e-14);
        EXPECT_NEAR(1.5 * in_units(x(1, 0)), 0., 1e-14);
        EXPECT_NEAR(1.5 * in_units(x(1, 1)), 1., 1e-14);
    });
}
} // namespace
