/**
 * @file
 * @brief Explicit element-wise computation types and C++ extensions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/linalg.hpp"
#include "mdtensor/math/math.hpp"
#endif

namespace {
namespace md = mdtensor;

// Test overload participation without instantiating an invalid function body.
template <typename D>
concept any_floating_loop = requires { md::atan2<D>(1, 2); } ||
                            requires { md::cos<D>(1); } ||
                            requires { md::deg2rad<D>(1); } ||
                            requires { md::divide<D>(1, 2); } ||
                            requires { md::log<D>(1); } ||
                            requires { md::rad2deg<D>(1); } ||
                            requires { md::sin<D>(1); } ||
                            requires { md::sqrt<D>(1); } ||
                            requires { md::tan<D>(1); };

template <typename D, typename T>
concept any_arithmetic_loop = requires(T x) { md::absolute<D>(x); } ||
                              requires(T x) { md::add<D>(x, 1); } ||
                              requires(T x) { md::maximum<D>(1, x); } ||
                              requires(T x) { md::minimum<D>(x, 1); } ||
                              requires(T x) { md::multiply<D>(1, x); } ||
                              requires(T x) { md::negative<D>(x); } ||
                              requires(T x) { md::positive<D>(x); } ||
                              requires(T x) { md::remainder<D>(x, 2); } ||
                              requires(T x) { md::subtract<D>(1, x); };

template <typename D, typename Min, typename Max>
concept can_clip = requires(Min lo, Max hi) { md::clip<D>(true, lo, hi); };

template <typename D, typename T>
concept can_sign = requires(T x) { md::sign<D>(x); };

TEST(ElementwiseDtype, FloatingFunctionsRequireFloatingDtype) {
    static_assert(!any_floating_loop<int> && !any_floating_loop<bool>);
    static_assert(std::same_as<decltype(md::sin<float>(1)), float>);
    static_assert(std::same_as<decltype(md::atan2<double>(1, 2)), double>);
    static_assert(md::divide<float>(1, 2) == 0.5f);
    EXPECT_NEAR(md::deg2rad<double>(180), 3.141592653589793, 1e-14);
}

TEST(ElementwiseDtype, SameKindChecksEachSuppliedOperand) {
    using Row = md::tensor<double, md::extents<std::size_t, 2>>;
    static_assert(!any_arithmetic_loop<int, double>);
    static_assert(!any_arithmetic_loop<int, Row>);
    static_assert(!any_arithmetic_loop<unsigned, int>);
    static_assert(md::multiply<int>(2u, 4) == 8);
    static_assert(md::subtract<float>(1.5, 1u) == 0.5f);
    static_assert(md::add<std::uint8_t>(std::uint16_t{255}, true) == 0);
    static_assert(md::multiply<bool>(true, true));
    static_assert(md::remainder(true, true) == 0);

    using None = std::nullopt_t;
    static_assert(!can_clip<int, double, None> && !can_clip<int, None, Row>);
    static_assert(!can_clip<bool, None, None>);
    static_assert(can_clip<bool, bool, None>);
    static_assert(md::clip<int>(3u, std::nullopt, 2) == 2);
    static_assert(md::clip<int>(3u, 4, std::nullopt) == 4);
}

TEST(ElementwiseDtype, ExplicitSignAndSignedIntegerExtension) {
    static_assert(!can_sign<bool, int> && !can_sign<unsigned, int>);
    static_assert(!can_sign<unsigned, double>);
    static_assert(std::same_as<decltype(md::sign<unsigned>(3u)), unsigned>);
    static_assert(md::sign(255) == 1 && md::sign<void>(255) == 1);
    static_assert(md::sign<std::int8_t>(255) == -1);
    static_assert(md::sign<float>(1e-100) == 0.0f);
    static_assert(md::sign<int>(-0.5) == -1);
    static_assert(md::sign<int>(std::numeric_limits<double>::quiet_NaN()) == 0);
    using Shape = md::extents<std::size_t, 2>;
    constexpr md::tensor<double, Shape> x{{-0.5, 0.5}};
    constexpr md::tensor<bool, Shape> mask{{true, false}};
    md::tensor<int, Shape> out{{9, 9}};
    static_cast<void>(md::sign<int>(x, out, mask));
    EXPECT_EQ(out(0), -1);
    EXPECT_EQ(out(1), 9);
}

TEST(ElementwiseDtype, DotKeepsItsOwnComputationType) {
    constexpr md::tensor<double, md::extents<std::size_t, 2>> x{{2.9, 3.9}};
    static_assert(md::dot<int>(2.9, 3.9) == 6);
    constexpr auto y = md::dot<int>(x, 2.9);
    static_assert(y(0) == 4 && y(1) == 6);
    static_assert(md::dot<int>(x, x) == 13);
}
} // namespace
