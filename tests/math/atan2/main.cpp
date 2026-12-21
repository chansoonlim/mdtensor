/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/cmath.hpp"

#include <cfenv>
#include <concepts>
#include <cstdint>
#include <limits>
#include <numbers>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/math/atan2.hpp"
#include "mdtensor/math/rad2deg.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using index_t = std::size_t;

    const auto x = md::tensor<int, md::dims<1>>{{-1, 1, 1, -1}, md::dims<1>{4}};
    const auto y = md::tensor<int, md::dims<1>>{{-1, -1, 1, 1}, md::dims<1>{4}};
    const auto out = md::rad2deg(md::atan2(y, x));

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<double, md::extents<index_t, 4>> expected{
        {-135., -45., 45., 135.}};
    ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto y = md::tensor<value_t, md::dims<1>>{{1., -1.}, md::dims<1>{2}};
    const auto x = md::tensor<value_t, md::dims<1>>{{0., 0.}, md::dims<1>{2}};
    const auto out = md::atan2(y, x);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2>> expected{
        {1.57079633, -1.57079633}};
    ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto y = md::tensor<value_t, md::dims<1>>{
        {0., 0., std::numeric_limits<value_t>::infinity()}, md::dims<1>{3}};
    const auto x = md::tensor<value_t, md::dims<1>>{
        {0., -0., std::numeric_limits<value_t>::infinity()}, md::dims<1>{3}};
    const auto out = md::atan2(y, x);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{
        {0., 3.14159265, 0.78539816}};
    ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(static_input, 1) {
    using value_t = double;
    using index_t = std::size_t;

    using input_t = md::tensor<int, md::extents<index_t, 4>>;
    static constexpr input_t x{{-1, 1, 1, -1}};
    static constexpr input_t y{{-1, -1, 1, 1}};
    static constexpr md::tensor<double, md::extents<index_t, 4>> expected{
        {-135., -45., 45., 135.}};

    md_test::check_cmath(
        [] { return std::atan2(1., -1.); },
        [] {
            const auto out = md::rad2deg(md::atan2<value_t>(y, x));
            return md_test::compare<md_test::op::close>(out, expected).passed();
        });
}

TEST(static_input, 2) {
    using value_t = double;
    using index_t = std::size_t;

    using input_t = md::tensor<value_t, md::extents<index_t, 2>>;
    static constexpr input_t y{{1., -1.}};
    static constexpr input_t x{{0., 0.}};
    static constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{
        {1.57079633, -1.57079633}};

    md_test::check_cmath(
        [] { return std::atan2(1., 0.); },
        [] {
            const auto out = md::atan2(y, x);
            return md_test::compare<md_test::op::close>(out, expected).passed();
        });
}

TEST(static_input, 3) {
    using value_t = double;
    using index_t = std::size_t;

    using input_t = md::tensor<value_t, md::extents<index_t, 3>>;
    constexpr auto inf = std::numeric_limits<value_t>::infinity();
    static constexpr input_t y{{0., 0., inf}};
    static constexpr input_t x{{0., -0., inf}};
    static constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {0., 3.14159265, 0.78539816}};

    md_test::check_cmath(
        [] { return std::atan2(inf, inf); },
        [] {
            const auto out = md::atan2(y, x);
            return md_test::compare<md_test::op::close>(out, expected).passed();
        });
}

TEST(Atan2, FloatingLoopUsesOriginalWidths) {
    // NumPy 2.3.5 selects float32 for int16/uint16 and float64 for int32.
    constexpr auto y = std::int16_t{1};
    constexpr auto x = std::uint16_t{2};
    static_assert(std::same_as<decltype(md::atan2(y, x)), float>);
    static_assert(std::same_as<decltype(md::atan2(x, y)), float>);
    static_assert(
        std::same_as<decltype(md::atan2(std::int32_t{1}, x)), double>);
    static_assert(std::same_as<decltype(md::atan2<double>(y, x)), double>);
    float out = 0.f;
    static_cast<void>(md::atan2(y, x, out));
    EXPECT_NEAR(out, 0.46364763f, 1e-7f);
}

TEST(Atan2, ExtremeExponentGapPreservesConstantEvaluation) {
    const auto check = []<typename T>() {
        using L = std::numeric_limits<T>;
        md_test::check_cmath(
            [] { return std::atan2(L::max(), L::denorm_min()); },
            [] {
                return md::atan2(L::max(), L::denorm_min()) ==
                       std::numbers::pi_v<T> / 2;
            });
        volatile T large = L::max(), tiny = L::denorm_min();
        std::feclearexcept(FE_OVERFLOW);
        const auto angle = md::atan2(T(large), T(tiny));
        const auto negative = md::atan2(-T(tiny), -T(large));
        EXPECT_EQ(std::fetestexcept(FE_OVERFLOW), 0);
        EXPECT_EQ(angle, std::numbers::pi_v<T> / 2);
        EXPECT_EQ(negative, -std::numbers::pi_v<T>);
    };
    check.template operator()<float>();
    check.template operator()<double>();
}
