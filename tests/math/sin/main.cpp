/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/cmath.hpp"

#include <cstdint>
#include <numbers>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/math/deg2rad.hpp"
#include "mdtensor/math/sin.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    ASSERT_EQ(md::sin(std::numbers::pi_v<value_t> / value_t{2}), 1);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::deg2rad(
        md::tensor<value_t, md::dims<1>>{{0, 30, 45, 60, 90}, md::dims<1>{5}});
    const auto x_sin = md::sin(x);

    std::cout << "x_sin: " << md::to_string(x_sin) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0.5, 0.70710678, 0.8660254, 1}};
    ASSERT_MD_ALLCLOSE(x_sin, expected);
}

TEST(static_input, 1) {
    md_test::check_cmath([] { return std::sin(std::numbers::pi / 2); },
                         [] { return md::sin(std::numbers::pi / 2) == 1; });
}

TEST(static_input, 2) {
    using value_t = double;
    using index_t = std::size_t;

    static constexpr auto x = md::deg2rad(
        md::tensor<value_t, md::extents<index_t, 5>>{{0, 30, 45, 60, 90}});
    static constexpr md::tensor<value_t, md::extents<index_t, 5>> expected{
        {0, 0.5, 0.70710678, 0.8660254, 1}};

    md_test::check_cmath(
        [] { return std::sin(0.5); },
        [] {
            const auto out = md::sin(x);
            return md_test::compare<md_test::op::close>(out, expected).passed();
        });
}

TEST(Sin, SmallIntegersUseFloat) {
    // NumPy 2.3.5 may default to float16 for int8. Check its float32 form.
    static_assert(std::is_same_v<decltype(md::sin(std::int8_t{1})), float>);
    static_assert(std::is_same_v<decltype(md::sin(std::uint8_t{1})), float>);
    EXPECT_FLOAT_EQ(md::sin(std::int8_t{1}), 0.84147096f);
}
