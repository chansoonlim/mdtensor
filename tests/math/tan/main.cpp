/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/cmath.hpp"

#include <numbers>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/math/tan.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{
        {-std::numbers::pi_v<value_t>, std::numbers::pi_v<value_t> / 2.,
         std::numbers::pi_v<value_t>},
        md::dims<1>{3}};
    const auto x_tan = md::tan(x);

    std::cout << "x_tan: " << md::to_string(x_tan) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{
        {1.22460635e-16, 1.63317787e+16, -1.22460635e-16}};
    ASSERT_MD_ALLCLOSE(x_tan, expected, 1e-04, 1e-08);
}

TEST(static_input, 1) {
    using value_t = double;
    using index_t = std::size_t;

    static constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{
        {-std::numbers::pi_v<value_t>, std::numbers::pi_v<value_t> / 2.,
         std::numbers::pi_v<value_t>}};
    static constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {1.22460635e-16, 1.63317787e+16, -1.22460635e-16}};

    md_test::check_cmath([] { return std::tan(0.5); },
                         [] {
                             const auto out = md::tan(x);
                             constexpr md_test::tolerance tol{1e-04, 1e-08};
                             return md_test::compare<md_test::op::close>(
                                        out, expected, tol)
                                 .passed();
                         });
}
