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
#include "mdtensor/math/cos.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{
        {0, std::numbers::pi_v<value_t> / 2., std::numbers::pi_v<value_t>},
        md::dims<1>{3}};
    const auto x_cos = md::cos(x);

    std::cout << "x_cos: " << md::to_string(x_cos) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{
        {1, 6.12303177e-17, -1}};
    ASSERT_MD_ALLCLOSE(x_cos, expected);
}

TEST(static_input, 1) {
    using value_t = double;
    using index_t = std::size_t;

    static constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{
        {0, std::numbers::pi_v<value_t> / 2., std::numbers::pi_v<value_t>}};
    static constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {1, 6.12303177e-17, -1}};

    md_test::check_cmath(
        [] { return std::cos(0.5); },
        [] {
            const auto out = md::cos(x);
            return md_test::compare<md_test::op::close>(out, expected).passed();
        });
}
