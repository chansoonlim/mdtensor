/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/math/log.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{
        {1, std::numbers::e_v<value_t>,
         std::numbers::e_v<value_t> * std::numbers::e_v<value_t>, 0},
        md::dims<1>{4}};
    const auto x_log = md::log(x);

    std::cout << "x_log: " << md::to_string(x_log) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 4>> expected{
        {0, 1, 2, -std::numeric_limits<value_t>::infinity()}};
    ASSERT_MD_ALLCLOSE(x_log, expected, 1e-04, 1e-08);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 4>>{
        {1, std::numbers::e_v<value_t>,
         std::numbers::e_v<value_t> * std::numbers::e_v<value_t>, 0}};
    constexpr auto x_log = md::log(x);

    std::cout << "x_log: " << md::to_string(x_log) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 4>> expected{
        {0, 1, 2, -std::numeric_limits<value_t>::infinity()}};
    STATIC_ASSERT_MD_ALLCLOSE(x_log, expected, 1e-04, 1e-08);
}
