/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/allclose.hpp"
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

    ASSERT_TRUE(
        md::allclose(x_log,
                     md::tensor<value_t, md::extents<index_t, 4>>{
                         {0, 1, 2, -std::numeric_limits<value_t>::infinity()}},
                     1e-04));
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 4>>{
        {1, std::numbers::e_v<value_t>,
         std::numbers::e_v<value_t> * std::numbers::e_v<value_t>, 0}};
    constexpr auto x_log = md::log(x);

    std::cout << "x_log: " << md::to_string(x_log) << std::endl;

    static_assert(
        md::allclose(x_log,
                     md::tensor<value_t, md::extents<index_t, 4>>{
                         {0, 1, 2, -std::numeric_limits<value_t>::infinity()}},
                     1e-04));
}
