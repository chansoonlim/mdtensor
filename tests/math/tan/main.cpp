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

    ASSERT_TRUE(
        md::allclose(x_tan,
                     md::tensor<value_t, md::extents<index_t, 3>>{
                         {1.22460635e-16, 1.63317787e+16, -1.22460635e-16}},
                     1e-04));
}

#ifdef REAL_GCC

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{
        {-std::numbers::pi_v<value_t>, std::numbers::pi_v<value_t> / 2.,
         std::numbers::pi_v<value_t>}};
    constexpr auto x_tan = md::tan(x);

    std::cout << "x_tan: " << md::to_string(x_tan) << std::endl;

    static_assert(
        md::allclose(x_tan,
                     md::tensor<value_t, md::extents<index_t, 3>>{
                         {1.22460635e-16, 1.63317787e+16, -1.22460635e-16}},
                     1e-04));
}

#endif
