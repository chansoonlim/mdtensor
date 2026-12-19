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
#include "mdtensor/math/sqrt.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{{1, 4, 9}, md::dims<1>{3}};
    const auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{{1, 2, 3}};
    ASSERT_MD_ALLCLOSE(x_sqrt, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{
        {4, -1, std::numeric_limits<value_t>::infinity()}, md::dims<1>{3}};
    const auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{
        {2, std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()}};
    ASSERT_MD_ALLCLOSE(x_sqrt, expected, 1e-05, 1e-08, true);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{{1, 4, 9}};
    constexpr auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{{1, 2, 3}};
    STATIC_ASSERT_MD_ALLCLOSE(x_sqrt, expected);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{
        {4, -1, std::numeric_limits<value_t>::infinity()}};
    constexpr auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {2, std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()}};
    STATIC_ASSERT_MD_ALLCLOSE(x_sqrt, expected, 1e-05, 1e-08, true);
}
