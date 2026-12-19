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
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/math/remainder.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;
using namespace md::operators;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x1 = md::tensor<value_t, md::dims<1>>{{4, 7}, md::dims<1>{2}};
    const auto x2 = md::tensor<value_t, md::dims<1>>{{2, 3}, md::dims<1>{2}};
    const auto out = md::remainder(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 1}};
    ASSERT_MD_EQ(out, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x1 = md::arange(7);
    const auto out = md::remainder(x1, 5);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 7>> expected{
        {0, 1, 2, 3, 4, 0, 1}};
    ASSERT_MD_EQ(out, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x1 = md::arange(7);
    const auto out = x1 % 5;

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 7>> expected{
        {0, 1, 2, 3, 4, 0, 1}};
    ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x1 = md::tensor<value_t, md::extents<index_t, 2>>{{4, 7}};
    constexpr auto x2 = md::tensor<value_t, md::extents<index_t, 2>>{{2, 3}};
    constexpr auto out = md::remainder(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 1}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x1 = md::arange<7, value_t>();
    constexpr auto out = md::remainder(x1, 5);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 7>> expected{
        {0, 1, 2, 3, 4, 0, 1}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x1 = md::arange<7, value_t>();
    constexpr auto out = x1 % 5;

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 7>> expected{
        {0, 1, 2, 3, 4, 0, 1}};
    STATIC_ASSERT_MD_EQ(out, expected);
}
