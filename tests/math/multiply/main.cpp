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
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/math/multiply.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;
using namespace md::operators;

TEST(run_time, 1) {
    const auto out = md::multiply(2.0, 4.0);

    std::cout << "out: " << out << std::endl;

    ASSERT_EQ(out, 8.0);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = md::multiply(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 4, 0, 4, 10, 0, 7, 16}};
    ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = x1 * x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 4, 0, 4, 10, 0, 7, 16}};
    ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(compile_time, 1) {
    constexpr auto out = md::multiply(2.0, 4.0);

    std::cout << "out: " << out << std::endl;

    static_assert(out == 8.0);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();
    constexpr auto out = md::multiply(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 4, 0, 4, 10, 0, 7, 16}};
    STATIC_ASSERT_MD_ALLCLOSE(out, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();
    constexpr auto out = x1 * x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 4, 0, 4, 10, 0, 7, 16}};
    STATIC_ASSERT_MD_ALLCLOSE(out, expected);
}
