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
#include "mdtensor/math/sign.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{{-5, 4.5}, md::dims<1>{2}};

    const auto a_sign = md::sign(a);

    std::cout << "a_sign: " << md::to_string(a_sign) << std::endl;

    const md::tensor<int, md::extents<index_t, 2>> expected{{-1, 1}};
    ASSERT_MD_EQ(a_sign, expected);
}

TEST(run_time, 2) { ASSERT_EQ(md::sign(0), 0); }

TEST(compile_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{-5, 4.5}};

    constexpr auto a_sign = md::sign(a);

    std::cout << "a_sign: " << md::to_string(a_sign) << std::endl;

    constexpr md::tensor<int, md::extents<index_t, 2>> expected{{-1, 1}};
    STATIC_ASSERT_MD_EQ(a_sign, expected);
}

TEST(compile_time, 2) { static_assert(md::sign(0) == 0); }
