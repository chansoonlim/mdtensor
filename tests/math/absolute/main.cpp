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
#include "mdtensor/math/absolute.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x =
        md::tensor<value_t, md::dims<1>>{{-1.2, 1.2}, md::dims<1>{2}};

    const auto x_abs = md::absolute(x);

    std::cout << "x_abs: " << md::to_string(x_abs) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{1.2, 1.2}};
    ASSERT_MD_ALLCLOSE(x_abs, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x =
        md::tensor<value_t, md::extents<index_t, 2>>{{-1.2, 1.2}};

    constexpr auto x_abs = md::absolute(x);

    std::cout << "x_abs: " << md::to_string(x_abs) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{1.2, 1.2}};
    STATIC_ASSERT_MD_ALLCLOSE(x_abs, expected);
}
