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
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
    const auto B = md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

    md::copyto(A, B);

    EXPECT_TRUE(md::array_equal(
        A, md::tensor<value_t, md::extents<std::size_t, 3>>{{1, 2, 3}}));
}

TEST(run_time, 2) {
    using value_t = double;

    auto A =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4, 5, 6}, md::dims<2>{2, 3}};
    const auto B =
        md::tensor<value_t, md::dims<2>>{{4, 5, 6, 7, 8, 9}, md::dims<2>{2, 3}};

    md::copyto(A, B);

    EXPECT_TRUE(
        md::array_equal(A, md::tensor<value_t, md::extents<std::size_t, 2, 3>>{
                               {4, 5, 6, 7, 8, 9}}));
}

TEST(compile_time, 1) {
    using value_t = double;

    static_assert([] {
        auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
        const auto B =
            md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

        md::copyto(A, B);

        return md::array_equal(
            A, md::tensor<value_t, md::extents<std::size_t, 3>>{{1, 2, 3}});
    }());
}

TEST(compile_time, 2) {
    using value_t = double;

    static_assert([] {
        auto A = md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4, 5, 6},
                                                  md::dims<2>{2, 3}};
        const auto B = md::tensor<value_t, md::dims<2>>{{4, 5, 6, 7, 8, 9},
                                                        md::dims<2>{2, 3}};

        md::copyto(A, B);

        return md::array_equal(
            A, md::tensor<value_t, md::extents<std::size_t, 2, 3>>{
                   {4, 5, 6, 7, 8, 9}});
    }());
}