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
#include "mdtensor/manipulation/copyto.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
    const auto B = md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

    md::copyto(A, B);

    const md::tensor<value_t, md::extents<std::size_t, 3>> expected{{1, 2, 3}};
    EXPECT_MD_EQ(A, expected);
}

TEST(run_time, 2) {
    using value_t = double;

    auto A =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4, 5, 6}, md::dims<2>{2, 3}};
    const auto B =
        md::tensor<value_t, md::dims<2>>{{4, 5, 6, 7, 8, 9}, md::dims<2>{2, 3}};

    md::copyto(A, B);

    const md::tensor<value_t, md::extents<std::size_t, 2, 3>> expected{
        {4, 5, 6, 7, 8, 9}};
    EXPECT_MD_EQ(A, expected);
}

TEST(compile_time, 1) {
    using value_t = double;

    static_assert([] {
        auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
        const auto B =
            md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

        md::copyto(A, B);

        constexpr md::tensor<value_t, md::extents<std::size_t, 3>> expected{
            {1, 2, 3}};
        return md_test::equal(A, expected);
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

        constexpr md::tensor<value_t, md::extents<std::size_t, 2, 3>> expected{
            {4, 5, 6, 7, 8, 9}};
        return md_test::equal(A, expected);
    }());
}