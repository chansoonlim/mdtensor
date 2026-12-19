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
#include "mdtensor/manipulation/flatten.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4}, md::dims<2>{2, 2}};

    const md::tensor<value_t, md::extents<index_t, 4>> expected{{1, 2, 3, 4}};
    EXPECT_MD_EQ(md::flatten(a), expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 4}};

    constexpr md::tensor<value_t, md::extents<index_t, 4>> expected{
        {1, 2, 3, 4}};
    STATIC_ASSERT_MD_EQ(md::flatten(a), expected);
}

TEST(Flatten, ScalarCreatesOneOwnedElement) {
    // NumPy 2.3.5: np.asarray(7, dtype=np.int32).flatten().shape == (1,)
    constexpr auto result = md::flatten(7);
    static_assert(md::mdarray_c<decltype(result)>);
    static_assert(decltype(result)::static_extent(0) == 1 && result(0) == 7);
    int value = 32;
    auto copy = md::flatten(value);
    copy(0) = 2;
    EXPECT_EQ(value, 32);
}
