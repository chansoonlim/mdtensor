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
#include "mdtensor/creation/eye.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<value_t>(2);

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 0, 0, 1}};
    EXPECT_MD_EQ(out, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<value_t>(3, 1);

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 0, 0, 0, 1, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<2, value_t>();

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 0, 0, 1}};
    EXPECT_MD_EQ(out, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::eye<3, value_t>(1);

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 1, 0, 0, 0, 1, 0, 0, 0}};
    EXPECT_MD_EQ(out, expected);
}

namespace {
template <typename T>
concept eye_shape = requires(T shape) { md::eye(shape); };

TEST(Eye, RejectUnsupportedShapeBeforeOverloadSelection) {
    static_assert(eye_shape<unsigned> && eye_shape<md::dims<2>>);
    static_assert(!eye_shape<double> && !eye_shape<bool>);
    static_assert(!eye_shape<md::dims<1>>);
}
} // namespace
