/**
 * @file
 * @brief C++20 constant-expression tensor assertions without GoogleTest.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "compare.hpp"

#define MDTENSOR_STATIC_CHECK(kind, a, b, ...)                                 \
    static_assert(::md_test::compare<::md_test::op::kind>(                     \
                      (a), (b), ::md_test::tolerance(__VA_ARGS__))             \
                      .passed(),                                               \
                  "Tensor " #kind " failed for " #a " and " #b)

#define STATIC_ASSERT_MD_EQ(a, b) MDTENSOR_STATIC_CHECK(eq, a, b)
#define STATIC_ASSERT_MD_EQ_NAN(a, b) MDTENSOR_STATIC_CHECK(eq_nan, a, b)
#define STATIC_ASSERT_MD_NE(a, b) MDTENSOR_STATIC_CHECK(ne, a, b)
#define STATIC_ASSERT_MD_LT(a, b) MDTENSOR_STATIC_CHECK(lt, a, b)
#define STATIC_ASSERT_MD_LE(a, b) MDTENSOR_STATIC_CHECK(le, a, b)
#define STATIC_ASSERT_MD_GT(a, b) MDTENSOR_STATIC_CHECK(gt, a, b)
#define STATIC_ASSERT_MD_GE(a, b) MDTENSOR_STATIC_CHECK(ge, a, b)
#define STATIC_ASSERT_MD_NEAR(a, b, error)                                     \
    MDTENSOR_STATIC_CHECK(near_abs, a, b, 0., static_cast<double>(error))
#define STATIC_ASSERT_MD_ALLCLOSE(a, b, ...)                                   \
    MDTENSOR_STATIC_CHECK(close, a, b, __VA_ARGS__)

#define STATIC_ASSERT_MD_ALL(...)                                              \
    MDTENSOR_STATIC_CHECK(all, (__VA_ARGS__), true)
#define STATIC_ASSERT_MD_ANY(...)                                              \
    MDTENSOR_STATIC_CHECK(any, (__VA_ARGS__), true)
#define STATIC_ASSERT_MD_NONE(...)                                             \
    MDTENSOR_STATIC_CHECK(none, (__VA_ARGS__), false)
