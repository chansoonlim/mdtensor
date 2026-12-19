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
#include "mdtensor/math/clip.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(10);
    const auto out1 = md::clip(a, 1, 8);
    const auto out2 = md::clip(a, 8, 1);

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected1{
        {1, 1, 2, 3, 4, 5, 6, 7, 8, 8}};
    ASSERT_MD_EQ(out1, expected1);
    const md::tensor<value_t, md::extents<index_t, 10>> expected2{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    ASSERT_MD_EQ(out2, expected2);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    auto a = md::arange(10);

    static_cast<void>(md::clip(a, 3, 6, a));

    std::cout << "a: " << md::to_string(a) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 3, 3, 3, 4, 5, 6, 6, 6, 6}};
    ASSERT_MD_EQ(a, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a = md::arange(10);
    const auto out = md::clip(a,
                              md::tensor<value_t, md::extents<index_t, 10>>{
                                  {3, 4, 1, 1, 1, 4, 4, 4, 4, 4}},
                              8);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 4, 2, 3, 4, 5, 6, 7, 8, 8}};
    ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<10>();
    constexpr auto out1 = md::clip(a, 1, 8);
    constexpr auto out2 = md::clip(a, 8, 1);

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected1{
        {1, 1, 2, 3, 4, 5, 6, 7, 8, 8}};
    STATIC_ASSERT_MD_EQ(out1, expected1);
    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected2{
        {1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
    STATIC_ASSERT_MD_EQ(out2, expected2);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    static_assert([&]() {
        auto a = md::arange<10>();

        static_cast<void>(md::clip(a, 3, 6, a));

        constexpr md::tensor<value_t, md::extents<index_t, 10>> expected{
            {3, 3, 3, 3, 4, 5, 6, 6, 6, 6}};
        return md_test::equal(a, expected);
    }());
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::arange<10>();
    constexpr auto out = md::clip(a,
                                  md::tensor<value_t, md::extents<index_t, 10>>{
                                      {3, 4, 1, 1, 1, 4, 4, 4, 4, 4}},
                                  8);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 10>> expected{
        {3, 4, 2, 3, 4, 5, 6, 7, 8, 8}};
    STATIC_ASSERT_MD_EQ(out, expected);
}
