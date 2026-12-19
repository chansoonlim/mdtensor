/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstdint>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/norm.hpp"
#endif

namespace md = mdtensor;

TEST(stack, norm) {
    using T = double;

    constexpr auto x = md::tensor<T, md::extents<std::size_t, 2>>{{3, 4}};
    constexpr auto x_norm = md::linalg::norm(x);

    constexpr auto x_norm_expect = 5;

    STATIC_ASSERT_MD_ALLCLOSE(x_norm, x_norm_expect);
    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(heap, norm) {
    using T = double;

    const auto x = md::tensor<T, md::dims<1>>{{3, 4}, md::dims<1>{2}};
    const auto x_norm = md::linalg::norm(x);

    const auto x_norm_expect = 5;

    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(stack, zero) {
    using T = double;

    constexpr auto x = md::tensor<T, md::extents<std::size_t, 2>>{{0, 0}};
    constexpr auto x_norm = md::linalg::norm(x);

    constexpr auto x_norm_expect = 0;

    STATIC_ASSERT_MD_ALLCLOSE(x_norm, x_norm_expect);
    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(heap, zero) {
    using T = double;

    const auto x = md::tensor<T, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto x_norm = md::linalg::norm(x);

    const auto x_norm_expect = 0;

    EXPECT_MD_ALLCLOSE(x_norm, x_norm_expect);
}

TEST(Norm, PromoteIntegersBeforeSquaring) {
    constexpr md::tensor<std::uint8_t, md::extents<std::size_t, 2, 2>> x{
        {16, 0, 12, 16}};
    constexpr auto n = md::linalg::norm(x);
    static_assert(std::is_same_v<typename decltype(n)::value_type, double>);
    static_assert(decltype(n)::rank() == 1 && decltype(n)::static_extent(0) == 2);
    static_assert(n(0) == 16. && n(1) == 20.);
    STATIC_ASSERT_MD_EQ((md::linalg::norm<void, md::Backend::SIMD>(x)), n);

    md::tensor<double, md::extents<std::size_t, 2>> out{};
    EXPECT_MD_EQ(md::linalg::norm(x, out), n);
    EXPECT_MD_EQ((md::linalg::norm<void, md::Backend::SIMD>(x, out)), n);
    constexpr md::tensor<std::int32_t, md::extents<std::size_t, 2>> large{
        {300000, 400000}};
    static_assert(md::linalg::norm(large) == 500000.);
    static_assert(md::linalg::norm<void, md::Backend::SIMD>(large) == 500000.);

    constexpr md::tensor<int, md::extents<std::size_t, 2>> v{{1, 1}};
    static_assert(std::is_same_v<decltype(md::linalg::norm<int>(v)), double>);
    STATIC_ASSERT_MD_NEAR(md::linalg::norm<int>(v), 1.4142135623730951, 1e-14);
}

TEST(Norm, ReduceOnlyLastAxis) {
    // NumPy 2.3.5, np.linalg.norm(x, axis=-1) with x.dtype == int32.
    const md::tensor<std::int32_t, md::dims<3>> x{
        {1, 1, 3, 4, 0, 0, 12, 16}, 2, 2, 2};
    const md::tensor<double, md::dims<2>> expected{
        {1.4142135623730951, 5., 0., 20.}, 2, 2};
    EXPECT_MD_NEAR(md::linalg::norm(x), expected, 1e-14);
    EXPECT_MD_NEAR((md::linalg::norm<void, md::Backend::SIMD>(x)), expected,
                   1e-14);
}

TEST(Norm, WiderOutputPreservesFloatCalculation) {
    const md::tensor<double, md::dims<2>> x{{16777217., 0., 1., 1.}, 2, 2};
    const auto ref = md::linalg::norm<float>(x);
    static_assert(std::is_same_v<typename decltype(ref)::value_type, float>);
    EXPECT_EQ(ref(0), 16777216.f);
    md::tensor<double, md::extents<std::size_t, 2>> out{};
    static_cast<void>(md::linalg::norm<float>(x, out));
    EXPECT_MD_EQ(out, ref);
    static_cast<void>(md::linalg::norm<float, md::Backend::SIMD>(x, out));
    EXPECT_MD_EQ(out, ref);
}
