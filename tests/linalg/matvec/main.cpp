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
#include "mdtensor/linalg/matvec.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {0, 1, 0, -1, 0, 0, 0, 0, 1}};
    const auto v = md::tensor<value_t, md::extents<index_t, 4, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 6, 8}};

    const auto c = md::linalg::matvec(a, v);

    const md::tensor<value_t, md::extents<index_t, 4, 3>> expected{
        {0, -1, 0, 1, 0, 0, 0, 0, 1, 6, 0, 8}};
    EXPECT_MD_ALLCLOSE(c, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 3, 3>>{
        {0, 1, 0, -1, 0, 0, 0, 0, 1}};
    constexpr auto v = md::tensor<value_t, md::extents<index_t, 4, 3>>{
        {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 6, 8}};

    constexpr auto c = md::linalg::matvec(a, v);

    constexpr md::tensor<value_t, md::extents<index_t, 4, 3>> expected{
        {0, -1, 0, 1, 0, 0, 0, 0, 1, 6, 0, 8}};
    STATIC_ASSERT_MD_ALLCLOSE(c, expected);
}

TEST(Matvec, InterleavedFloatRowsUseTheSameBoundAsTheRemainder) {
    // A tiny addend is lost on the first addition. The error after a
    // two-level reduction is too small to change the float result.
    using shape = md::dims<2>;
    constexpr std::size_t n = 8192;
    md::tensor<float, shape> a(5, n);
    md::tensor<float, md::dims<1>> b(n);
    for (std::size_t j = 0; j < n; ++j) {
        b(j) = 1;
        const auto v = j == 0 ? 1.f : j == 1 ? 0x1p-55f : j % 2 ? 1.f : -1.f;
        for (std::size_t r = 0; r < 5; ++r)
            a(r, j) = v * (r % 2 ? -1 : 1);
    }
    const auto y = md::linalg::matvec(a, b);
    for (std::size_t r = 0; r < 5; ++r)
        EXPECT_EQ(y(r), r % 2 ? -1.f : 1.f);

    // Count vector reads, including any re-reads from a refinement.
    std::size_t reads = 0;
    const auto counted = [&](std::size_t j) {
        ++reads;
        return b(j);
    };
    float storage[4]{};
    md::linalg::detail::matvec_float_rows<4>(
        a, counted, md::mdspan<float, md::dims<1>>(storage, 4), 0);
    EXPECT_EQ(reads, n);
    for (int i = 0; i < 4; ++i)
        EXPECT_EQ(storage[i], y(i));
}

TEST(Matvec, FloatBlockBoundaryIsConstexpr) {
    constexpr auto check = [] {
        md::tensor<float, md::extents<std::size_t, 4, 257>> a{};
        md::tensor<float, md::extents<std::size_t, 257>> b{};
        b(0) = b(1) = b(256) = 1.f;
        for (int i = 0; i < 4; ++i) {
            a(i, 0) = 0x1p60f;
            a(i, 1) = float(i + 1);
            a(i, 256) = -0x1p60f;
        }
        const auto y = md::linalg::matvec(a, b);
        return y(0) == 1 && y(1) == 2 && y(2) == 3 && y(3) == 4;
    };
    static_assert(check());
}
