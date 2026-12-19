/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <limits>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/matvec.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 5}};
    const auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    const auto [x, valid] = md::linalg::solve(a, b);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{-1, 1}};
    EXPECT_MD_ALLCLOSE(x, expected);

    EXPECT_MD_ALLCLOSE(md::linalg::matvec(a, x), b);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 2, 3, 5}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};
    constexpr auto x = std::get<0>(md::linalg::solve(a, b));

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{-1, 1}};
    STATIC_ASSERT_MD_ALLCLOSE(x, expected);

    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matvec(a, x), b);
}

namespace {

template <typename T, std::size_t... N>
using Fixed = md::tensor<T, md::extents<std::size_t, N...>>;

TEST(Solve, LargeFiniteIntermediates) {
    // NumPy 2.3.5, float32 operands, vector and matrix right-hand sides.
    constexpr float big = 2.e38f;
    constexpr Fixed<float, 2, 2> a{{1, 1, -1, 1}};
    constexpr Fixed<float, 2> b{{big, big}};
    constexpr auto result = md::linalg::solve(a, b);
    static_assert(std::is_same_v<typename decltype(result.first)::value_type,
                                 float>);
    static_assert(result.second && result.first(0) == 0 &&
                  result.first(1) == big);

    const Fixed<float, 2, 2> scaled{{big, big, -big, big}};
    const auto [x, valid] = md::linalg::solve(scaled, b);
    ASSERT_TRUE(valid);
    EXPECT_MD_EQ(x, (Fixed<float, 2>{{0, 1}}));

    Fixed<float, 2, 2> rhs{{1, big, 1, big}};
    const auto [view, ok] = md::linalg::solve(a, rhs, rhs);
    ASSERT_TRUE(ok);
    EXPECT_EQ(view.data_handle(), rhs.data());
    EXPECT_MD_EQ(rhs, (Fixed<float, 2, 2>{{0, 0, 1, big}}));
}

TEST(Solve, ExplicitFloatRoundsInputsBeforeElimination) {
    // Rounding the last diagonal to float makes the system singular.
    constexpr Fixed<double, 2, 2> a{{1., 1., 1., 1. + 0x1p-25}};
    constexpr Fixed<double, 2> b{{1., 1.}};
    static_assert(md::linalg::solve(a, b).second);
    static_assert(!md::linalg::solve<float>(a, b).second);

    // Both right-hand sides round to the same vector in float.
    const Fixed<float, 2, 2> upper{{1.f, 1.f, 0.f, 1.f}};
    const Fixed<double, 2, 2> rhs{{16777217., 16777216., 16777216., 16777216.}};
    Fixed<double, 2, 2> out{};
    const auto [x, ok] = md::linalg::solve<float>(upper, rhs, out);
    ASSERT_TRUE(ok);
    EXPECT_EQ(x(0, 0), 0.);
    EXPECT_EQ(x(0, 1), 0.);
    EXPECT_EQ(x(1, 0), 16777216.);
}

TEST(Solve, RejectsUnrepresentableSolutionsPerBatch) {
    using limits = std::numeric_limits<float>;
    const Fixed<float, 2, 1, 1> a{{0.5f, 1.f}};
    const Fixed<float, 1> b{{limits::max()}};
    Fixed<double, 2, 1> out{{0., 0.}};
    const auto [x, valid] = md::linalg::solve(a, b, out);
    EXPECT_FALSE(valid(0));
    ASSERT_TRUE(valid(1));
    EXPECT_EQ(x(1, 0), limits::max());

    const Fixed<double, 1, 1> half{{0.5}};
    const Fixed<double, 1> large{{std::numeric_limits<double>::max()}};
    EXPECT_FALSE(md::linalg::solve(half, large).second);

    const Fixed<float, 1, 1> id{{1.f}};
    for (const auto value : {limits::quiet_NaN(), limits::infinity()}) {
        const Fixed<float, 1> rhs{{value}};
        EXPECT_FALSE(md::linalg::solve(id, rhs).second);
    }
}

} // namespace
