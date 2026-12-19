/**
 * @file
 * @brief Regression tests for Boolean inputs to numerical linear algebra.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/eye.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/lu.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/linalg/norm.hpp"
#include "mdtensor/linalg/solve.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#endif

namespace {
namespace md = mdtensor;

using Matrix = md::tensor<bool, md::dims<2>>;
using Vector = md::tensor<double, md::dims<1>>;

TEST(BooleanLinalg, PermutationIndicesPreserveEveryRow) {
    const auto id = md::eye<bool>(3);
    const auto [p, l, u] = md::linalg::lu<false, true>(id);
    static_assert(std::is_same_v<typename decltype(p)::value_type,
                                 typename decltype(id)::index_type>);
    static_assert(std::is_same_v<typename decltype(l)::value_type, double>);
    EXPECT_TRUE(md::array_equal(p, md::arange<int>(3)));
    EXPECT_TRUE(md::array_equal(l, id));
    EXPECT_TRUE(md::array_equal(u, id));

    const Vector rhs{{1., 2., 3.}, md::dims<1>{3}};
    const auto [x, valid] = md::linalg::solve<double>(id, rhs);
    ASSERT_TRUE(valid);
    EXPECT_TRUE(md::array_equal(x, rhs));
}

TEST(BooleanLinalg, BatchedPermutationsAndPartialOutputs) {
    using Shape = md::extents<std::size_t, md::dyn, 3, 3>;
    const md::tensor<bool, Shape> a{
        {false, true, false, false, false, true, true, false, false,
         true, false, false, false, true, false, false, false, true},
        Shape{2}};
    auto p = md::zeros<int>(md::dims<2>{2, 3});
    const auto [indices, l, u] = md::linalg::lu_p_indices(
        a, std::tuple{md::always_copy(p), std::nullopt, std::nullopt});
    EXPECT_EQ(indices.data_handle(), p.data());
    const md::tensor<int, md::dims<2>> expected{{1, 2, 0, 0, 1, 2}, 2, 3};
    EXPECT_TRUE(md::array_equal(p, expected));
    EXPECT_TRUE(md::array_equiv(l, md::eye<double>(3)));
    EXPECT_TRUE(md::array_equal(l, u));
}

TEST(BooleanLinalg, RejectsUnrepresentablePermutationBeforeWriting) {
    const auto a = md::ones<bool>(md::dims<2>{129, 1});
    auto p = md::full<std::int8_t>(md::dims<1>{129}, -1);
    EXPECT_THROW(static_cast<void>(md::linalg::lu_p_indices(
                     a, std::tuple{md::noalias(p), std::nullopt, std::nullopt})),
                 std::invalid_argument);
    EXPECT_EQ(p(0), -1);
    EXPECT_FALSE(md::array_equal(std::numeric_limits<unsigned>::max(), -1));
}

TEST(BooleanLinalg, PivotingAndNegativeFactors) {
    const Matrix a{{false, true, true, true}, md::dims<2>{2, 2}};
    const auto [p, l, u] = md::linalg::lu(a);
    EXPECT_TRUE(md::array_equal(
        md::linalg::matmul(p, md::linalg::matmul(l, u)), a));
    const auto [pl, upper] = md::linalg::lu<true, false, float>(a);
    static_assert(std::is_same_v<typename decltype(pl)::value_type, float>);
    EXPECT_TRUE(md::array_equal(md::linalg::matmul(pl, upper), a));

    const Matrix b{{true, true, true, false}, md::dims<2>{2, 2}};
    const auto factors = md::linalg::lu_p_indices(b);
    EXPECT_EQ(std::get<2>(factors)(1, 1), -1.);
    const auto [inv, valid] = md::linalg::inv<double>(b);
    ASSERT_TRUE(valid);
    EXPECT_EQ(inv(1, 1), -1.);
}

TEST(BooleanLinalg, InverseAndSolvePreserveFractionalResults) {
    const Matrix a{{true, true, false, true, false, true, false, true, true},
                   md::dims<2>{3, 3}};
    const auto [inv, valid] = md::linalg::inv(a);
    static_assert(std::is_same_v<typename decltype(inv)::value_type, double>);
    ASSERT_TRUE(valid);
    EXPECT_TRUE(md::array_equal(md::linalg::matmul(a, inv), md::eye<double>(3)));
    const auto [x, ok] = md::linalg::solve(a, md::ones<bool>(md::dims<1>{3}));
    ASSERT_TRUE(ok);
    EXPECT_TRUE(md::array_equal(x, md::full<double>(md::dims<1>{3}, 0.5)));
    const auto [y, solved] = md::linalg::solve(a, md::eye<int>(3));
    ASSERT_TRUE(solved);
    EXPECT_TRUE(md::array_equal(y, inv));
}

TEST(BooleanLinalg, BooleanPermutationMatrixIsStillSupported) {
    const Matrix a{{false, true, true, false}, md::dims<2>{2, 2}};
    auto p = md::zeros<bool>(a.extents());
    auto l = md::zeros<double>(a.extents());
    auto u = md::zeros<double>(a.extents());
    static_cast<void>(md::linalg::lu(a, std::tie(p, l, u)));
    EXPECT_TRUE(md::array_equal(p, a));
    EXPECT_TRUE(md::array_equal(l, md::eye<double>(2)));
    EXPECT_TRUE(md::array_equal(u, md::eye<double>(2)));
}

TEST(BooleanLinalg, WiderOutputsRespectTheCalculationType) {
    const auto a = md::eye<bool>(1);
    const Vector b{{16777217.}, md::dims<1>{1}};
    auto x = md::zeros<double>(b.extents());
    EXPECT_TRUE(md::linalg::solve<float>(a, b, x).second);
    EXPECT_EQ(x(0), static_cast<float>(b(0)));

    const auto coeff = md::full<double>(md::dims<2>{1, 1}, 3.);
    auto inv = md::zeros<double>(coeff.extents());
    EXPECT_TRUE(md::linalg::inv<float>(coeff, inv).second);
    EXPECT_EQ(inv(0, 0), 1.f / 3.f);

    const auto rows = md::ones<bool>(md::dims<2>{1, 2});
    static_cast<void>(md::linalg::norm<float, md::Backend::SIMD>(rows, x));
    EXPECT_EQ(x(0), md::linalg::norm<float>(rows)(0));
}

TEST(BooleanLinalg, NormAccumulatesNumerically) {
    const auto mask = md::ones<bool>(md::dims<1>{4});
    EXPECT_EQ(md::linalg::norm(mask), 2.);
    EXPECT_EQ((md::linalg::norm<double, md::Backend::NATIVE>(mask)), 2.);
    EXPECT_EQ((md::linalg::norm<float, md::Backend::SIMD>(mask)), 2.f);
}

TEST(BooleanLinalg, ReportsSingularityPerMatrix) {
    using Shape = md::extents<std::size_t, md::dyn, 1, 1>;
    const md::tensor<double, Shape> batch{{1., 0.}, Shape{2}};
    const auto valid = md::linalg::inv(batch).second;
    EXPECT_TRUE(valid(0));
    EXPECT_FALSE(valid(1));

    const Matrix a{{true, true, true, false}, md::dims<2>{2, 2}};
    const auto [inv, ok] = md::linalg::inv(a);
    ASSERT_TRUE(ok);
    EXPECT_EQ(inv(1, 1), -1.);
}

TEST(BooleanLinalg, RejectsNumericallyZeroFinalPivot) {
    // The third and fourth columns sum to the fifth plus the sixth.
    // In double precision the last pivot is about -1.11e-16.
    const Matrix a{{1, 1, 0, 1, 0, 1,
                    0, 1, 1, 0, 0, 1,
                    1, 0, 1, 0, 0, 1,
                    1, 0, 0, 0, 0, 0,
                    1, 0, 1, 1, 1, 1,
                    0, 0, 1, 1, 1, 1}, 6, 6};
    const auto b = md::ones<bool>(6);
    EXPECT_FALSE(md::linalg::inv(a).second);
    EXPECT_FALSE(md::linalg::solve(a, b).second);
    EXPECT_FALSE(md::linalg::solve(a, md::eye<double>(6)).second);
    EXPECT_FALSE(md::linalg::inv<float>(a).second);
    EXPECT_FALSE(md::linalg::solve<float>(a, b).second);
}

TEST(BooleanLinalg, PivotCheckIsRelativeToEachBatchMember) {
    using Shape = md::extents<std::size_t, md::dyn, 2, 2>;
    const md::tensor<double, Shape> a{
        {1e-120, 0., 0., 1e-120, 1., 1., 1., 1., 1e120, 0., 0., 1e120},
        Shape{3}};
    const Vector b{{1., 2.}, 2};
    const auto [x, solved] = md::linalg::solve(a, b);
    const auto [inv, valid] = md::linalg::inv(a);
    ASSERT_TRUE(valid(0) && !valid(1) && valid(2));
    ASSERT_TRUE(md::array_equal(valid, solved));
    for (const std::size_t i : {0u, 2u}) {
        EXPECT_NEAR(x(i, 1) * a(i, 1, 1), 2., 1e-12);
        EXPECT_NEAR(inv(i, 0, 0) * a(i, 0, 0), 1., 1e-12);
    }
}

TEST(BooleanLinalg, IntegralDtypePreservesFractionalEliminationSteps) {
    const Matrix a{{1, 0, 1, 1, 0, 1, 1, 0,
                    1, 1, 0, 0, 1, 0, 0, 0}, 4, 4};
    const auto id = md::eye<int>(4);
    const auto [inv, valid] = md::linalg::inv<int>(a);
    const auto [x, solved] = md::linalg::solve<int>(a, id);
    static_assert(std::is_same_v<typename decltype(inv)::value_type, double>);
    static_assert(std::is_same_v<typename decltype(x)::value_type, double>);
    ASSERT_TRUE(valid && solved);
    EXPECT_TRUE(md::array_equal(md::linalg::matmul(a, inv), id));
    EXPECT_TRUE(md::array_equal(md::linalg::matmul(a, x), id));

    const auto [p, l, u] = md::linalg::lu<false, false, int>(a);
    static_assert(std::is_same_v<typename decltype(l)::value_type, double>);
    EXPECT_TRUE(md::array_equal(md::linalg::matmul(
                                    p, md::linalg::matmul(l, u)), a));
}

TEST(BooleanLinalg, InferredIntegerInputPreservesFractionalAnswer) {
    constexpr md::tensor<int, md::extents<std::size_t, 2, 2>> a{{2, 0, 0, 4}};
    constexpr auto inverse = md::linalg::inv(a);
    static_assert(inverse.second && inverse.first(0, 0) == 0.5 &&
                  inverse.first(1, 1) == 0.25);
    constexpr md::tensor<int, md::extents<std::size_t, 2>> b{{1, 1}};
    constexpr auto result = md::linalg::solve<int>(a, b);
    static_assert(result.second && result.first(0) == 0.5 &&
                  result.first(1) == 0.25);
}

} // namespace
