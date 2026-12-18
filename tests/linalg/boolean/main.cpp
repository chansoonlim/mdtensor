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
#include "mdtensor/mdtensor.hpp"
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
#ifdef MDTENSOR_USE_EIGEN
    EXPECT_EQ((md::linalg::norm<void, md::Backend::EIGEN>(mask)), 2.);
#endif
}

#ifdef MDTENSOR_USE_EIGEN
TEST(BooleanLinalg, EigenReportsSingularityPerMatrix) {
    using Shape = md::extents<std::size_t, md::dyn, 1, 1>;
    const md::tensor<double, Shape> batch{{1., 0.}, Shape{2}};
    const auto valid = md::linalg::inv<void, md::Backend::EIGEN>(batch).second;
    EXPECT_TRUE(valid(0));
    EXPECT_FALSE(valid(1));

    const Matrix a{{true, true, true, false}, md::dims<2>{2, 2}};
    const auto [inv, ok] = md::linalg::inv<void, md::Backend::EIGEN>(a);
    ASSERT_TRUE(ok);
    EXPECT_EQ(inv(1, 1), -1.);
}
#endif

} // namespace
