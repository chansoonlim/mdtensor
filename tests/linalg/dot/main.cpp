/**
 * @file
 * @brief Contraction axes, result shapes and output handling for dot.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/linalg/linalg.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

namespace {
namespace md = mdtensor;

template <std::size_t... N> using Shape = md::extents<std::size_t, N...>;
using Matrix = md::tensor<int, md::dims<2>>;

TEST(Dot, ScalarMultiplication) {
    static_assert(md::dot(2, 3) == 6);
    constexpr md::tensor<int, Shape<2>> a{{3, -1}};
    constexpr auto left = md::linalg::dot(2, a);
    static_assert(left(0) == 6 && left(1) == -2);
    const Matrix b{{2, 4, 6, 8}, 2, 2};
    EXPECT_TRUE(md::array_equal(md::dot(b, 0.5), Matrix{{1, 2, 3, 4}, 2, 2}));
}

TEST(Dot, ScalarOutputCannotExpandTheOperand) {
    const auto row = md::ones<int>(md::dims<2>{1, 3});
    auto out = md::full<int>(md::dims<2>{2, 3}, 9);
    EXPECT_THROW(static_cast<void>(md::dot(2, row, out)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::dot(row, 2, out)),
                 std::invalid_argument);
    EXPECT_TRUE(md::array_equiv(out, 9));
}

TEST(Dot, VectorsReturnAScalar) {
    constexpr md::tensor<bool, Shape<3>> a{{true, false, true}};
    static_assert(std::is_same_v<decltype(md::dot(a, a)), bool>);
    static_assert(md::dot(a, a) && md::dot<int>(a, a) == 2);
    static_assert(md::dot<int>(a, a) == md::matmul<int>(a, a));
    const auto empty = md::zeros<bool>(0);
    EXPECT_FALSE(md::dot(empty, empty));
    EXPECT_EQ(md::dot<int>(empty, empty), 0);
}

TEST(Dot, OneVectorContractsDifferentAxesOnEitherSide) {
    constexpr md::tensor<int, Shape<2, 2, 3>> a{
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}};
    constexpr md::tensor<int, Shape<3>> x{{1, 0, 2}};
    constexpr md::tensor<int, Shape<2>> y{{2, -1}};
    static_assert(md::array_equal(
        md::dot(a, x), md::tensor<int, Shape<2, 2>>{{7, 16, 25, 34}}));
    static_assert(md::array_equal(
        md::dot(y, a), md::tensor<int, Shape<2, 3>>{{-2, -1, 0, 4, 5, 6}}));
}

TEST(Dot, MatrixProductWithStridedInputAndOutput) {
    const Matrix a{{1, 2, 3, 4, 5, 6}, 2, 3};
    const Matrix b{{2, 1, 0, 1, 0, 1}, 2, 3};
    auto storage = md::zeros<int>(md::dims<2>{2, 2});
    auto out = md::transpose(storage);
    const auto result = md::dot(a, md::transpose(b), md::noalias(out));
    EXPECT_EQ(result.data_handle(), storage.data());
    EXPECT_TRUE(md::array_equal(storage, Matrix{{4, 13, 4, 10}, 2, 2}));
}

TEST(Dot, IndependentLeadingAxes) {
    md::tensor<int, Shape<2, 3, 4>> a{};
    using Right = md::tensor<int, Shape<md::dyn, 4, 2>>;
    Right b(Shape<md::dyn, 4, 2>{5});
    for (std::size_t i = 0; i < a.size(); i++) {
        a.data()[i] = static_cast<int>(i) - 4;
    }
    for (std::size_t i = 0; i < b.size(); i++) {
        b.data()[i] = 7 - static_cast<int>(i);
    }
    const auto c = md::dot(a, b);
    static_assert(decltype(c)::rank() == 4);
    static_assert(decltype(c)::static_extent(0) == 2);
    static_assert(decltype(c)::static_extent(1) == 3);
    static_assert(decltype(c)::static_extent(2) == md::dyn);
    static_assert(decltype(c)::static_extent(3) == 2);
    ASSERT_TRUE(md::is_same_extents(c.extents(), Shape<2, 3, 5, 2>{}));
    for (std::size_t i = 0; i < 2; i++) {
        for (std::size_t j = 0; j < 3; j++) {
            for (std::size_t h = 0; h < 5; ++h) {
                for (std::size_t l = 0; l < 2; ++l) {
                    int expected = 0;
                    for (std::size_t k = 0; k < 4; k++) {
                        expected += a(i, j, k) * b(h, k, l);
                    }
                    EXPECT_EQ(c(i, j, h, l), expected);
                }
            }
        }
    }
}

TEST(Dot, CartesianProductPreservesAliasedInput) {
    using Cube = md::tensor<int, Shape<2, 2, 2>>;
    Cube a{{1, 2, 3, 4, 5, 6, 7, 8}};
    const md::tensor<int, Shape<2, 2, 1>> b{{0, 1, 1, 0}};
    const auto paired = md::matmul(a, b);
    static_assert(decltype(paired)::rank() == 3);
    const auto before = a;
    md::mdspan<int, Shape<2, 2, 2, 1>> out(a.data(), Shape<2, 2, 2, 1>{});
    const auto result = md::dot(a, b, out);
    EXPECT_EQ(result.data_handle(), a.data());
    for (std::size_t i = 0; i < 2; i++) {
        for (std::size_t j = 0; j < 2; j++) {
            EXPECT_EQ(result(i, j, i, 0), paired(i, j, 0));
            EXPECT_EQ(result(i, j, 0, 0), before(i, j, 1));
            EXPECT_EQ(result(i, j, 1, 0), before(i, j, 0));
        }
    }
}

TEST(Dot, OutputPartiallyOverlapsReusedVector) {
    const Matrix a{{1, 2, 3, 4}, 2, 2};
    int data[] = {1, 2, 0};
    md::mdspan<int, Shape<2>> x(data, Shape<2>{});
    md::mdspan<int, Shape<2>> out(data + 1, Shape<2>{});
    static_cast<void>(md::dot(a, x, out));
    EXPECT_EQ(data[1], 5);
    EXPECT_EQ(data[2], 11);
}

TEST(Dot, EmptyContractionOverwritesOutputWithZeros) {
    const auto a = md::zeros<int>(md::dims<2>{2, 0});
    const auto b = md::zeros<int>(md::dims<3>{3, 0, 4});
    auto out = md::full<int>(md::dims<3>{2, 3, 4}, -7);
    static_cast<void>(md::dot(a, b, md::always_copy(out)));
    EXPECT_TRUE(md::array_equiv(out, 0));

    const auto no_rows = md::zeros<int>(md::dims<2>{0, 2});
    const auto rhs = md::ones<int>(md::dims<3>{3, 2, 4});
    const auto empty = md::dot(no_rows, rhs);
    EXPECT_TRUE(md::is_same_extents(empty.extents(), Shape<0, 3, 4>{}));
}

TEST(Dot, ScalarCanAliasItsDestination) {
    md::tensor<int, Shape<3>> out{{2, 3, 4}};
    static_cast<void>(md::dot(out(0), out, out));
    EXPECT_TRUE(md::array_equal(out, md::tensor<int, Shape<3>>{{4, 6, 8}}));
}

TEST(Dot, FloatingPointBackendsAndAliasedOutput) {
    const auto check = []<md::Backend backend>() {
        md::tensor<double, Shape<2, 2>> a{{1., 2., 3., 4.}};
        const auto result = md::dot<void, backend>(a, a, md::always_copy(a));
        EXPECT_EQ(result.data_handle(), a.data());
        EXPECT_TRUE(md::array_equal(
            a, md::tensor<double, Shape<2, 2>>{{7., 10., 15., 22.}}));
    };
    check.template operator()<md::Backend::NATIVE>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
#endif
}

TEST(Dot, InvalidShapesLeaveOutputUntouched) {
    const auto a = md::ones<int>(md::dims<2>{2, 3});
    auto out = md::full<int>(md::dims<3>{2, 4, 2}, 9);
    const auto bad_k = md::ones<int>(md::dims<3>{4, 2, 2});
    EXPECT_THROW(static_cast<void>(md::dot(a, bad_k, out)),
                 std::invalid_argument);
    const auto b = md::ones<int>(md::dims<3>{4, 3, 1});
    EXPECT_THROW(static_cast<void>(md::dot(a, b, out)), std::invalid_argument);
    EXPECT_TRUE(md::array_equiv(out, 9));
}
} // namespace
