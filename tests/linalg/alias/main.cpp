/**
 * @file
 * @brief Overlap handling for linear algebra kernels with multiple outputs.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <tuple>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/linalg/cholesky.hpp"
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/lu.hpp"
#include "mdtensor/linalg/solve.hpp"
#include "mdtensor/logic/array_equal.hpp"
#endif

namespace {
namespace md = mdtensor;
using md::core::Backend;
using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
using Vector = md::tensor<double, md::extents<std::size_t, 2>>;
using Shape = md::extents<std::size_t, 2, 1, 1>;
using Batch = md::mdspan<double, Shape>;

TEST(LinalgAlias, SolvePivotsInPlace) {
    const Matrix a{{0, 1, 1, 0}};
    Vector b{{2, 3}};
    const auto [x, valid] = md::linalg::solve(a, b, b);
    ASSERT_TRUE(valid);
    EXPECT_EQ(x.data_handle(), &b(0));
    EXPECT_EQ(b(0), 3);
    EXPECT_EQ(b(1), 2);
}

TEST(LinalgAlias, SolvePreservesBroadcastMatrixAndRightHandSides) {
    using Pair = md::tensor<double, md::extents<std::size_t, 2, 2, 2>>;
    Pair b{{0, 1, 1, 0, 2, 0, 0, 3}};
    const auto a = md::submdspan(b, 0, md::full_extent, md::full_extent);
    const auto [x, valid] = md::linalg::solve(a, b, b);
    ASSERT_TRUE(valid(0) && valid(1));
    EXPECT_EQ(x.data_handle(), &b(0, 0, 0));
    EXPECT_TRUE(md::array_equal(b, Pair{{1, 0, 0, 1, 0, 3, 2, 0}}));
}

TEST(LinalgAlias, CholeskyPreservesInputBeforeZeroingOutput) {
    Matrix a{{4, 2, 2, 5}};
    const auto [l, valid] = md::linalg::cholesky(a, false, a);
    ASSERT_TRUE(valid);
    EXPECT_EQ(l.data_handle(), &a(0, 0));
    EXPECT_TRUE(md::array_equal(a, Matrix{{2, 0, 1, 2}}));
}

template <Backend backend> void check_shifted_inverse() {
    double data[] = {2, 4, 0};
    const Batch in(data, Shape{});
    Batch out(data + 1, Shape{});
    const auto [inv, valid] = md::linalg::inv<void, backend>(in, out);
    ASSERT_TRUE(valid(0) && valid(1));
    EXPECT_EQ(inv.data_handle(), out.data_handle());
    EXPECT_EQ(data[1], 0.5);
    EXPECT_EQ(data[2], 0.25);
}

TEST(LinalgAlias, InversePreservesLaterBatches) {
    check_shifted_inverse<Backend::NATIVE>();
#ifdef MDTENSOR_USE_OPENMP
    check_shifted_inverse<Backend::OPENMP>();
#endif
}

TEST(LinalgAlias, LuPreservesInputOverlappingLastOutput) {
    double data[] = {2, 4, 0};
    const Batch in(data, Shape{});
    Batch u(data + 1, Shape{});
    md::tensor<double, Shape> p{}, l{};
    static_cast<void>(md::linalg::lu(in, std::tie(p, l, u)));
    EXPECT_EQ(data[1], 2);
    EXPECT_EQ(data[2], 4);
}

TEST(LinalgAlias, LuPermutedWithTaggedOutput) {
    double data[] = {2, 4, 0};
    const Batch in(data, Shape{});
    Batch u(data + 1, Shape{});
    md::tensor<double, Shape> pl{};
    static_cast<void>(
        md::linalg::lu<true>(in, std::tuple{md::always_copy(pl), u}));
    EXPECT_EQ(pl(0, 0, 0), 1);
    EXPECT_EQ(pl(1, 0, 0), 1);
    EXPECT_EQ(data[1], 2);
    EXPECT_EQ(data[2], 4);
}

TEST(LinalgAlias, ExplicitNoAliasWithSeparateOutputs) {
    const Matrix a{{0, 1, 1, 0}};
    Vector indices{};
    Matrix l{}, u{}, x{};
    static_cast<void>(
        md::linalg::lu<false, true, void, Backend::NATIVE,
                       md::AliasMode::NO_ALIAS>(a, std::tie(indices, l, u)));
    EXPECT_EQ(indices(0), 1);
    EXPECT_EQ(indices(1), 0);
    const auto [inv, valid] = md::linalg::inv(a, md::noalias(x));
    ASSERT_TRUE(valid);
    EXPECT_EQ(inv.data_handle(), &x(0, 0));
    EXPECT_TRUE(md::array_equal(x, a));
}

TEST(LinalgAlias, LuRejectsOverlappingOutputsBeforeWriting) {
    const Matrix a{{0, 1, 1, 0}};
    Matrix p{{1, 2, 3, 4}}, shared{{5, 6, 7, 8}};
    auto out = std::tie(p, shared, shared);
    EXPECT_THROW(static_cast<void>(md::linalg::lu(a, out)),
                 std::invalid_argument);
    EXPECT_TRUE(md::array_equal(p, Matrix{{1, 2, 3, 4}}));
    EXPECT_TRUE(md::array_equal(shared, Matrix{{5, 6, 7, 8}}));
}
} // namespace
