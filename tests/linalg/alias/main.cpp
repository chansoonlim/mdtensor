/**
 * @file
 * @brief Overlap handling for linear algebra kernels with multiple outputs.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/combinations.hpp"
#include "tests/common/gtest.hpp"

#include <cstddef>
#include <limits>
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
    EXPECT_MD_EQ(b, (Pair{{1, 0, 0, 1, 0, 3, 2, 0}}));
}

TEST(LinalgAlias, CholeskyPreservesInputBeforeZeroingOutput) {
    Matrix a{{4, 2, 2, 5}};
    const auto [l, valid] = md::linalg::cholesky(a, false, a);
    ASSERT_TRUE(valid);
    EXPECT_EQ(l.data_handle(), &a(0, 0));
    EXPECT_MD_EQ(a, (Matrix{{2, 0, 1, 2}}));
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
    EXPECT_MD_EQ(x, a);
}

TEST(LinalgAlias, LuRejectsOverlappingOutputsBeforeWriting) {
    const Matrix a{{0, 1, 1, 0}};
    Matrix p{{1, 2, 3, 4}}, shared{{5, 6, 7, 8}};
    auto out = std::tie(p, shared, shared);
    EXPECT_THROW(static_cast<void>(md::linalg::lu(a, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(p, (Matrix{{1, 2, 3, 4}}));
    EXPECT_MD_EQ(shared, (Matrix{{5, 6, 7, 8}}));
}

// Count logical reads across subviews and distinguish validation from a
// second computation with a different value. An offset keeps the same base.
struct Observed {
    using element_type = const double;
    using data_handle_type = const double *;
    using reference = double;
    using offset_policy = Observed;
    const double *base;
    int *counts;
    int skip = -1;
    double again = 0;

    double access(const double *p, std::size_t i) const {
        const auto k = p + i - base;
        if (k == skip)
            throw std::runtime_error("unused coordinate");
        if (++counts[k] == 1)
            return p[i];
        if (again == 0)
            throw std::runtime_error("second read");
        return again;
    }
    auto offset(const double *p, std::size_t i) const { return p + i; }
};

template <class E> auto observed(E shape, Observed accessor) {
    using View = md::mdspan<const double, E, md::core::stdex::layout_right,
                            Observed>;
    return View(accessor.base, typename View::mapping_type(shape), accessor);
}

TEST(LinalgAlias, SolversUseValidatedValuesAcrossPolicies) {
    using A = md::extents<std::size_t, 1, 1>;
    const double a[] = {2}, rhs[] = {8, 16};
    md::tensor<double, A> inverse{};
    md::tensor<double, Shape> x{};
    for (double again : {2., 4., std::numeric_limits<double>::quiet_NaN(), 0.}) {
        SCOPED_TRACE(again);
        md_test::for_each_output(inverse, [&](auto &&...out) {
            int reads = 0;
            const auto src = observed(A{}, {a, &reads, -1, again});
            const auto [result, valid] = md::linalg::inv(src, out...);
            EXPECT_TRUE(valid);
            EXPECT_EQ(result(0, 0), 0.5);
            EXPECT_EQ(reads, 1);
        });
        md_test::for_each_output(x, [&](auto &&...out) {
            int reads = 0, b_reads[2]{};
            const auto src = observed(A{}, {a, &reads, -1, again});
            const auto b = observed(Shape{}, {rhs, b_reads, -1, again});
            const auto [result, valid] = md::linalg::solve(src, b, out...);
            EXPECT_TRUE(valid(0) && valid(1));
            EXPECT_EQ(result(0, 0, 0), 4);
            EXPECT_EQ(result(1, 0, 0), 8);
            EXPECT_EQ(reads, 1);
            EXPECT_EQ(b_reads[0], 1);
            EXPECT_EQ(b_reads[1], 1);
        });
    }
}

TEST(LinalgAlias, NoReadsForEmptyBroadcast) {
    const double a[] = {2};
    int reads = 0;
    const auto src = observed(md::dims<2>{1, 1}, {a, &reads, 0});
    md::tensor<double, md::dims<3>> b(0, 1, 1), x(0, 1, 1);
    md_test::for_each_output(x, [&](auto &&...out) {
        const auto [result, valid] = md::linalg::solve(src, b, out...);
        EXPECT_EQ(result.size(), 0u);
        EXPECT_EQ(valid.size(), 0u);
        EXPECT_EQ(reads, 0);
    });
}

TEST(LinalgAlias, CholeskyReadsOnlySelectedTriangleOnce) {
    const double data[] = {4, 2, 2, 5, 9, 3, 3, 5};
    md::tensor<double, md::dims<3>> result(2, 2, 2);
    for (bool upper : {false, true}) {
        SCOPED_TRACE(upper);
        md_test::for_each_output(result, [&](auto &&...out) {
            int reads[8]{};
            const int skip = upper ? 2 : 1;
            const auto src = observed(md::dims<3>{2, 2, 2}, {data, reads, skip});
            const auto [factor, valid] = md::linalg::cholesky(src, upper, out...);
            for (int k : {0, 1}) {
                ASSERT_TRUE(valid(k));
                EXPECT_EQ(factor(k, 0, 0), k + 2);
                EXPECT_EQ(factor(k, 1, 1), 2);
                EXPECT_EQ(factor(k, 0, 1), upper ? 1 : 0);
                EXPECT_EQ(factor(k, 1, 0), upper ? 0 : 1);
                for (int i = 0; i < 4; ++i)
                    EXPECT_EQ(reads[4 * k + i], i == skip ? 0 : 1);
            }
        });
    }
}

TEST(LinalgAlias, CholeskyProtectsLaterBatchesBeforeWriting) {
    double data[] = {4, 9, 0};
    const Batch in(data, Shape{});
    Batch out(data + 1, Shape{});
    const auto [factor, valid] = md::linalg::cholesky(in, false, out);
    ASSERT_TRUE(valid(0) && valid(1));
    EXPECT_EQ(factor(0, 0, 0), 2);
    EXPECT_EQ(factor(1, 0, 0), 3);

    const double source[] = {4, 9};
    md_test::for_each_output(out, [&](auto &&...dst) {
        int reads[2]{};
        const auto a = observed(Shape{}, {source, reads, 1});
        data[1] = data[2] = 7;
        EXPECT_THROW((void)md::linalg::cholesky(a, false, dst...),
                     std::runtime_error);
        EXPECT_EQ(data[1], 7);
        EXPECT_EQ(data[2], 7);
    });
}
} // namespace
