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
#include <utility>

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

// Invalid destinations should be rejected by overload resolution, before
// the numerical kernel or a tuple of output views is instantiated.
template <class Out>
concept can_solve_into = requires(const Matrix &a, const Vector &b, Out &&out) {
    md::linalg::solve(md::exec::fast, a, b, std::forward<Out>(out));
};
template <class Out>
concept can_invert_into = requires(const Matrix &a, Out &&out) {
    md::linalg::inv(a, std::forward<Out>(out));
};
template <class Out>
concept can_cholesky_into = requires(const Matrix &a, Out &&out) {
    md::linalg::cholesky(md::exec::native, a, false, std::forward<Out>(out));
};
template <class Out>
concept can_lu_into = requires(const Matrix &a, Out &&out) {
    md::linalg::lu(md::exec::native, a, std::forward<Out>(out));
};
template <class T>
concept can_factor = requires(const T &a) { md::linalg::lu(a); };

template <class Out>
concept can_solve_dynamic = requires(const Matrix &a,
                                     const md::tensor<double, md::dims<1>> &b,
                                     Out &x) {
    md::linalg::solve(a, b, x);
};
template <class Out>
concept can_invert_dynamic = requires(
    const md::tensor<double, md::extents<std::size_t, md::dyn, 2>> &a, Out &x) {
    md::linalg::inv(md::exec::fast, a, x);
};

template <class P, class L, class U>
concept can_lu_dynamic = requires(
    const md::tensor<double, md::dims<2>> &a, P &p, L &l, U &u) {
    md::linalg::lu(md::exec::native, a, std::tie(p, l, u));
};

TEST(LinalgAlias, FactorizationOutputConstraints) {
    using WrongRows = md::tensor<double, md::extents<std::size_t, 3>>;
    using WrongOrder = md::tensor<double, md::extents<std::size_t, 3, 2>>;
    using Large = md::tensor<double, md::extents<std::size_t, 3, 3>>;
    using Wide = md::tensor<double, md::extents<std::size_t, 2, 3>>;
    static_assert(!can_lu_dynamic<WrongOrder, WrongOrder, Matrix>);
    static_assert(!can_lu_dynamic<Large, WrongOrder, Wide>);
    static_assert(!can_lu_dynamic<Matrix, Matrix, Large>);
    static_assert(can_lu_dynamic<Large, WrongOrder, Matrix>);
    static_assert(can_lu_dynamic<Matrix, Matrix, Wide>);
    static_assert(!can_solve_dynamic<WrongRows>);
    static_assert(!can_invert_dynamic<WrongOrder>);
    static_assert(!can_solve_into<Vector> && !can_solve_into<const Vector &>);
    static_assert(!can_solve_into<Matrix &> && !can_solve_into<md::Policy<>>);
    static_assert(!can_invert_into<Matrix> && !can_invert_into<const Matrix &>);
    static_assert(!can_cholesky_into<Matrix> &&
                  !can_cholesky_into<const Matrix &>);
    using Direct = decltype(md::noalias(std::declval<Matrix &>()));
    using Snapshot = decltype(md::always_copy(std::declval<Matrix &>()));
    using Owners = std::tuple<Matrix, Matrix, Matrix>;
    static_assert(!can_factor<Direct>);
    static_assert(!can_lu_into<md::Policy<>> && !can_lu_into<Owners>);
    static_assert(!can_lu_into<std::tuple<Direct, Matrix &, Snapshot>>);
    static_assert(!can_lu_into<std::tuple<>>);
    static_assert(!can_lu_into<std::tuple<Direct, Matrix &>>);
    static_assert(can_lu_into<Owners &>);
    static_assert(can_lu_into<std::tuple<Direct, Matrix &, Direct>>);
}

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
    constexpr auto exec = md::exec::accurate.on<backend>();
    const auto [inv, valid] = md::linalg::inv(exec, in, out);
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

TEST(LinalgAlias, LuNoAliasProtectsOnlyItsOwnOutput) {
    // P is disjoint. The bare U would overwrite the second input matrix
    // with the first result before that matrix could be factored.
    double data[] = {2, 4, 0};
    const Batch in(data, Shape{});
    Batch u(data + 1, Shape{});
    md::tensor<double, Shape> p{}, l{};
    auto tag = md::noalias(p);
    const auto [perm, lower, upper] =
        md::linalg::lu(md::exec::native, in, std::tie(tag, l, u));
    EXPECT_EQ(perm.data_handle(), p.data());
    EXPECT_EQ(lower.data_handle(), l.data());
    EXPECT_EQ(upper.data_handle(), data + 1);
    EXPECT_EQ(data[1], 2);
    EXPECT_EQ(data[2], 4);

    data[1] = 4;
    // A fresh L has no prior storage and cannot alter U's overlap rule.
    static_cast<void>(md::linalg::lu(in, std::tuple{tag, std::nullopt, u}));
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
    auto outputs = std::tuple{md::noalias(indices), md::noalias(l),
                              md::noalias(u)};
    static_cast<void>(md::linalg::lu<false, true>(md::exec::native, a, outputs));
    EXPECT_EQ(indices(0), 1);
    EXPECT_EQ(indices(1), 0);
    const auto [inv, valid] = md::linalg::inv(a, md::noalias(x));
    ASSERT_TRUE(valid);
    EXPECT_EQ(inv.data_handle(), &x(0, 0));
    EXPECT_MD_EQ(x, a);
}

struct CheckedLuInput {
    using element_type = const int;
    using reference = double;
    using data_handle_type = const double *;
    using offset_policy = CheckedLuInput;

    double access(const double *p, std::size_t i) const { return p[i]; }
    const double *offset(const double *p, std::size_t i) const { return p + i; }
};

TEST(LinalgAlias, LuChecksEveryBatchBeforeWritingTaggedOutputs) {
    // The second of two 1x1 matrices has an invalid declared-int read.
    // Checked reads must precede writes even when every output is tagged.
    using View = md::mdspan<const int, Shape, md::core::stdex::layout_right,
                            CheckedLuInput>;
    const double data[]{2, 0x1p40};
    const View input(data, View::mapping_type{}, CheckedLuInput{});
    md::tensor<double, Shape> p{{9, 9}}, l{{9, 9}}, u{{9, 9}};
    md::tensor<double, md::extents<std::size_t, 2, 1>> i{{9, 9}};
    const auto check = [&] {
        EXPECT_MD_EQ(p, 9.);
        EXPECT_MD_EQ(i, 9.);
        EXPECT_MD_EQ(l, 9.);
        EXPECT_MD_EQ(u, 9.);
    };

    const auto full = std::tuple{md::noalias(p), md::noalias(l), md::noalias(u)};
    EXPECT_THROW((void)md::linalg::lu(md::exec::fast, input, full),
                 std::invalid_argument);
    check();

    auto pl = std::tie(l, u);
    auto tagged = md::noalias(u);
    auto indices = std::tie(i, l, tagged);
    EXPECT_THROW((void)md::linalg::lu_p_indices(md::exec::balanced, input,
                                               indices),
                 std::invalid_argument);
    check();
    EXPECT_THROW((void)md::linalg::lu<true>(input, pl), std::invalid_argument);
    check();
    auto permuted = std::tie(l, tagged);
    EXPECT_THROW((void)md::linalg::lu<true>(md::exec::native, input, permuted),
                 std::invalid_argument);
    check();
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
