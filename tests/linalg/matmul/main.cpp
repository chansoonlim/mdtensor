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
#include <stdexcept>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/math/multiply.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using index_t = std::size_t;

    const auto a = md::ones(md::extents<index_t, 9, 5, 7, 4>{});
    const auto b = md::ones(md::extents<index_t, 9, 5, 4, 3>{});

    const auto c = md::linalg::matmul(a, b);

    EXPECT_TRUE(
        md::is_same_extents(c.extents(), md::extents<index_t, 9, 5, 7, 3>{}));
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    const auto b =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{4, 1, 2, 2}};

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {4, 1, 2, 2}};
    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a, b), expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    const auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 2}};
    EXPECT_MD_ALLCLOSE(md::linalg::matmul(a, b), expected);

    EXPECT_MD_ALLCLOSE(md::linalg::matmul(b, a), expected);
}

TEST(run_time, 4) {
    using index_t = std::size_t;

    const auto data = md::arange(2 * 2 * 4);
    const auto a = md::reshape(data, md::extents<index_t, 2, 2, 4>{});
    const auto b = md::reshape(data, md::extents<index_t, 2, 4, 2>{});
    const auto c = md::linalg::matmul(a, b);

    EXPECT_TRUE(
        md::is_same_extents(c.extents(), md::extents<index_t, 2, 2, 2>{}));

    EXPECT_EQ(c(0, 1, 1), 98);
    EXPECT_EQ(md::sum(md::multiply(md::submdspan(a, 0, 1, md::full_extent),
                                   md::submdspan(b, 0, md::full_extent, 1))),
              98);
}

TEST(compile_time, 1) {
    using index_t = std::size_t;

    constexpr auto a = md::ones(md::extents<index_t, 9, 5, 7, 4>{});
    constexpr auto b = md::ones(md::extents<index_t, 9, 5, 4, 3>{});

    constexpr auto c = md::linalg::matmul(a, b);

    static_assert(
        md::is_same_extents(c.extents(), md::extents<index_t, 9, 5, 7, 3>{}));
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{4, 1, 2, 2}};

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {4, 1, 2, 2}};
    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matmul(a, b), expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 2}};
    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matmul(a, b), expected);

    STATIC_ASSERT_MD_ALLCLOSE(md::linalg::matmul(b, a), expected);
}

TEST(compile_time, 4) {
    using index_t = std::size_t;

    constexpr auto data = md::arange<2 * 2 * 4>();

    static_assert([&]() {
        const auto a = md::reshape(data, md::extents<index_t, 2, 2, 4>{});
        const auto b = md::reshape(data, md::extents<index_t, 2, 4, 2>{});
        const auto c = md::linalg::matmul(a, b);

        if (!md::is_same_extents(c.extents(),
                                 md::extents<index_t, 2, 2, 2>{})) {
            return false;
        }

        if (c(0, 1, 1) != 98) {
            return false;
        }

        if (md::sum(md::multiply(md::submdspan(a, 0, 1, md::full_extent),
                                 md::submdspan(b, 0, md::full_extent, 1))) !=
            98) {
            return false;
        }

        return true;
    }());
}

TEST(VectorMatmul, ScalarTypeAndValue) {
    using Shape = md::extents<std::size_t, 3>;
    constexpr md::tensor<bool, Shape> a{{true, true, false}};
    constexpr md::tensor<bool, Shape> b{{false, false, true}};
    static_assert(std::is_same_v<decltype(md::linalg::matmul(a, a)), bool>);
    static_assert(md::linalg::matmul(a, a));
    static_assert(!md::linalg::matmul(a, b));
    static_assert(md::linalg::matmul<int>(a, a) == 2);

    const auto v = md::ones<bool>(3);
    EXPECT_TRUE(md::linalg::matmul(v, v));
    EXPECT_EQ(md::linalg::matmul<int>(v, v), 3);
    const md::tensor<double, Shape> x{{1., 2., -4.}};
    EXPECT_EQ(md::linalg::matmul(a, x), 3.);
    const md::tensor<double, md::dims<2>> matrix{
        {1., 3., 2., 2., -4., 1.}, 3, 2};
    const auto col = md::submdspan(matrix, md::full_extent, 0);
    EXPECT_EQ(md::linalg::matmul(col, x), 21.);
}

TEST(VectorMatmul, ScalarOutputAndOverlap) {
    md::tensor<int, md::dims<1>> a{{2, 3, 4}, 3};
    const auto view = md::linalg::matmul(a, a, a(0));
    EXPECT_EQ(view.data_handle(), a.data());
    EXPECT_EQ(a(0), 29);

    const auto mask = md::ones<bool>(3);
    double out = -1.;
    static_cast<void>(md::linalg::matmul<int>(mask, mask, md::noalias(out)));
    EXPECT_EQ(out, 3.);
    static_cast<void>(md::linalg::matmul(mask, mask, md::always_copy(out)));
    EXPECT_EQ(out, 1.);
}

TEST(VectorMatmul, EmptyIdentityAndIncompatibleLengths) {
    const auto empty = md::zeros<bool>(0);
    EXPECT_FALSE(md::linalg::matmul(empty, empty));
    EXPECT_EQ(md::linalg::matmul<int>(empty, empty), 0);
    const auto a = md::zeros<bool>(2);
    const auto b = md::zeros<bool>(3);
    bool out = true;
    EXPECT_THROW(static_cast<void>(md::linalg::matmul(a, b, out)),
                 std::invalid_argument);
    EXPECT_TRUE(out);
}

TEST(Matmul, StaticMatricesWithinConstantEvaluationBudget) {
    // (J + I)(2J + I) = (2n + 3)J + I, with J the all-ones matrix.
    // Check the entire result under the repository's Clang and GCC limits.
    static_assert([] {
        constexpr int n = 32;
        using Matrix = md::tensor<double, md::extents<std::size_t, n, n>>;
        Matrix a{}, b{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(i, j) = 1. + (i == j);
                b(i, j) = 2. + (i == j);
            }
        }
        const auto c = md::linalg::matmul(a, b);
        static_assert(std::is_same_v<decltype(c), const Matrix>);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                if (c(i, j) != 2 * n + 3 + (i == j))
                    return false;
            }
        }
        return true;
    }());

    // Every entry requires the exact retry near the subnormal boundary.
    static_assert([] {
        constexpr int n = 21;
        constexpr double low = std::numeric_limits<double>::min();
        using Matrix = md::tensor<double, md::extents<std::size_t, n, n>>;
        Matrix a{}, b{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                a(i, j) = j % 2 ? -low : low;
                b(i, j) = 1.;
            }
        }
        const auto c = md::linalg::matmul(a, b);
        return c(0, 0) == low && c(n - 1, n - 1) == low;
    }());
}

TEST(Matmul, StridedRightOperandOverlapsOutputAcrossRows) {
    // (J + I) times a non-square matrix. Each row needs every original
    // row of the right operand, including those written by other workers.
    constexpr int n = 128, columns = 131;
    auto a = md::ones<double>(md::dims<2>{n, n});
    for (int i = 0; i < n; ++i)
        a(i, i) = 2.;
    auto storage = md::ones<double>(md::dims<3>{n, columns, 2});
    const auto b = md::submdspan(storage, md::full_extent, md::full_extent, 1);
    const auto check = [&]<md::core::Backend backend>() {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < columns; ++j)
                b(i, j) = i - j;
        }
        constexpr auto exec = md::exec::accurate.on<backend>();
        const auto c = md::linalg::matmul(exec, a, b, b);
        EXPECT_EQ(c.data_handle(), b.data_handle());
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < columns; ++j) {
                EXPECT_EQ(b(i, j), n * (n - 1) / 2 + i - (n + 1) * j);
                EXPECT_EQ(storage(i, j, 0), 1.);
            }
        }
    };
    check.template operator()<md::core::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::core::Backend::OPENMP>();
#endif
}

TEST(Matmul, DynamicOwnerOutputAcrossBackends) {
    // Match the benchmark's const dynamic inputs and caller-owned output.
    const auto a = md::ones<int>(md::dims<2>{32, 32});
    const auto b = md::ones<int>(md::dims<2>{32, 32});
    const auto check = [&]<md::Backend backend>() {
        auto out = md::zeros<int>(md::dims<2>{32, 32});
        constexpr auto exec = md::exec::accurate.on<backend>();
        const auto result = md::linalg::matmul(exec, a, b, out);
        static_assert(std::remove_cvref_t<decltype(result)>::rank() == 2);
        EXPECT_EQ(result.data_handle(), out.data());
        for (int i = 0; i < 32; ++i) {
            for (int j = 0; j < 32; ++j)
                EXPECT_EQ(out(i, j), 32);
        }
    };
    check.template operator()<md::Backend::AUTO>();
    check.template operator()<md::Backend::NATIVE>();
    check.template operator()<md::Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
#endif
}

TEST(Matmul, EmptyInnerAxisWritesTheAdditiveIdentity) {
    const auto a = md::zeros<double>(md::dims<2>{3, 0});
    const auto b = md::zeros<double>(md::dims<2>{0, 5});
    auto out = md::ones<double>(md::dims<2>{3, 5});
    static_cast<void>(md::linalg::matmul(a, b, out));
    EXPECT_MD_EQ(out, md::zeros<double>(md::dims<2>{3, 5}));
}

TEST(Matmul, BroadcastAcrossIndependentBatches) {
    const auto a = md::ones<double>(md::dims<2>{64, 64});
    auto b = md::ones<double>(md::dims<3>{4, 64, 64});
    for (int i = 0; i < 4; ++i)
        b(i, 0, 0) = i;
    const auto c = md::linalg::matmul(a, b);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(c(i, 0, 0), 63 + i);
        EXPECT_EQ(c(i, 63, 0), 63 + i);
        EXPECT_EQ(c(i, 63, 63), 64);
    }
}

TEST(Matmul, SingletonBatchesSplitOnceAfterAliasStaging) {
    // Only one actual batch: the original right operand must survive all
    // row updates, including those performed by other workers.
    constexpr int n = 128;
    const auto a = md::ones<int>(md::dims<2>{n, n});
    auto b = md::ones<int>(md::dims<3>{1, n, n});
    auto check = [&]<md::Backend backend>() {
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j)
                b(0, i, j) = j ? 1 : i;
        }
        constexpr auto exec = md::exec::accurate.on<backend>();
        static_cast<void>(md::linalg::matmul(exec, a, b, b));
        for (int i = 0; i < n; ++i) {
            EXPECT_EQ(b(0, i, 0), n * (n - 1) / 2);
            EXPECT_EQ(b(0, i, n - 1), n);
        }
    };
    check.template operator()<md::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
    using md::linalg::detail::parallel_matmul;
    const auto out = md::core::to_mdspan(b);
    const bool workers = omp_get_max_threads() > 1 && !omp_in_parallel();
    EXPECT_EQ(parallel_matmul<md::Backend::OPENMP>(n, out), workers);
    EXPECT_EQ(parallel_matmul<md::Backend::AUTO>(n, out),
              workers && omp_get_max_threads() <= 64);
    const auto small = md::ones<int>(md::dims<3>{1, 31, 31});
    EXPECT_FALSE(
        parallel_matmul<md::Backend::OPENMP>(31, md::core::to_mdspan(small)));
#endif
}

TEST(Matmul, LeadingSingletonKeepsIndependentBatches) {
    const auto a = md::ones<int>(md::dims<2>{64, 64});
    auto b = md::ones<int>(md::dims<4>{1, 4, 64, 64});
    for (int k = 0; k < 4; ++k)
        b(0, k, 0, 0) = k;
    const auto c = md::linalg::matmul(a, b);
    for (int k = 0; k < 4; ++k) {
        EXPECT_EQ(c(0, k, 0, 0), 63 + k);
        EXPECT_EQ(c(0, k, 63, 0), 63 + k);
        EXPECT_EQ(c(0, k, 63, 63), 64);
    }
#ifdef MDTENSOR_USE_OPENMP
    EXPECT_EQ(md::linalg::detail::parallel_matmul<md::Backend::AUTO>(
                  64, md::core::to_mdspan(c)),
              !omp_in_parallel() && omp_get_max_threads() > 1 &&
                  omp_get_max_threads() <= 32);
#endif
}

TEST(Matmul, ShortBatchPrefixCanIncludeRows) {
    // One right operand per inner batch, reused across outer batches.
    // Independent rows can complete a short prefix on a larger team.
    auto a = md::ones<int>(md::dims<4>{2, 1, 64, 64});
    auto b = md::ones<int>(md::dims<3>{4, 64, 64});
    a(1, 0, 63, 0) = 2;
    for (int j = 0; j < 4; ++j)
        b(j, 0, 0) = j;
    const auto check = [&]<md::Backend backend>() {
        constexpr auto exec = md::exec::accurate.on<backend>();
        const auto result = md::linalg::matmul(exec, a, b);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 4; ++j) {
                EXPECT_EQ(result(i, j, 0, 0), 63 + j);
                EXPECT_EQ(result(i, j, 63, 0), 63 + (i + 1) * j);
                EXPECT_EQ(result(i, j, 63, 63), 64 + i);
            }
        }
    };
    check.template operator()<md::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
    const auto out = md::ones<int>(md::dims<4>{2, 4, 64, 64});
    EXPECT_EQ(md::linalg::detail::parallel_matmul<md::Backend::AUTO>(
                  64, md::core::to_mdspan(out)),
              !omp_in_parallel() && omp_get_max_threads() > 1 &&
                  omp_get_max_threads() <= 64);
#endif
}
