/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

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
#include "mdtensor/logic/allclose.hpp"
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

    EXPECT_TRUE(md::allclose(
        md::linalg::matmul(a, b),
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{4, 1, 2, 2}}));
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    const auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};

    EXPECT_TRUE(
        md::allclose(md::linalg::matmul(a, b),
                     md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}}));

    EXPECT_TRUE(
        md::allclose(md::linalg::matmul(b, a),
                     md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}}));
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

    static_assert(md::allclose(
        md::linalg::matmul(a, b),
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{4, 1, 2, 2}}));
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{1, 0, 0, 1}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}};

    static_assert(
        md::allclose(md::linalg::matmul(a, b),
                     md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}}));

    static_assert(
        md::allclose(md::linalg::matmul(b, a),
                     md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}}));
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
    const md::tensor<double, md::dims<2>> matrix{{1., 3., 2., 2., -4., 1.},
                                                3, 2};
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
