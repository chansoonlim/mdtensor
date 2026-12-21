/**
 * @file
 * @brief Contractions must reuse the selected reads under every output policy.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/gtest.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/linalg/norm.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#endif

#include "tests/common/combinations.hpp"

namespace {
namespace md = mdtensor;
namespace la = md::linalg;
using Layout = md::core::stdex::layout_right;
template <std::size_t... N> using Shape = md::extents<std::size_t, N...>;
template <class T, std::size_t... N> using Fixed = md::tensor<T, Shape<N...>>;

enum class Repeat { same, changed, fail };

template <class T> struct Reader {
    using element_type = const T;
    using reference = T;
    using data_handle_type = const T *;
    using offset_policy = Reader;

    const T *base;
    std::array<int, 2> *counts;
    Repeat repeat;
    T access(const T *p, std::size_t i) const {
        if (++(*counts)[p + i - base] > 1) {
            if (repeat == Repeat::fail)
                throw std::runtime_error("repeated product read");
            if (repeat == Repeat::changed)
                return T{42};
        }
        return p[i];
    }
    const T *offset(const T *p, std::size_t i) const { return p + i; }
};

template <class T> void check_retry() {
    const T data[]{1, -1};
    const Fixed<T, 2> y{{1, 1}};
    T out{};
    std::array<int, 2> counts{};
    using V = md::mdspan<const T, Shape<2>, Layout, Reader<T>>;
    for (auto mode : {Repeat::same, Repeat::changed, Repeat::fail}) {
        const V x(data, typename V::mapping_type{}, {data, &counts, mode});
        md_test::for_each_output(out, [&](auto &&...dst) {
            counts = {};
            out = 9;
            const auto result = la::dot(x, y, dst...);
            EXPECT_EQ(md::core::to_mdspan(result)(), T{});
            EXPECT_EQ(counts, (std::array{1, 1}));
        });
    }
}

TEST(ProductInputs, CancellationRetriesReuseTheOriginalFactors) {
    check_retry<float>();
    check_retry<double>();

    volatile double data[]{1., -1.};
    const md::mdspan<volatile double, Shape<2>> x(data, Shape<2>{});
    const Fixed<double, 2> y{{1., 1.}};
    double out{};
    md_test::for_each_output(out, [&](auto &&...dst) {
        const auto result = la::dot(x, y, dst...);
        EXPECT_EQ(md::core::to_mdspan(result)(), 0.);
    });
}

TEST(ProductInputs, ReuseAcrossRowsColumnsAndBatches) {
    const double data[]{1., -1.};
    std::array<int, 2> counts{};
    const Reader<double> reader{data, &counts, Repeat::fail};
    using V = md::mdspan<const double, Shape<2>, Layout, Reader<double>>;
    using M = md::mdspan<const double, Shape<1, 2>, Layout, Reader<double>>;
    const V x(data, V::mapping_type{}, reader);
    const M row(data, M::mapping_type{}, reader);
    const Fixed<double, 2, 2> a{{1, 1, 1, 1}};
    const Fixed<double, 2, 2, 1> b{{1, 1, 1, 1}};
    Fixed<double, 2> out{};
    md_test::for_each_output(out, [&](auto &&...dst) {
        counts = {};
        EXPECT_MD_EQ(la::matvec(a, x, dst...), 0.);
        EXPECT_EQ(counts, (std::array{1, 1}));
        counts = {};
        EXPECT_MD_EQ(la::vecmat(x, a, dst...), 0.);
        EXPECT_EQ(counts, (std::array{1, 1}));
    });
    Fixed<double, 2, 1, 1> matrix{};
    md_test::for_each_output(matrix, [&](auto &&...dst) {
        counts = {};
        EXPECT_MD_EQ(la::matmul(row, b, dst...), 0.);
        EXPECT_EQ(counts, (std::array{1, 1}));
    });

    Fixed<double, 0, 2> empty{};
    Fixed<double, 0> none{};
    md_test::for_each_output(none, [&](auto &&...dst) {
        counts = {};
        EXPECT_EQ(la::matvec(empty, x, dst...).size(), 0u);
        EXPECT_EQ(la::vecmat(x, md::transpose(empty), dst...).size(), 0u);
        EXPECT_EQ(counts, (std::array{0, 0}));
    });
}

struct WideReader {
    using element_type = const int;
    using reference = double;
    using data_handle_type = const double *;
    using offset_policy = WideReader;
    double access(const double *p, std::size_t i) const { return p[i]; }
    auto offset(const double *p, std::size_t i) const { return p + i; }
};

TEST(ProductInputs, CheckedReadsPrecedeAllWrites) {
    // Only the second row fails to convert to the declared integer type.
    const double data[]{2., 0x1p40};
    using V = md::mdspan<const int, Shape<2, 1>, Layout, WideReader>;
    const V a(data, V::mapping_type{}, WideReader{});
    const Fixed<int, 1> x{{3}};
    const Fixed<int, 1, 1> b{{3}};
    const auto check = [](auto &out, auto call) {
        md_test::for_each_output(out, [&](auto &&...dst) {
            out.data()[0] = out.data()[1] = 9;
            EXPECT_THROW((void)call(dst...), std::invalid_argument);
            EXPECT_EQ(out.data()[0], 9);
            EXPECT_EQ(out.data()[1], 9);
        });
    };
    Fixed<int, 2> vec{};
    Fixed<int, 2, 1> matrix{};
    Fixed<double, 2> norm{};
    check(vec, [&](auto &&...dst) { return la::dot(a, x, dst...); });
    check(vec, [&](auto &&...dst) { return la::matvec(a, x, dst...); });
    check(vec, [&](auto &&...dst) { return la::matmul(a, x, dst...); });
    check(vec, [&](auto &&...dst) {
        return la::vecmat(x, md::transpose(a), dst...);
    });
    check(matrix, [&](auto &&...dst) { return la::matmul(a, b, dst...); });
    check(norm, [&](auto &&...dst) { return la::norm(a, dst...); });
}

} // namespace
