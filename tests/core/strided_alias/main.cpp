/**
 * @file
 * @brief Strided views whose address ranges intersect.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#endif

namespace {
namespace md = mdtensor;
using Layout = md::core::stdex::layout_stride;
using md::core::detail::overlap_status;
using md::core::detail::span_relation;
constexpr auto outputs = std::integer_sequence<bool, false, false>{};

constexpr auto line(int *p, std::size_t step) {
    using E = md::dims<1>;
    return md::mdspan<int, E, Layout>{p,
                                      Layout::mapping{E{3}, std::array{step}}};
}

constexpr bool same_stride() {
    int data[8]{};
    auto x = line(data, 2), y = line(data + 1, 2), z = line(data + 2, 2);
    return span_relation(x, y) == overlap_status::disjoint &&
           span_relation(y, x) == overlap_status::disjoint &&
           span_relation(x, z) == overlap_status::overlap;
}

TEST(StridedAlias, EqualStrides) {
    static_assert(same_stride());
    EXPECT_TRUE(same_stride());
}

TEST(StridedAlias, DisjointInterleavedInputsAreNotCopied) {
    int data[14]{};
    const auto x = line(data, 4);
    const auto y = line(data + 1, 6);
    for (std::size_t i = 0; i < 3; i++) {
        x(i) = static_cast<int>(i + 1);
    }
    std::size_t i = 0;
    md::core::batch(
        [&](const int &in, int &out) {
            EXPECT_EQ(&in, &x(i++));
            out = -in;
        },
        std::integer_sequence<bool, true, false>{}, x, y);
    EXPECT_EQ(i, 3u);
    EXPECT_EQ(y(2), -3);
}

TEST(StridedAlias, BroadcastRowsKeepTheirPitch) {
    int data[10]{};
    const auto repeated =
        md::core::broadcast_to(line(data, 4), md::dims<2>{3, 3});
    EXPECT_EQ(span_relation(repeated, line(data + 1, 4)),
              overlap_status::disjoint);
    EXPECT_TRUE(
        md::core::detail::needs_snapshot<false>(repeated, line(data, 4)));
}

TEST(StridedAlias, CongruentStridesCanMissOrCollide) {
    int data[19]{};
    auto x = line(data, 4);     // 0, 4, 8
    auto y = line(data + 6, 6); // 6, 12, 18
    auto z = line(data + 2, 6); // 2, 8, 14
    int calls = 0;
    const auto visit = [&](int &, int &) { ++calls; };
    md::core::batch(visit, outputs, x, y);
    EXPECT_EQ(calls, 3);
    EXPECT_THROW(md::core::batch(visit, outputs, x, z), std::invalid_argument);
    EXPECT_EQ(calls, 3);
}

TEST(StridedAlias, PaddedRowsAndWraparound) {
    using E = md::dims<2>;
    using Matrix = md::mdspan<int, E, Layout>;
    const auto map = Layout::mapping{E{3, 2}, std::array{6, 1}};
    int data[19]{};
    Matrix x(data, map), y(data + 3, map), z(data + 5, map);
    EXPECT_EQ(span_relation(x, y), overlap_status::disjoint);
    EXPECT_EQ(span_relation(y, x), overlap_status::disjoint);
    EXPECT_THROW(md::core::batch([](int &, int &) {}, outputs, x, z),
                 std::invalid_argument);
}

TEST(StridedAlias, PaddedSubmatrices) {
    md::tensor<int, md::extents<std::size_t, 2, 4>> a{{0, 1, 2, 3, 4, 5, 6, 7}};
    const auto x = md::submdspan(a, md::full_extent, md::slice<0, 2>{});
    const auto y = md::submdspan(a, md::full_extent, md::slice<2, 4>{});
    const auto z = md::submdspan(a, md::full_extent, md::slice<1, 3>{});

    // Disjoint columns share a backing array but need no temporary.
    std::size_t i = 0;
    md::core::batch(
        [&](const int &in, int &out) {
            EXPECT_EQ(&in, &x(i / 2, i % 2));
            ++i;
            out = in;
        },
        std::integer_sequence<bool, true, false>{}, x, y);
    EXPECT_EQ(i, 4u);

    // A one-column shift must read the original values of both rows.
    md::copyto(z, x);
    EXPECT_EQ(z(0, 1), 1);
    EXPECT_EQ(z(1, 1), 5);

    using Left = md::core::stdex::layout_left;
    const md::mdspan<int, md::dims<2>, Left> b(a.data(), 4, 2);
    const auto u = md::submdspan(b, std::pair{0, 2}, md::full_extent);
    const auto v = md::submdspan(b, std::pair{2, 4}, md::full_extent);
    EXPECT_EQ(span_relation(u, v), overlap_status::disjoint);
}

TEST(StridedAlias, IgnoreSingletonAxesAndEmptySpans) {
    using E = md::dims<3>;
    using Cube = md::mdspan<int, E, Layout>;
    int data[64]{};
    const Cube x(data, Layout::mapping{E{2, 1, 3}, std::array{24, 1, 4}});
    const Cube y(data + 1, Layout::mapping{E{2, 1, 3}, std::array{36, 1, 6}});
    const Cube empty(data, Layout::mapping{E{2, 0, 3}, std::array{24, 1, 4}});
    EXPECT_EQ(span_relation(x, y), overlap_status::disjoint);
    EXPECT_EQ(span_relation(x, empty), overlap_status::disjoint);
}

} // namespace
