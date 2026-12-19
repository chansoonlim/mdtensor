/**
 * @file
 * @brief Broadcast offsets, repeated axes and subview contracts.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/math/add.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace ex = md::core::stdex;

constexpr bool scalar_and_empty() {
    int x = 7;
    const auto repeated = md::broadcast_to(x, md::dims<2, std::uint8_t>{20, 20});
    static_assert(std::is_const_v<typename decltype(repeated)::element_type>);
    static_assert(!decltype(repeated)::is_always_unique());

    const auto empty = md::broadcast_to(x, md::dims<2>{3, 0});
    const auto single = md::broadcast_to(x, md::dims<1>{1});
    return repeated.size() == 400 && repeated.stride(0) == 0 &&
           &repeated(19, 19) == &x && !repeated.is_unique() &&
           repeated.is_exhaustive() &&
           repeated.mapping().required_span_size() == 1 &&
           empty.is_unique() && empty.is_exhaustive() &&
           empty.mapping().required_span_size() == 0 && single.is_unique();
}

TEST(BroadcastLayout, ScalarSingletonAndEmpty) {
    static_assert(scalar_and_empty());
    EXPECT_TRUE(scalar_and_empty());
}

constexpr bool slices() {
    using Row = md::tensor<int, md::extents<std::size_t, 4>>;
    const Row row{{10, 20, 30, 40}};
    const auto a = md::broadcast_to(row, md::extents<std::size_t, 3, 4>{});
    const auto r = md::submdspan(a, 1, md::full_extent);
    const auto col = md::submdspan(a, md::full_extent, 2);
    const auto sub = md::submdspan(a, md::full_extent,
                                   ex::extent_slice{1, 2, 2});
    const auto last = md::submdspan(sub, 0, 1);
    const auto empty = md::submdspan(a, 1, std::pair{4, 4});
    static_assert(decltype(r)::static_extent(0) == 4);
    static_assert(decltype(col)::static_extent(0) == 3);
    return !a.is_unique() && a.is_exhaustive() && r.is_unique() &&
           &r(3) == &row(3) && !col.is_unique() &&
           col.mapping().required_span_size() == 1 && &col(2) == &row(2) &&
           !sub.is_unique() && !sub.is_exhaustive() &&
           sub.mapping().required_span_size() == 3 &&
           sub.extent(1) == 2 && &sub(2, 0) == &row(1) &&
           last.is_unique() && &last() == &row(3) &&
           empty.mapping().required_span_size() == 0;
}

TEST(BroadcastLayout, SubmdspanRetainsOnlySurvivingRepetitions) {
    static_assert(slices());
    EXPECT_TRUE(slices());
}

constexpr bool snapshot() {
    using Matrix = md::tensor<int, md::extents<std::size_t, 2, 2>>;
    Matrix x{{1, 2, 3, 4}};
    const auto row = md::submdspan(x, 0, md::full_extent);
    const auto a = md::broadcast_to(row, x.extents());
    static_cast<void>(md::add(a, 1, x));
    return x(0, 0) == 2 && x(0, 1) == 3 && x(1, 0) == 2 && x(1, 1) == 3;
}

TEST(BroadcastLayout, OverlappingSourceIsSnapshotted) {
    static_assert(snapshot());
    EXPECT_TRUE(snapshot());
}
} // namespace
