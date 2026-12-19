/**
 * @file
 * @brief Shared contracts for masked element-wise operations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/bitwise/bitwise_and.hpp"
#include "mdtensor/bitwise/left_shift.hpp"
#include "mdtensor/logic/equal.hpp"
#include "mdtensor/logic/logical_not.hpp"
#include "mdtensor/math/absolute.hpp"
#include "mdtensor/math/clip.hpp"
#include "mdtensor/math/divide.hpp"
#include "mdtensor/math/multiply.hpp"
#endif

namespace {
namespace md = mdtensor;
using Row = md::tensor<int, md::extents<std::size_t, 3>>;

template <typename Out, typename Mask = bool>
concept can_multiply = requires(Out &&out, const Mask &mask) {
    md::multiply(1.7, 1.7, std::forward<Out>(out), mask);
};

template <typename Out>
concept can_compare = requires(Out &out) { md::equal(1, 2, out); };

template <typename Out>
concept can_shift = requires(Out &out) { md::left_shift(true, true, out); };

template <typename Out, typename Limit>
concept can_clip = requires(Out &out, const Limit &hi) {
    md::clip(1.5, std::nullopt, hi, out);
};

template <typename Out>
concept can_divide = requires(Out &out) { md::divide(1, 2, out); };

TEST(Elementwise, OutputConstraintsParticipateInOverloadResolution) {
    using Narrow = md::tensor<float, md::extents<std::size_t, 3>>;
    using Wide = md::tensor<double, md::extents<std::size_t, 3>>;
    using Tagged = decltype(md::noalias(std::declval<Narrow &>()));
    static_assert(can_multiply<Wide &, Row> && can_multiply<double &>);
    static_assert(!can_multiply<const Wide &> && !can_multiply<Wide>);
    static_assert(!can_multiply<float &> && !can_multiply<Tagged>);
    static_assert(!can_multiply<Wide &, std::index_sequence<0>>);
    static_assert(can_compare<bool> && !can_compare<const bool>);
    static_assert(can_shift<std::int8_t> && !can_shift<bool>);
    static_assert(can_divide<double> && !can_divide<int>);
    static_assert(can_clip<Wide, Row> && !can_clip<Narrow, Row>);
    static_assert(!can_clip<Wide, std::index_sequence<0>>);
}

TEST(Elementwise, PreservesOperandTypesAndScalarResults) {
    // NumPy 2.3.5 compares int64 and uint64 exactly at the float64 boundary.
    constexpr auto x = std::int64_t{1} << 53;
    constexpr auto y = std::uint64_t{x} + 1;
    static_assert(!md::equal(x, y));
    static_assert(std::same_as<decltype(md::equal(x, y)), bool>);
    static_assert(std::same_as<decltype(md::bitwise_and(true, true)), bool>);
    static_assert(std::same_as<decltype(md::left_shift(true, true)),
                               std::int8_t>);
    static_assert(md::divide(1, 2) == 0.5);
}

TEST(Elementwise, OutputAndMaskCanEachDetermineShape) {
    constexpr Row mask{{-7, 1, 2}};
    constexpr auto flags = md::logical_not(0, std::nullopt, mask);
    static_assert(flags.size() == 3 && flags(0) && flags(1) && flags(2));

    Row out{};
    const auto view = md::multiply(3, 4, md::noalias(out));
    EXPECT_EQ(view.data_handle(), out.data());
    EXPECT_MD_EQ(out, (Row{{12, 12, 12}}));
}

constexpr bool clipped_with_aliased_bound() {
    const Row values{{2, 5, 20}}, mask{{-1, 0, 1}};
    Row out{{10, 99, 99}};
    // The first write must not change the last element's upper bound.
    const auto y = md::clip(values, std::nullopt, out(0), out, mask);
    return y.data_handle() == out.data() && out(0) == 2 && out(1) == 99 &&
           out(2) == 10;
}

TEST(Elementwise, ClipSnapshotsScalarBoundBeforeMaskedWrites) {
    static_assert(clipped_with_aliased_bound());
    EXPECT_TRUE(clipped_with_aliased_bound());
}

// AUTO conservatively stages an input with a custom accessor. Count accesses
// to distinguish a skipped operation from a full traversal without writes.
struct CountingAccessor {
    using element_type = const int;
    using reference = const int &;
    using data_handle_type = const int *;
    using offset_policy = CountingAccessor;

    std::size_t *reads;

    reference access(data_handle_type p, std::size_t i) const {
        ++*reads;
        return p[i];
    }

    data_handle_type offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

TEST(Elementwise, FalseScalarMaskSkipsAccessAfterShapeValidation) {
    using Shape = md::dims<1>;
    using Layout = md::core::stdex::layout_right;
    int data[]{-1, -2, -3, -4};
    std::size_t reads = 0;
    const md::mdspan<const int, Shape, Layout, CountingAccessor> input{
        data, Layout::mapping<Shape>{Shape{3}}, CountingAccessor{&reads}};
    const md::mdspan<int, Shape> shifted(data + 1, 3);

    const auto view = md::absolute(input, shifted, false);
    EXPECT_EQ(view.data_handle(), shifted.data_handle());
    EXPECT_EQ(reads, 0u);
    EXPECT_MD_EQ(shifted, (Row{{-2, -3, -4}}));

    Row separate{{7, 8, 9}};
    static_cast<void>(md::absolute(input, md::noalias(separate), 0));
    EXPECT_EQ(reads, 0u);
    EXPECT_MD_EQ(separate, (Row{{7, 8, 9}}));

    const md::mdspan<int, Shape> wrong(data + 1, 2);
    EXPECT_THROW(static_cast<void>(md::absolute(input, wrong, false)),
                 std::invalid_argument);
    EXPECT_EQ(reads, 0u);

    static_cast<void>(md::absolute(input, md::always_copy(shifted), false));
    EXPECT_GT(reads, 0u);
    EXPECT_MD_EQ(shifted, (Row{{-2, -3, -4}}));

    static_cast<void>(md::absolute(input, shifted, -1));
    EXPECT_MD_EQ(shifted, (Row{{1, 2, 3}}));
}
} // namespace
