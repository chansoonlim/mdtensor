/**
 * @file
 * @brief Shared contracts for masked element-wise operations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/bitwise/bitwise_and.hpp"
#include "mdtensor/bitwise/left_shift.hpp"
#include "mdtensor/logic/equal.hpp"
#include "mdtensor/logic/logical_not.hpp"
#include "mdtensor/math/absolute.hpp"
#include "mdtensor/math/add.hpp"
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

struct ByValue {
    using element_type = int;
    using reference = int;
    using data_handle_type = int *;
    using offset_policy = ByValue;

    constexpr int access(int *p, std::size_t i) const { return p[i]; }
    constexpr int *offset(int *p, std::size_t i) const { return p + i; }
};

template <typename T>
concept can_tag = requires(T &x) { md::noalias(x); md::always_copy(x); };

TEST(Elementwise, ReadByValueIsAnInputOnly) {
    using E = md::extents<std::size_t, 3>;
    using Layout = md::core::stdex::layout_right;
    using View = md::mdspan<int, E, Layout, ByValue>;
    static_assert(!can_compare<View> && !can_tag<View>);
    static_assert(!md::core::ufunc_assignable_c<View, int>);
    int raw[]{1, 2, 3};
    View input{raw, Layout::mapping<E>{}, ByValue{}};
    EXPECT_MD_EQ(md::multiply(input, 2), (Row{{2, 4, 6}}));
}

TEST(Elementwise, FalseMaskDoesNotReadRankZero) {
    using E = md::extents<std::size_t>;
    using L = md::core::stdex::layout_right;
    std::size_t reads = 0;
    int x = -4, out = 9;
    const md::mdspan<const int, E, L, CountingAccessor> in{
        &x, L::mapping<E>{}, CountingAccessor{&reads}};
    static_cast<void>(md::absolute(in, out, false));
    EXPECT_EQ(reads, 0u);
    EXPECT_EQ(out, 9);
    static_cast<void>(md::absolute(in, out, true));
    EXPECT_EQ(reads, 1u);
    EXPECT_EQ(out, 4);
}

struct Adapter {
    double data[3]{};
    auto to_mdspan() { return md::mdspan<double, md::dims<1>>(data, 3); }
    auto to_mdspan() const {
        return md::mdspan<const double, md::dims<1>>(data, 3);
    }
};

TEST(Elementwise, ExplicitViewForExternalStorage) {
    using Wide = md::tensor<double, md::extents<std::size_t, 3>>;
    static_assert(!can_multiply<Adapter &> && !can_multiply<Wide &, Adapter>);
    static_assert(!can_clip<Wide, Adapter>);
    Adapter buffer;
    static_cast<void>(md::multiply(1.5, 2., buffer.to_mdspan()));
    EXPECT_MD_EQ(buffer.to_mdspan(), (Wide{{3., 3., 3.}}));
}

template <md::Backend mode> constexpr bool constexpr_add() {
    const Row a{{1, 2, 3}};
    const auto result = md::add<void, mode>(a, 4);
    return result(0) == 5 && result(2) == 7;
}

TEST(Elementwise, BackendSelectionPreservesConstantEvaluation) {
    using B = md::Backend;
    static_assert(constexpr_add<B::AUTO>() && constexpr_add<B::SIMD>());
#ifdef MDTENSOR_USE_OPENMP
    static_assert(constexpr_add<B::OPENMP>());
#endif
    using md::core::detail::select_elementwise_backend;
    EXPECT_EQ(select_elementwise_backend(B::AUTO, 3, 3, 3), B::NATIVE);
    EXPECT_EQ(select_elementwise_backend(B::AUTO, 64, 64, 64), B::SIMD);
    EXPECT_EQ(select_elementwise_backend(B::NATIVE, 64, 64, 64), B::NATIVE);
}

TEST(Elementwise, LargeMaskedAndShiftedInputs) {
    constexpr std::size_t n = 131072;
    std::vector<int> data(n + 1), mask(n);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = static_cast<int>(i);
        mask[i] = i % 2;
    }
    using V = md::mdspan<int, md::dims<1>>;
    V src(data.data(), n), out(data.data() + 1, n);
    static_cast<void>(md::add(src, 2, out));
    static_cast<void>(md::add<void, md::Backend::SIMD>(
        out, 1, out, V(mask.data(), n)));
    for (std::size_t i = 0; i < n; ++i) {
        ASSERT_EQ(out(i), static_cast<int>(i) + 2 + mask[i]);
    }
}

TEST(Elementwise, SimdWithStridesAndRepeatedAxes) {
    using E = md::dims<2>;
    using L = md::core::stdex::layout_stride;
    int data[2 * 64]{}, bias[2] = {1, 2};
    const md::mdspan<int, E, L> out{
        data, L::mapping<E>{E{2, 32}, std::array<std::size_t, 2>{64, 2}}};
    const md::mdspan<int, E> rows(bias, 2, 1);
    const auto check = [&]<md::Backend mode>() {
        static_cast<void>(md::add<void, mode>(rows, 1, out));
        for (std::size_t i = 0; i < 128; ++i) {
            ASSERT_EQ(data[i], i % 2 ? 0 : 2 + static_cast<int>(i / 64));
            data[i] = 0;
        }
    };
    check.template operator()<md::Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
#endif
}
} // namespace
