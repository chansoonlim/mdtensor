/**
 * @file
 * @brief Dense result dimensions must fit both the mapping and its container.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/gtest.hpp"
#include "tests/common/property.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/full.hpp"
#include "mdtensor/manipulation/concatenate.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/add.hpp"
#endif

namespace {
namespace md = mdtensor;
using Small = md::dims<2, std::uint8_t>;

TEST(ShapeRange, BroadcastWidensDenseResult) {
    const auto a = md::full<int>(Small{20, 1}, 2);
    const auto b = md::full<int>(Small{1, 20}, 3);
    const auto c = md::add(a, b);
    EXPECT_EQ(c.size(), 400u);
    EXPECT_EQ(c.container().size(), 400u);
    EXPECT_EQ(c(19, 19), 5);

    constexpr auto x = md::full<int>(md::extents<std::uint8_t, 20, 1>{}, 1);
    constexpr auto y = md::full<int>(md::extents<std::uint8_t, 1, 20>{}, 2);
    constexpr auto z = md::add(x, y);
    static_assert(decltype(z)::rank_dynamic() == 0 && z.size() == 400);
    static_assert(z(19, 19) == 3);
}

TEST(ShapeRange, ConcatenationPreservesAllElements) {
    using E = md::dims<1, std::uint8_t>;
    const auto a = md::full<int>(E{200}, 1);
    const auto b = md::full<int>(E{100}, 2);
    const auto c = md::concatenate(a, b);
    EXPECT_EQ(c.size(), 300u);
    EXPECT_EQ(c(199), 1);
    EXPECT_EQ(c(200), 2);
    EXPECT_EQ(c(299), 2);
}

TEST(ShapeRange, RejectsUnrepresentableExplicitSizesBeforeAllocation) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    using Narrow = md::tensor<int, Small>;
    using Wide = md::tensor<int, md::dims<2>>;
    EXPECT_THROW(static_cast<void>(Wide(-1, 0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::empty<int>(Small{20, 20})),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(20, 20)), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(1, 300)), std::length_error);
    EXPECT_THROW(static_cast<void>(md::empty<int>(md::dims<2>{limit, 2})),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(md::detail::concatenate_extents<0>(
                     md::dims<1>{limit}, md::dims<1>{1})),
                 std::length_error);
    EXPECT_EQ(md::empty<int>(Small{20, 0}).size(), 0u);
}

TEST(ShapeRange, ChecksSourceDimensionsBeforeConversion) {
    using Narrow = md::tensor<int, Small>;
    using Signed = md::dims<2, std::int8_t>;
    using C = std::integral_constant<int, 20>;
    const Signed shape{20, 20};
    EXPECT_THROW(static_cast<void>(Narrow(shape)), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(C{}, C{})), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(20., 20.)), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(3.5, 2)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Narrow(-1., 2)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Narrow(300., 0.)), std::length_error);
    EXPECT_THROW(static_cast<void>(Narrow(std::vector<int>(400), shape)),
                 std::length_error);
    EXPECT_EQ(Narrow(Signed{3, 2}).container().size(), 6u);
    EXPECT_EQ(Narrow(C{}, 2.).container().size(), 40u);
}

TEST(ShapeRange, DenormalDimensionsRemainFractional) {
    using Matrix = md::tensor<int, md::dims<2>>;
    const auto check = []<class T>() {
        const volatile T small = std::numeric_limits<T>::denorm_min();
        const volatile T negative = -std::numeric_limits<T>::denorm_min();
        const volatile T zero = T{};
        EXPECT_THROW(static_cast<void>(Matrix(small, 2)),
                     std::invalid_argument);
        EXPECT_THROW(static_cast<void>(Matrix(0, negative)),
                     std::invalid_argument);
        EXPECT_EQ(Matrix(zero, 2).extent(0), 0u);
        EXPECT_EQ(Matrix(2, -zero).extent(1), 0u);
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

TEST(ShapeRange, ValidatesFixedAxesAndSuppliedCapacityBeforeMove) {
    using E = md::extents<std::size_t, 2, md::core::dyn>;
    using Matrix = md::tensor<int, E>;
    EXPECT_THROW(static_cast<void>(Matrix(3, 4)), std::invalid_argument);
    EXPECT_EQ(Matrix(4).size(), 8u);
    EXPECT_EQ(Matrix(2, 4).size(), 8u);

    std::vector<int> short_buffer{1, 2, 3};
    EXPECT_THROW(static_cast<void>(Matrix(E{2}, std::move(short_buffer))),
                 std::length_error);
    EXPECT_EQ(short_buffer.size(), 3u);
    EXPECT_THROW(static_cast<void>(Matrix(short_buffer, 2, 2)),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Matrix(short_buffer, E{2})),
                 std::length_error);

    using Strided = md::core::mdarray<int, E, md::core::stdex::layout_stride>;
    const Strided::mapping_type map{E{2}, std::array<std::size_t, 2>{3, 1}};
    EXPECT_THROW(static_cast<void>(Strided(map, std::vector<int>(4))),
                 std::length_error);
    EXPECT_EQ(Strided(map, std::vector<int>(5)).container().size(), 5u);
}

TEST(ShapeRange, ChecksHeterogeneousAssignmentBeforeMutation) {
    using Narrow = md::tensor<int, Small>;
    using Wide = md::tensor<int, md::dims<2>>;
    Narrow dst{{7}, 1, 1};
    const Wide too_wide(1, 300);
    EXPECT_THROW(dst = too_wide, std::length_error);
    Wide too_large(20, 20);
    const auto *source = too_large.data();
    EXPECT_THROW(dst = std::move(too_large), std::length_error);
    EXPECT_EQ(too_large.data(), source);
    EXPECT_EQ(too_large.container().size(), 400u);
    ASSERT_EQ(dst.extent(0), 1);
    ASSERT_EQ(dst.extent(1), 1);
    ASSERT_EQ(dst.container().size(), 1u);
    EXPECT_EQ(dst(0, 0), 7);

    using FixedRows = md::tensor<int, md::extents<std::size_t, 2, md::dyn>>;
    FixedRows rows(3);
    EXPECT_THROW(rows = Wide(3, 2), std::invalid_argument);
    EXPECT_EQ(rows.extent(1), 3u);

    Wide src{{1, 2, 3, 4}, 2, 2};
    dst = src;
    EXPECT_EQ(dst(1, 0), 3);
    EXPECT_NE(dst.data(), src.data());
    const auto *data = src.data();
    dst = std::move(src);
    EXPECT_EQ(dst.data(), data);
    EXPECT_EQ(dst(1, 1), 4);

    dst = Small{2, 3};
    EXPECT_EQ(dst.size(), 6);
    EXPECT_THROW(dst = (Small{20, 20}), std::length_error);
    EXPECT_EQ(dst.size(), 6);
}

TEST(ShapeRange, SameOwnerReferenceUsesCopyOperations) {
    using A = md::tensor<int, md::dims<2>>;
    A src{{1, 2, 3, 4}, 2, 2}, dst(1, 1);
    dst = std::cref(src);
    ASSERT_EQ(dst.extent(0), 2u);
    ASSERT_EQ(dst.extent(1), 2u);
    EXPECT_EQ(dst(1, 1), 4);
    EXPECT_NE(dst.data(), src.data());
    src(1, 1) = 5;
    dst = std::ref(src);
    EXPECT_EQ(dst(1, 1), 5);
    EXPECT_EQ(A(std::cref(src))(1, 1), 5);
}

TEST(ShapeRange, EmptyShapeChecksStridesInLayoutOrder) {
    namespace ex = md::core::stdex;
    using E = md::dims<3, std::uint8_t>;
    using Left = md::core::mdarray<int, E, ex::layout_left>;
    using Right = md::core::mdarray<int, E, ex::layout_right>;
    const Left left(0, 20, 20);
    EXPECT_EQ(left.size(), 0);
    EXPECT_EQ(left.stride(0), 1);
    EXPECT_EQ(left.stride(2), 0);
    const Right right(20, 20, 0);
    EXPECT_EQ(right.size(), 0);
    EXPECT_EQ(right.stride(0), 0);
    EXPECT_EQ(right.stride(2), 1);
    EXPECT_THROW(static_cast<void>(Right(0, 20, 20)), std::length_error);
    EXPECT_THROW(static_cast<void>(Left(20, 20, 0)), std::length_error);
}

TEST(ShapeRange, RejectsStrideNarrowingBeforeCopyOrMove) {
    using L = md::core::stdex::layout_stride;
    using E = md::dims<2>;
    using Wide = md::core::mdarray<int, E, L>;
    using Narrow = md::core::mdarray<int, Small, L>;
    EXPECT_EQ(Narrow(Narrow::mapping_type{}).size(), 0);
    Wide src(Wide::mapping_type{E{2, 1}, std::array{1, 300}},
             std::vector<int>{1, 2});
    Narrow dst(Narrow::mapping_type{Small{2, 1}, std::array{1, 2}},
               std::vector<int>{7, 8});
    EXPECT_EQ(src.mapping().required_span_size(), 2u);
    EXPECT_THROW(static_cast<void>(Narrow(src)), std::length_error);
    EXPECT_THROW(dst = src, std::length_error);
    const auto *data = src.data();
    EXPECT_THROW(dst = std::move(src), std::length_error);
    EXPECT_EQ(src.data(), data);
    EXPECT_EQ(dst.stride(1), 2);
    EXPECT_EQ(dst(1, 0), 8);

    // The largest representable singleton stride is valid.
    dst = Wide(Wide::mapping_type{E{2, 1}, std::array{1, 255}},
               std::vector<int>{1, 2});
    EXPECT_EQ(dst.stride(1), 255);
    EXPECT_EQ(dst(1, 0), 2);
}

TEST(ShapeRange, LogicalSizeExcludesPaddingAndSpareStorage) {
    const md::tensor<int, Small> a(std::vector<int>(256), 2, 2);
    EXPECT_EQ(a.size(), 4);
    EXPECT_EQ(a.size(), a.to_mdspan().size());
    EXPECT_EQ(a.container().size(), 256u);
    const md::tensor<int, Small> empty(std::vector<int>(8), 2, 0);
    EXPECT_EQ(empty.size(), 0);

    using E = md::dims<2>;
    using Strided = md::core::mdarray<int, E, md::core::stdex::layout_stride>;
    const Strided::mapping_type map{E{2, 2}, std::array<std::size_t, 2>{3, 1}};
    const Strided padded(map, std::vector<int>(8));
    EXPECT_EQ(padded.size(), 4u);
    EXPECT_EQ(padded.mapping().required_span_size(), 5u);
    EXPECT_EQ(padded.container().size(), 8u);
}

namespace ex = md::core::stdex;

TEST(ShapeRange, EmptyDenseSpanChecksForwardArithmetic) {
    using E = md::dims<3, std::int32_t>;
    using Right = md::tensor<int, E>;
    using Fixed = md::tensor<int, md::extents<std::int32_t, 50000, 50000, 0>>;
    using Left = md::core::mdarray<int, E, ex::layout_left>;
    using Padded = md::core::mdarray<int, E, ex::layout_right_padded<8>>;
    // The suffix products all fit, but Kokkos evaluates the prefix first.
    EXPECT_THROW(static_cast<void>(Right(50000, 50000, 0)), std::length_error);
    EXPECT_THROW(static_cast<void>(Fixed{}), std::length_error);
    EXPECT_THROW(static_cast<void>(Padded(50000, 50000, 0)), std::length_error);
    std::vector<int> storage{42};
    EXPECT_THROW(
        static_cast<void>(Right(E{50000, 50000, 0}, std::move(storage))),
        std::length_error);
    ASSERT_EQ(storage.size(), 1u);
    EXPECT_EQ(storage.front(), 42);
    const Right x(50000, 0, 50000);
    EXPECT_THROW(static_cast<void>(md::reshape(x, E{50000, 50000, 0})),
                 std::length_error);
    static_assert(Left(0, 50000, 50000).mapping().required_span_size() == 0);
    static_assert(Right(46340, 46340, 0).mapping().required_span_size() == 0);

    // Small integers promote to int, then narrow after each multiplication.
    using Narrow = md::tensor<int, md::dims<4, std::uint16_t>>;
    static_assert(Narrow(256, 256, 65535, 0).mapping().required_span_size() ==
                  0);
    if constexpr (std::numeric_limits<int>::digits == 31) {
        EXPECT_THROW(static_cast<void>(Narrow(65535, 65535, 1, 0)),
                     std::length_error);
    }
}

TEST(ShapeRange, EmptyRemappingChecksStridesAndPartialSpan) {
    using Scalar = md::extents<int>;
    // A scalar has no strides to query when converting a dense mapping.
    using Target = md::core::mdarray<int, Scalar, ex::layout_stride>;
    static_assert(Target(ex::layout_right::mapping<Scalar>{}).size() == 1);

    constexpr md::tensor<int, md::extents<int, 2, 3, 0>> src{};
    constexpr auto reversed = md::transpose(src);
    static_assert(reversed.extent(0) == 0 && reversed.stride(0) == 1);
    static_assert(reversed.stride(1) == 1 && reversed.stride(2) == 3);
    // Keep separate stride chains when two empty axes change position.
    const md::tensor<int, md::dims<4, std::int32_t>> split(50000, 0, 50000, 0);
    const auto t = md::transpose<0, 2, 1, 3>(split);
    EXPECT_EQ(t.stride(0), 1);
    EXPECT_EQ(t.stride(1), 1);
    EXPECT_EQ(t.stride(2), 50000);
    EXPECT_EQ(t.mapping().required_span_size(), 0);
    using E = md::dims<3, std::int32_t>;
    using Strided = md::core::mdarray<int, E, ex::layout_stride>;
    constexpr auto n = 1'500'000'000;
    const md::tensor<int, E> a(n, 0, n);
    EXPECT_THROW(static_cast<void>(md::transpose<0, 2, 1>(a)),
                 std::length_error);
    // A legal permutation can still overflow the partial span before
    // required_span_size reaches the zero axis.
    const Strided::mapping_type map{E{n, n, 0}, std::array{1, 1, n}};
    EXPECT_THROW(static_cast<void>(Strided(map)), std::length_error);
    const auto ok = md::transpose<1, 0, 2>(a);
    EXPECT_EQ(ok.mapping().required_span_size(), 0);
    EXPECT_EQ(ok.stride(0), n);
}

TEST(ShapeRange, ValidatesPaddingBeforeMappingOrTransfer) {
    using Right = md::core::mdarray<int, Small, ex::layout_right_padded<64>>;
    using Left = md::core::mdarray<int, Small, ex::layout_left_padded<64>>;
    const Right right(3, 3);
    EXPECT_EQ(right.size(), 9);
    EXPECT_EQ(right.container().size(), 131u);
    EXPECT_EQ(Left(3, 3).container().size(), 131u);
    for (int n : {4, 5}) {
        EXPECT_THROW(static_cast<void>(Right(n, 3)), std::length_error);
        EXPECT_THROW(static_cast<void>(Left(3, n)), std::length_error);
    }
    // Even an empty matrix must have a representable aligned stride.
    EXPECT_THROW(static_cast<void>(Right(0, 193)), std::length_error);
    std::vector<int> data(195);
    EXPECT_THROW(static_cast<void>(Right(std::move(data), 4, 3)),
                 std::length_error);
    EXPECT_EQ(data.size(), 195u);
    EXPECT_THROW(static_cast<void>(Right(std::vector<int>(130), 3, 3)),
                 std::length_error);
    using Fixed =
        md::core::mdarray<int, md::extents<std::size_t, 3, 3>,
                          ex::layout_right_padded<64>, std::array<int, 9>>;
    EXPECT_THROW(static_cast<void>(Fixed{}), std::length_error);
}

TEST(ShapeRange, DefaultEmptyShapesValidateImpliedStrides) {
    using Static = md::tensor<int, md::extents<std::uint8_t, 0, 20, 20>>;
    using Mixed = md::tensor<int, md::extents<std::uint8_t, md::dyn, 20, 20>>;
    using Left = md::core::mdarray<int, md::extents<std::uint8_t, 20, 20, 0>,
                                   ex::layout_left>;
    EXPECT_THROW(static_cast<void>(Static{}), std::length_error);
    EXPECT_THROW(static_cast<void>(Mixed{}), std::length_error);
    EXPECT_THROW(static_cast<void>(Left{}), std::length_error);
    constexpr md::tensor<int, md::extents<std::uint8_t, 0, 15, 17>> ok{};
    static_assert(ok.size() == 0 && ok.stride(0) == 255);
    using Padded = md::core::mdarray<int, md::dims<3, std::uint8_t>,
                                     ex::layout_right_padded<64>>;
    EXPECT_THROW(static_cast<void>(Padded(4, 0, 1)), std::length_error);
    EXPECT_THROW(static_cast<void>(Padded(0, 4, 1)), std::length_error);
}

TEST(ShapeRange, DefaultLayoutStrideChecksOnlyImpliedProducts) {
    using E = md::extents<std::uint8_t, md::dyn, 20, 20>;
    using A = md::core::mdarray<int, E, ex::layout_stride>;
    EXPECT_THROW(static_cast<void>(A{}), std::length_error);

    // No row-major stride of 400 is needed for an explicit empty mapping.
    constexpr A explicit_map(A::mapping_type{E{0}, std::array{1, 20, 1}});
    static_assert(explicit_map.size() == 0 && explicit_map.stride(0) == 1);
    using Fits = md::extents<std::uint8_t, md::dyn, 15, 17>;
    constexpr md::core::mdarray<int, Fits, ex::layout_stride> ok{};
    static_assert(ok.size() == 0 && ok.stride(0) == 255);
}

TEST(ShapeRange, ExplicitStrideStorageConversionsPreserveViewsAndAllocators) {
    using E = md::dims<2>;
    using Src = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    using Dst = md::core::mdarray<int, E, ex::layout_stride, std::span<int, 4>>;
    static_assert(std::is_constructible_v<Dst, const Src &>);
    int data[]{10, 20, 30, 40};
    const Src src(E{2, 2}, std::span<int>{data});
    Dst view(src);
    EXPECT_EQ(view.data(), data);
    EXPECT_EQ(view.stride(0), 2u);
    EXPECT_EQ(view(1, 1), 40);
    const Src shorter(E{1, 2}, std::span<int>{data, 2});
    EXPECT_THROW(view = shorter, std::length_error);
    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view(1, 1), 40);

    using Text = md::core::mdarray<char, E, ex::layout_right, std::string>;
    using Copy =
        md::core::mdarray<char, E, ex::layout_stride, std::pmr::string>;
    const Text text(E{2, 2}, std::string("abcd"));
    Copy copy(text);
    EXPECT_EQ(copy(1, 1), 'd');
    copy = Text(E{2, 2}, std::string("efgh"));
    EXPECT_EQ(copy(1, 1), 'h');
    std::pmr::monotonic_buffer_resource pool;
    const Copy allocated(text, std::pmr::polymorphic_allocator<char>{&pool});
    EXPECT_EQ(allocated.container().get_allocator().resource(), &pool);
    EXPECT_EQ(allocated(1, 1), 'd');
}

TEST(ShapeRange, BorrowOnlyLiveStorage) {
    using E = md::dims<2>;
    using Owner = md::tensor<int, E>;
    using Src = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    const auto check = []<class Layout, std::size_t N>() {
        using Dst =
            md::core::mdarray<const int, E, Layout, std::span<const int, N>>;
        static_assert(!std::is_constructible_v<Dst, Owner &&>);
        static_assert(!std::is_constructible_v<Dst, const Owner &&>);
        static_assert(!std::is_assignable_v<Dst &, Owner &&>);
        static_assert(!std::is_assignable_v<Dst &, const Owner &&>);
        static_assert(std::is_constructible_v<Dst, const Owner &>);
        static_assert(std::is_assignable_v<Dst &, const Owner &>);
        static_assert(!std::is_constructible_v<Dst, E, std::vector<int>>);
        static_assert(!std::is_constructible_v<Dst, std::vector<int>, E>);
        static_assert(
            !std::is_constructible_v<Dst, std::vector<int>, int, int>);
        Owner a(2, 2), b(2, 2);
        Dst view(a);
        EXPECT_EQ(view.data(), a.data());
        view = b;
        EXPECT_EQ(view.data(), b.data());

        // A temporary span owner borrows an independently live buffer.
        int data[]{1, 2, 3, 4};
        const Dst other(Src(E{2, 2}, std::span<int>{data}));
        EXPECT_EQ(other.data(), data);
        view = Src(E{2, 2}, std::span<int>{data});
        EXPECT_EQ(view.data(), data);
    };
    check.template operator()<ex::layout_right, 4>();
    check.template operator()<ex::layout_right, std::dynamic_extent>();
    check.template operator()<ex::layout_stride, 4>();
    check.template operator()<ex::layout_stride, std::dynamic_extent>();
}

TEST(ShapeRange, SpanChecksRequiredStorageInBothArgumentOrders) {
    using E = md::dims<2>;
    using View = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    using Read =
        md::core::mdarray<const int, E, ex::layout_right, std::span<const int>>;
    constexpr E shape{2, 2};
    std::vector<int> data(3);
    EXPECT_THROW(static_cast<void>(View(shape, data)), std::length_error);
    EXPECT_THROW(static_cast<void>(View(data, shape)), std::length_error);
    EXPECT_THROW(static_cast<void>(Read(shape, std::as_const(data))),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Read(std::as_const(data), shape)),
                 std::length_error);
    int small[3]{};
    EXPECT_THROW(static_cast<void>(View(shape, small)), std::length_error);
    using Strided =
        md::core::mdarray<int, E, ex::layout_stride, std::span<int>>;
    const Strided::mapping_type map{shape, std::array{3, 1}};
    data.resize(4);
    EXPECT_THROW(static_cast<void>(Strided(map, data)), std::length_error);
    EXPECT_EQ(View(shape, data).data(), data.data());
    EXPECT_EQ(View(data, shape).data(), data.data());
    data.resize(5);
    EXPECT_EQ(Strided(map, data).data(), data.data());
    EXPECT_EQ(View(shape, data).container().size(), 5u);
    EXPECT_EQ(Read(shape, std::as_const(data)).data(), data.data());
}

TEST(ShapeRange, ImplicitStorageUsesConvertedLengthInBothOrders) {
    using E = md::dims<2>;
    using Owner = md::tensor<int, E>;
    using Borrow = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    using Text = md::core::mdarray<char, E, ex::layout_right, std::string>;
    constexpr E shape{2, 2};
    std::vector<int> data{1, 2, 3};
    std::span<int> span(data);
    EXPECT_THROW(static_cast<void>(Owner(shape, std::ref(data))),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Owner(std::cref(data), shape)),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Borrow(shape, std::ref(span))),
                 std::length_error);
    EXPECT_THROW(static_cast<void>(Borrow(std::ref(span), shape)),
                 std::length_error);

    // The source array includes a terminator. Its string has only three bytes.
    EXPECT_THROW(static_cast<void>(Text(shape, "abc")), std::length_error);
    EXPECT_THROW(static_cast<void>(Text("abc", shape)), std::length_error);
    const char *short_text = "abc";
    EXPECT_THROW(
        static_cast<void>(Text(shape, short_text, std::allocator<char>{})),
        std::length_error);
    EXPECT_EQ(Text(shape, "abcd").container(), "abcd");

    data.push_back(4);
    span = data;
    EXPECT_EQ(Borrow(shape, std::cref(span)).data(), data.data());
    EXPECT_EQ(Owner(shape, std::ref(data)).container(), data);
    struct Converted {
        int &count;
        operator std::vector<int>() const {
            ++count;
            return {1, 2, 3, 4};
        }
    };
    int count = 0;
    EXPECT_EQ(Owner(shape, Converted{count}).container(), data);
    EXPECT_EQ(count, 1);
}

struct Entry {
    int value;
};

template <class T> struct EntryAccessor {
    using element_type = T;
    using reference = T &;
    using data_handle_type =
        std::conditional_t<std::is_const_v<T>, const Entry *, Entry *>;
    using offset_policy = EntryAccessor;
    constexpr reference access(data_handle_type p, std::size_t i) const {
        return p[i].value;
    }
    constexpr auto offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

template <typename T, typename A>
concept accepts_accessor =
    requires(T &&x, const A &a) { std::forward<T>(x).to_mdspan(a); };

TEST(ShapeRange, IncompatibleMemberHandlesFailSubstitution) {
    using E = md::dims<2>;
    using Owner = md::tensor<int, E>;
    using Borrow = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    using Read = EntryAccessor<const int>;
    using View = md::mdspan<const int, E, ex::layout_right, Read>;
    static_assert(
        std::is_constructible_v<View, const Entry *, View::mapping_type, Read>);
    static_assert(!accepts_accessor<Owner &, EntryAccessor<int>>);
    static_assert(!accepts_accessor<const Owner &, Read>);
    static_assert(!accepts_accessor<Borrow, EntryAccessor<int>>);
    static_assert(accepts_accessor<Owner &, ex::default_accessor<int>>);
    static_assert(
        accepts_accessor<const Owner &, ex::default_accessor<const int>>);
    static_assert(accepts_accessor<Borrow, ex::default_accessor<int>>);
}

template <typename T>
concept has_member_view = requires(T &&x) { std::forward<T>(x).to_mdspan(); };

TEST(ShapeRange, OnlyBorrowedStorageExposesViewsFromRvalues) {
    using E = md::dims<2>;
    using Owner = md::tensor<int, E>;
    using Borrow = md::core::mdarray<int, E, ex::layout_right, std::span<int>>;
    using View = md::mdspan<int, E>;
    using Read = md::mdspan<const int, E>;
    using Strided = md::mdspan<const int, E, ex::layout_stride>;
    static_assert(!has_member_view<Owner> && !has_member_view<const Owner>);
    static_assert(!std::is_convertible_v<Owner &&, View>);
    static_assert(!std::is_convertible_v<Owner &&, Read>);
    static_assert(!std::is_convertible_v<const Owner &&, Read>);
    static_assert(!std::is_convertible_v<Owner &&, Strided>);
    static_assert(!std::is_convertible_v<const Owner &, View>);
    static_assert(has_member_view<Borrow> && has_member_view<const Borrow>);
    static_assert(std::is_convertible_v<const Borrow &&, Read>);
    Owner owner(2, 2);
    const View v = owner;
    const Strided s = std::as_const(owner);
    EXPECT_EQ(v.data_handle(), owner.data());
    EXPECT_EQ(s.data_handle(), owner.data());
    EXPECT_EQ(owner.to_mdspan(ex::default_accessor<int>{}).data_handle(),
              owner.data());
    int data[4]{};
    const View from_member = Borrow(E{2, 2}, data).to_mdspan();
    const View converted = Borrow(E{2, 2}, data);
    from_member(1, 1) = 9;
    EXPECT_EQ(converted(1, 1), 9);
    EXPECT_EQ(data[3], 9);
}

TEST(ShapeRange, FixedSpanRequiresExactStorageBeforeAssignment) {
    using E = md::dims<2>;
    const auto check = []<class From, class To>(std::size_t n) {
        using Src = md::core::mdarray<int, E, From, std::span<int>>;
        using Dst = md::core::mdarray<int, E, To, std::span<int, 4>>;
        int data[8]{}, previous[4]{};
        const Src src(
            typename Src::mapping_type(ex::layout_right::mapping<E>(E{1, 2})),
            std::span<int>{data, n});
        Dst dst(
            typename Dst::mapping_type(ex::layout_right::mapping<E>(E{2, 2})),
            std::span<int, 4>{previous});
        if (n == 4) {
            EXPECT_EQ(Dst(src).data(), data);
            dst = src;
            EXPECT_EQ(dst.data(), data);
            EXPECT_EQ(dst.extent(0), 1u);
        } else {
            EXPECT_THROW(static_cast<void>(Dst(src)), std::length_error);
            EXPECT_THROW(dst = src, std::length_error);
            EXPECT_EQ(dst.data(), previous);
            EXPECT_EQ(dst.extent(0), 2u);
        }
    };
    md_test::for_cases(0xb091u, 32, [&](auto &rng) {
        const auto n = rng.integer(2, 8);
        check.template operator()<ex::layout_right, ex::layout_right>(n);
        check.template operator()<ex::layout_stride, ex::layout_stride>(n);
        check.template operator()<ex::layout_right, ex::layout_stride>(n);
    });
}

TEST(ShapeRange, OwnerConversionRequiresAnAllocator) {
    using E = md::dims<2>;
    using Text = md::core::mdarray<char, E, ex::layout_right, std::string>;
    using Copy = md::core::mdarray<char, E, ex::layout_stride, std::string>;
    // The argument 2 would select string(src, pos), keeping just "cd".
    static_assert(!std::is_constructible_v<Text, const Text &, std::size_t>);
    static_assert(!std::is_constructible_v<Copy, const Text &, std::size_t>);
    static_assert(!std::is_constructible_v<Text, E, std::string, std::size_t>);
    static_assert(!std::is_constructible_v<Text, std::string, E, std::size_t>);
    const Text src(E{2, 2}, std::string("abcd"));
    const Copy dst(src, std::allocator<char>{});
    EXPECT_EQ(dst.container(), "abcd");
}

TEST(ShapeRange, EmptyStridePrefixUsesTheMappingIndexType) {
    using Src = md::core::mdarray<int, md::dims<4>, ex::layout_stride>;
    using Narrow = md::dims<4, std::uint16_t>;
    using Dst = md::core::mdarray<int, Narrow, ex::layout_stride>;
    constexpr std::array strides{1, 1, 65535, 65535};
    // The first two terms accumulate to 65536, which becomes zero in
    // uint16_t before the third term is added in promoted arithmetic.
    constexpr Src src(
        Src::mapping_type{md::dims<4>{65535, 2, 32769, 0}, strides});
    constexpr Dst dst(src);
    static_assert(dst.mapping().required_span_size() == 0);
    static_assert(dst.stride(2) == 65535);
    md_test::for_cases(0xe1a8u, 48, [&](auto &rng) {
        const int p = rng.integer(2, 65535);
        const Src a(
            Src::mapping_type{md::dims<4>{p, 65537 - p, 32769, 0}, strides});
        const Dst b(a);
        EXPECT_EQ(b.size(), 0);
        EXPECT_EQ(b.mapping().required_span_size(), 0);
        for (int i = 0; i < 4; ++i) {
            EXPECT_EQ(b.extent(i), a.extent(i));
            EXPECT_EQ(b.stride(i), a.stride(i));
        }
    });
    if constexpr (std::numeric_limits<int>::digits == 31) {
        // Changing either the incoming partial span or the multiplier
        // can cause real signed overflow in the third axis.
        for (const auto shape : {md::dims<4>{65535, 1, 32769, 0},
                                 md::dims<4>{65535, 2, 32770, 0}}) {
            const Src a(Src::mapping_type{shape, strides});
            EXPECT_THROW(static_cast<void>(Dst(a)), std::length_error);
        }
    }
}

TEST(ShapeRange, EmptyStrideConversionPreservesShapeAndStorage) {
    using Src = md::core::mdarray<int, Small, ex::layout_stride>;
    using Dst = md::core::mdarray<int, md::dims<2>, ex::layout_stride>;
    constexpr Src empty{};
    constexpr Dst converted(empty);
    constexpr Dst mapped(empty.mapping());
    static_assert(empty.stride(0) == 0 && empty.stride(1) == 1);
    static_assert(converted.size() == 0 && converted.stride(0) == 1);
    static_assert(mapped.size() == 0 && mapped.stride(0) == 1);

    Src src(empty.mapping(), std::vector<int>{7, 9});
    Dst dst(src, std::allocator<int>{});
    EXPECT_EQ(dst.stride(0), 1u);
    EXPECT_EQ(dst.container(), src.container());
    EXPECT_NE(dst.data(), src.data());
    dst = Dst(src.mapping(), std::vector<int>{1});
    EXPECT_EQ(dst.stride(0), 1u);
    EXPECT_EQ(dst.container().size(), 1u);
    dst = src;
    EXPECT_EQ(dst.stride(0), 1u);
    EXPECT_EQ(dst.container(), src.container());
    EXPECT_NE(dst.data(), src.data());
    const auto *data = src.data();
    dst = std::move(src);
    EXPECT_EQ(dst.stride(0), 1u);
    EXPECT_EQ(dst.stride(1), 1u);
    EXPECT_EQ(dst.data(), data);
    EXPECT_EQ(dst.size(), 0u);

    // An explicit positive stride remains observable, even on an empty axis.
    const Dst keep(Dst::mapping_type{md::dims<2>{0, 2}, std::array{17, 1}});
    EXPECT_EQ(Src(keep).stride(0), 17);
    Dst large(Dst::mapping_type{md::dims<2>{0, 2}, std::array{256, 1}},
              std::vector<int>{1});
    Src target(empty.mapping(), std::vector<int>{3});
    EXPECT_THROW(target = std::move(large), std::length_error);
    EXPECT_EQ(large.container().front(), 1);
    EXPECT_EQ(target.container().front(), 3);
}

TEST(ShapeRange, GeneratedEmptyStrideConversionsKeepPositiveStrides) {
    using E = md::dims<4>;
    using Left = md::core::mdarray<int, E, ex::layout_left>;
    using Right = md::core::mdarray<int, E, ex::layout_right>;
    using Dst =
        md::core::mdarray<int, md::dims<4, std::uint8_t>, ex::layout_stride>;
    md_test::for_cases(0x5e70u, 96, [](auto &rng) {
        const int a = rng.integer(0, 8);
        const int b = rng.integer(0, 8);
        const int c = rng.integer(1, 8);
        const auto check = [](const auto &src, bool left) {
            const Dst dst(src);
            EXPECT_EQ(dst.size(), 0);
            EXPECT_EQ(dst.mapping().required_span_size(), 0);
            int expected = 1;
            for (int i = 0; i < 4; ++i) {
                const int j = left ? i : 3 - i;
                EXPECT_EQ(dst.extent(j), src.extent(j));
                EXPECT_EQ(dst.stride(j), expected);
                expected = src.extent(j) ? expected * src.extent(j) : 1;
            }
        };
        check(Right(a, b, 0, c), false);
        check(Left(c, 0, b, a), true);
    });
    EXPECT_THROW(static_cast<void>(Dst(Right(1, 20, 20, 0))),
                 std::length_error);
    // Each new stride fits, but mdspan's signed prefix sum would overflow.
    using Signed =
        md::core::mdarray<int, md::dims<4, std::int32_t>, ex::layout_stride>;
    EXPECT_THROW(static_cast<void>(Signed(Right(50000, 50000, 0, 1))),
                 std::length_error);
}

TEST(ShapeRange, RejectsIncompatibleLayoutsBeforeMutation) {
    using E = md::dims<2>;
    using Src = md::core::mdarray<int, E, ex::layout_stride>;
    using Right = md::tensor<int, E>;
    using Left = md::core::mdarray<int, E, ex::layout_left>;
    Src src(Src::mapping_type{E{2, 2}, std::array{3, 1}},
            std::vector<int>{1, 2, 99, 3, 4});
    Right dst{{7}, 1, 1};
    EXPECT_THROW(static_cast<void>(Right(src)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(Left(src)), std::invalid_argument);
    EXPECT_THROW(dst = src, std::invalid_argument);
    const auto *data = src.data();
    EXPECT_THROW(dst = std::move(src), std::invalid_argument);
    EXPECT_EQ(src.data(), data);
    ASSERT_EQ(dst.size(), 1u);
    EXPECT_EQ(dst(0, 0), 7);
    const Src dense(Src::mapping_type{E{2, 2}, std::array{1, 2}},
                    std::vector<int>{1, 2, 3, 4});
    EXPECT_EQ(Left(dense)(0, 1), 3);
    EXPECT_THROW(static_cast<void>(Right(dense)), std::invalid_argument);
}

TEST(ShapeRange, ValidatesPaddedStrideEvenOnSingletonAxis) {
    using L = ex::layout_right_padded<md::dyn>;
    using Wide = md::core::mdarray<int, md::dims<2>, L>;
    using Narrow = md::core::mdarray<int, Small, L>;
    Wide src(Wide::mapping_type{md::dims<2>{1, 2}, 300},
             std::vector<int>{1, 2});
    Narrow dst(1, 2);
    dst(0, 1) = 7;
    EXPECT_THROW(static_cast<void>(Narrow(src)), std::length_error);
    EXPECT_THROW(dst = src, std::length_error);
    const auto *data = src.data();
    EXPECT_THROW(dst = std::move(src), std::length_error);
    EXPECT_EQ(src.data(), data);
    EXPECT_EQ(dst.stride(0), 2);
    EXPECT_EQ(dst(0, 1), 7);
    dst = Wide(Wide::mapping_type{md::dims<2>{1, 2}, 255},
               std::vector<int>{1, 2});
    EXPECT_EQ(dst.stride(0), 255);
    EXPECT_EQ(dst(0, 1), 2);
}

TEST(ShapeRange, GeneratedPaddedShapesMatchWideProducts) {
    using E = md::dims<3, std::uint8_t>;
    using Right = md::core::mdarray<int, E, ex::layout_right_padded<8>>;
    using Left = md::core::mdarray<int, E, ex::layout_left_padded<8>>;
    md_test::for_cases(0x29c1u, 160, [](auto &rng) {
        const int outer = rng.integer(0, 10);
        const int middle = rng.integer(0, 9);
        const int inner = rng.integer(0, 40);
        const int pitch = (inner + 7) / 8 * 8;
        const int product = outer * middle * pitch;
        if (middle * pitch > 255 || product > 255) {
            EXPECT_THROW(static_cast<void>(Left(inner, middle, outer)),
                         std::length_error);
        } else {
            const Left x(inner, middle, outer);
            EXPECT_EQ(x.stride(2), middle * pitch);
            EXPECT_EQ(x.size(), outer * middle * inner);
            EXPECT_EQ(x.mapping().required_span_size(),
                      product ? product - pitch + inner : 0);
        }
        if (middle * pitch > 255 || outer * pitch > 255 || product > 255) {
            EXPECT_THROW(static_cast<void>(Right(outer, middle, inner)),
                         std::length_error);
        } else {
            const Right x(outer, middle, inner);
            EXPECT_EQ(x.stride(0), middle * pitch);
            EXPECT_EQ(x.size(), outer * middle * inner);
            EXPECT_EQ(x.mapping().required_span_size(),
                      product ? product - pitch + inner : 0);
        }
    });
}

TEST(ShapeRange, GeneratedStrideConversionsPreserveOffsetsOrFail) {
    using E = md::dims<2>;
    using Src = md::core::mdarray<int, E, ex::layout_stride>;
    using Dst = md::tensor<int, E>;
    md_test::for_cases(0x5e71u, 64, [](auto &rng) {
        const int rows = rng.integer(1, 5);
        const int cols = rng.integer(1, 7);
        const int pitch = cols + rng.integer(0, 2);
        const Src x(Src::mapping_type{E{rows, cols}, std::array{pitch, 1}});
        if (pitch != cols) {
            EXPECT_THROW(static_cast<void>(Dst(x)), std::invalid_argument);
        } else {
            const Dst y(x);
            for (int i = 0; i < rows; ++i) {
                for (int j = 0; j < cols; ++j) {
                    EXPECT_EQ(y.mapping()(i, j), x.mapping()(i, j));
                }
            }
        }
    });
}
} // namespace
