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
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/bitwise/bitwise_and.hpp"
#include "mdtensor/bitwise/bitwise_or.hpp"
#include "mdtensor/bitwise/left_shift.hpp"
#include "mdtensor/logic/allclose.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#include "mdtensor/logic/equal.hpp"
#include "mdtensor/logic/less.hpp"
#include "mdtensor/logic/logical_not.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#include "mdtensor/manipulation/flatten.hpp"
#include "mdtensor/math/absolute.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/math/clip.hpp"
#include "mdtensor/math/divide.hpp"
#include "mdtensor/math/multiply.hpp"
#endif

#include "tests/common/combinations.hpp"

namespace {
namespace md = mdtensor;

TEST(Elementwise, CharacterPromotionPreservesBothOrders) {
    constexpr auto a = md::add(char8_t{255}, std::uint8_t{1});
    constexpr auto b = md::add(std::uint8_t{1}, char8_t{255});
    static_assert(std::same_as<decltype(a), const int>);
    static_assert(std::same_as<decltype(b), const int>);
    static_assert(a == 256 && b == 256);
}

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
    static_assert(
        std::same_as<decltype(md::left_shift(true, true)), std::int8_t>);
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
concept can_tag = requires(T &x) {
    md::noalias(x);
    md::always_copy(x);
};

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

template <class T, class Reference, class Storage> struct Reader {
    using element_type = const T;
    using reference = Reference;
    using data_handle_type = const Storage *;
    using offset_policy = Reader;

    constexpr reference access(data_handle_type p, std::size_t i) const {
        return static_cast<reference>(p[i]);
    }
    constexpr auto offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

template <class T, class Reference, class Storage, std::size_t N>
constexpr auto read_as(const Storage (&data)[N]) {
    using E = md::extents<std::size_t, N>;
    using Layout = md::core::stdex::layout_right;
    using Access = Reader<T, Reference, Storage>;
    using View = md::mdspan<const T, E, Layout, Access>;
    return View(data, typename View::mapping_type{}, Access{});
}

template <md::AliasMode mode> constexpr bool compare_as_declared() {
    // NumPy 2.3.5 compares int64 operands exactly and rounds the float32
    // subtraction before comparing to the explicit float64 tolerance.
    constexpr std::int64_t n = std::int64_t{1} << 60;
    const std::int64_t data[]{n};
    const auto x = read_as<std::int64_t, double>(data);
    const float values[]{-1.f};
    const auto y = read_as<float, double>(values);
    md::tensor<bool, md::extents<std::size_t, 1>> out{{true}};
    const auto dst = md::with_alias_mode<mode>(out);
    static_cast<void>(md::equal(x, n + 1, dst));
    if (out(0) || !md::less(x, n + 1)(0) || md::array_equiv(x, n + 1))
        return false;
    static_cast<void>(md::isclose(y, 0x1p24f, 0., 0x1p24, dst));
    return out(0) && md::allclose(y, 0x1p24f, 0., 0x1p24);
}

TEST(Elementwise, ComparisonsKeepDeclaredDtypeAcrossSnapshots) {
    using A = md::AliasMode;
    static_assert(compare_as_declared<A::AUTO>());
    static_assert(compare_as_declared<A::NO_ALIAS>());
    static_assert(compare_as_declared<A::ALWAYS_COPY>());
    EXPECT_TRUE(compare_as_declared<A::AUTO>());
    EXPECT_TRUE(compare_as_declared<A::NO_ALIAS>());
    EXPECT_TRUE(compare_as_declared<A::ALWAYS_COPY>());
}

// The top-level int64 reference matches the dtype. Only a slice exposes
// double, so ignoring the offset policy would round 2^60 + 1 in comparisons.
template <class T> struct SliceReader {
    using element_type = T;
    using reference = std::int64_t;
    using data_handle_type = const std::int64_t *;
    struct Slice {
        using element_type = T;
        using reference = double;
        using data_handle_type = const std::int64_t *;
        using offset_policy = Slice;
        constexpr Slice(const SliceReader &) {}
        constexpr reference access(data_handle_type p, std::size_t i) const {
            return p[i];
        }
        constexpr auto offset(data_handle_type p, std::size_t i) const {
            return p + i;
        }
    };
    using offset_policy = Slice;
    constexpr reference access(data_handle_type p, std::size_t i) const {
        return p[i];
    }
    constexpr auto offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

TEST(Elementwise, OffsetPolicyKeepsDeclaredDtype) {
    constexpr std::int64_t n = std::int64_t{1} << 60;
    const std::int64_t values[]{n, n};
    using E = md::extents<std::size_t, 2>;
    const md::tensor<std::int64_t, E> y{{n + 1, n + 1}};
    const auto check = [&]<class T>() {
        using V =
            md::mdspan<T, E, md::core::stdex::layout_right, SliceReader<T>>;
        const V x(values, typename V::mapping_type{}, SliceReader<T>{});
        EXPECT_FALSE(md::array_equal(x, y));
        EXPECT_EQ(md::bitwise_or(x, std::int64_t{1})(1), n + 1);

        md::tensor<bool, E> out{};
        md_test::for_each_output(out, [&](auto &&...dst) {
            EXPECT_FALSE(md::equal(x, y, dst...)(0));
            EXPECT_TRUE(md::less(x, y, dst...)(1));
        });

        // The largest int64 rounds up to 2^63 in the sliced double read.
        // Validate only selected reads, before modifying a caller's output.
        const std::int64_t edge[]{n, std::numeric_limits<std::int64_t>::max()};
        const V z(edge, typename V::mapping_type{}, SliceReader<T>{});
        out(0) = out(1) = true;
        EXPECT_THROW((void)md::equal(z, y, md::noalias(out)),
                     std::invalid_argument);
        EXPECT_TRUE(out(0));
        EXPECT_TRUE(out(1));
        const md::tensor<bool, E> mask{{true, false}};
        (void)md::equal(z, y, md::noalias(out), mask);
        EXPECT_FALSE(out(0));
        EXPECT_TRUE(out(1));

        if constexpr (std::is_const_v<T>) {
            md::core::batch(
                [](auto v) {
                    static_assert(std::same_as<decltype(v), double>);
                },
                x);
        }
    };
    check.template operator()<const std::int64_t>();
    check.template operator()<std::int64_t>();
}

TEST(Elementwise, MaskedSnapshotsUseTheSameSlicesAsFullReads) {
    using I = std::int64_t;
    using E = md::extents<std::size_t, 2>;
    using V = md::mdspan<const I, E, md::core::stdex::layout_right,
                         SliceReader<const I>>;
    constexpr I n = I{1} << 60;
    I data[]{n + 1, n + 1};
    const V input(data, V::mapping_type{}, SliceReader<const I>{});
    const md::tensor<bool, E> all{{true, true}};
    const md::tensor<I, E> y{{n + 1, n + 1}};
    md::tensor<bool, E> out{};
    md::tensor<I, E> copied{};
    const auto check = [&](const auto &mask) {
        const auto compare = [&](auto &&dst) {
            // Each slice exposes double, rounding n + 1 to n.
            data[1] = n + 1;
            out(0) = out(1) = true;
            const auto result = md::equal(input, y, dst, mask);
            EXPECT_FALSE(result(0));
            EXPECT_FALSE(result(1));

            data[1] = std::numeric_limits<I>::max();
            out(0) = out(1) = true;
            EXPECT_THROW((void)md::equal(input, y, dst, mask),
                         std::invalid_argument);
            EXPECT_TRUE(out(0));
            EXPECT_TRUE(out(1));
        };
        compare(std::nullopt);
        compare(out);
        compare(md::noalias(out));
        compare(md::always_copy(out));
        const auto copy = [&](auto &&dst) {
            data[1] = n + 1;
            md::copyto(dst, input, mask);
            EXPECT_MD_EQ(copied, n);
            data[1] = std::numeric_limits<I>::max();
            copied(0) = copied(1) = 9;
            EXPECT_THROW(md::copyto(dst, input, mask), std::invalid_argument);
            EXPECT_MD_EQ(copied, 9);
        };
        copy(copied);
        copy(md::noalias(copied));
        copy(md::always_copy(copied));
    };
    check(true);
    check(all);
}

TEST(Elementwise, BroadcastKeepsTheOriginalScalarReader) {
    // A scalar has no slice in its original shape. Expanding it must
    // preserve the low bit just as a snapshot at the original rank does.
    using I = std::int64_t;
    using E = md::extents<std::size_t, 2>;
    using V = md::mdspan<const I, md::extents<std::size_t>,
                         md::core::stdex::layout_right, SliceReader<const I>>;
    constexpr I n = (I{1} << 60) + 1;
    const V scalar(&n, V::mapping_type{}, SliceReader<const I>{});
    const md::tensor<I, E> y{{n, n}};
    md::tensor<bool, E> out{};
    md_test::for_each_output(out, [&](auto &&...dst) {
        out(0) = out(1) = false;
        const auto result = md::equal(scalar, y, dst...);
        EXPECT_TRUE(result(0));
        EXPECT_TRUE(result(1));
    });
}

TEST(Elementwise, ConvertWidenedReadsBeforeUsingOrStaging) {
    volatile double tiny = 0x1p-149;
    const double data[]{tiny};
    const auto x = read_as<float, double>(data);
    md::tensor<float, md::extents<std::size_t, 1>> out{};
    const auto check = [&](auto &&dst) {
        static_cast<void>(md::multiply(x, 0x1p127f, dst));
        EXPECT_EQ(out(0), 0x1p-22f);
    };
    check(out);
    check(md::noalias(out));
    check(md::always_copy(out));

    const double large[]{0x1p63};
    const auto invalid = read_as<std::int64_t, double>(large);
    EXPECT_THROW(static_cast<void>(md::equal(invalid, 0)),
                 std::invalid_argument);
    EXPECT_NO_THROW(
        static_cast<void>(md::equal(invalid, 0, std::nullopt, false)));
#ifdef MDTENSOR_USE_OPENMP
    EXPECT_THROW(static_cast<void>(md::isclose(md::exec::openmp, invalid, 0)),
                 std::invalid_argument);
#endif
}

struct Proxy {
    int value;
    constexpr operator int() const { return value; }
};

TEST(Elementwise, ArithmeticAndComparisonAcceptProxyReaders) {
    const int data[]{1, 2, 3};
    const auto x = read_as<int, Proxy>(data);
    const Row row{{1, 2, 3}};
    EXPECT_MD_EQ(md::add(x, row), (Row{{2, 4, 6}}));
    EXPECT_MD_EQ(md::bitwise_or(x, row), row);
    EXPECT_TRUE(md::array_equal(x, row));
    EXPECT_TRUE(md::allclose(x, row));
    EXPECT_TRUE(md::allclose(row, row, x, x));
}

struct FloatingProxy {
    double value;
    constexpr operator double() const { return value; }
};

TEST(Elementwise, NormalizeSelectedReadsBeforeIntegerNarrowing) {
    const double values[]{3.75, 200.};
    const auto proxy = read_as<std::int8_t, FloatingProxy>(values);
    const auto wide = read_as<std::int8_t, double>(values);
    const auto check = [&](const auto &input) {
        using E = md::extents<std::size_t, 2>;
        md::tensor<int, E> out{{9, 9}};
        EXPECT_THROW(md::copyto(out, input), std::invalid_argument);
        EXPECT_MD_EQ(out, 9);
        EXPECT_THROW(md::copyto(md::noalias(out), input),
                     std::invalid_argument);
        EXPECT_MD_EQ(out, 9);
        EXPECT_THROW(md::noalias(out) = input, std::invalid_argument);
        EXPECT_MD_EQ(out, 9);
        EXPECT_THROW(static_cast<void>(md::add(input, 1, md::noalias(out))),
                     std::invalid_argument);
        EXPECT_MD_EQ(out, 9);
        EXPECT_THROW(static_cast<void>(md::flatten(input)),
                     std::invalid_argument);
        const md::tensor<bool, E> where{{true, false}};
        md::copyto(out, input, where);
        EXPECT_MD_EQ(out, (decltype(out){{3, 9}}));

        using Layout = md::core::stdex::layout_right;
        using Mask = md::mdspan<const int, E, Layout, CountingAccessor>;
        std::size_t reads = 0;
        const int choices[]{1, 0};
        const Mask mask(choices, Layout::mapping<E>{},
                        CountingAccessor{&reads});
        static_cast<void>(md::add(input, 1, md::noalias(out), mask));
        EXPECT_EQ(reads, 2u);
        EXPECT_MD_EQ(out, (decltype(out){{4, 9}}));
    };
    check(proxy);
    check(wide);
}

TEST(Elementwise, VolatileReadsAreNotRepeatable) {
    using E = md::extents<std::size_t, 3>;
    using V = md::mdspan<volatile double, E>;
    static_assert(!md::core::detail::direct_view<V>);
    static_assert(!can_tag<V>);
    volatile double data[]{200.25, 0., -3.5};
    const V input(data, E{});
    md::tensor<std::int8_t, E> out{};
    md::copyto<std::int8_t>(out, input);
    EXPECT_MD_EQ(out, (decltype(out){{-56, 0, -3}}));
    md::noalias(out) = input;
    EXPECT_MD_EQ(out, (decltype(out){{-56, 0, -3}}));
}

TEST(Elementwise, UserCallbackKeepsConstProxyType) {
    const double values[]{3.75};
    const auto proxy = read_as<int, FloatingProxy>(values);
    double observed = 0;
    md::core::batch([&](FloatingProxy p) { observed = p.value; }, proxy);
    EXPECT_EQ(observed, 3.75);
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
    const auto result = md::add(md::exec::accurate.on<mode>(), a, 4);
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
    static_cast<void>(md::add(md::exec::simd, out, 1, out, V(mask.data(), n)));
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
        static_cast<void>(md::add(md::exec::accurate.on<mode>(), rows, 1, out));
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
