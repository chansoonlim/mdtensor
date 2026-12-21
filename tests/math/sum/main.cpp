/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;
using default_int_sum_t =
    std::conditional_t<(sizeof(int) < sizeof(std::intptr_t)), std::intptr_t,
                       int>;

TEST(run_time, 1) {
    using value_t = double;

    const auto a = md::tensor<value_t, md::dims<1>>{{0.5, 1.5}, md::dims<1>{2}};
    const auto b = md::sum(a);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(b)>, value_t>);

    EXPECT_EQ(b, 2);
}

TEST(run_time, 2) {
    using value_t = double;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{0.5, 0.7, 0.2, 1.5}, md::dims<1>{4}};
    const auto b = md::sum<int>(a);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(b)>, int>);

    EXPECT_EQ(b, 1);
}

TEST(run_time, 3) {
    using value_t = int;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{0, 1, 0, 5}, md::dims<1>{4}};
    const auto b = md::sum(a);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, default_int_sum_t>);

    EXPECT_EQ(b, 6);
}

TEST(run_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<2>>{{0, 1, 0, 5}, md::dims<2>{2, 2}};
    const auto b = md::sum(a, md::axes<0>{});

    static_assert(
        std::is_same_v<typename decltype(b)::value_type, default_int_sum_t>);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 6}};
    EXPECT_MD_EQ(b, expected);
}

TEST(run_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<2>>{{0, 1, 0, 5}, md::dims<2>{2, 2}};
    const auto b = md::sum(a, md::axes<1>{});

    static_assert(
        std::is_same_v<typename decltype(b)::value_type, default_int_sum_t>);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 5}};
    EXPECT_MD_EQ(b, expected);
}

TEST(run_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<2>>{
        {0, 1, std::numeric_limits<value_t>::quiet_NaN(), 5},
        md::dims<2>{2, 2}};
    const auto b =
        md::sum(a, md::axes<1>{}, std::nullopt, 0,
                md::tensor<bool, md::dims<1>>{{false, true}, md::dims<1>{2}});

    static_assert(std::is_same_v<typename decltype(b)::value_type, value_t>);

    const md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 5}};
    EXPECT_MD_EQ(b, expected);
}

TEST(run_time, 7) {
    using value_t = std::int8_t;

    const auto a = md::ones<value_t>(128);
    const auto b = md::sum(a);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, std::intptr_t>);

    EXPECT_EQ(b, 128);
    EXPECT_EQ(md::sum<value_t>(a), -128);
}

TEST(run_time, 8) {
    using value_t = int;

    const auto a = md::tensor<value_t, md::dims<1>>{{10}, md::dims<1>{1}};
    const auto b = md::sum(a, 5);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, default_int_sum_t>);

    EXPECT_EQ(b, 15);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{0.5, 1.5}};
    constexpr auto b = md::sum(a);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(b)>, value_t>);

    static_assert(b == 2);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 4>>{{0.5, 0.7, 0.2, 1.5}};
    constexpr auto b = md::sum<int>(a);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(b)>, int>);

    static_assert(b == 1);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 4>>{{0, 1, 0, 5}};
    constexpr auto b = md::sum(a);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, default_int_sum_t>);

    static_assert(b == 6);
}

TEST(compile_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{0, 1, 0, 5}};
    constexpr auto b = md::sum(a, md::axes<0>{});

    static_assert(
        std::is_same_v<typename decltype(b)::value_type, default_int_sum_t>);

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{0, 6}};
    STATIC_ASSERT_MD_EQ(b, expected);
}

TEST(compile_time, 5) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2, 2>>{{0, 1, 0, 5}};
    constexpr auto b = md::sum(a, md::axes<1>{});

    static_assert(
        std::is_same_v<typename decltype(b)::value_type, default_int_sum_t>);

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 5}};
    STATIC_ASSERT_MD_EQ(b, expected);
}

TEST(compile_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2, 2>>{
        {0, 1, std::numeric_limits<value_t>::quiet_NaN(), 5}};
    constexpr auto b =
        md::sum(a, md::axes<1>{}, std::nullopt, 0,
                md::tensor<bool, md::extents<index_t, 2>>{{false, true}});

    static_assert(std::is_same_v<typename decltype(b)::value_type, value_t>);

    constexpr md::tensor<value_t, md::extents<index_t, 2>> expected{{1, 5}};
    STATIC_ASSERT_MD_EQ(b, expected);
}

TEST(compile_time, 7) {
    using value_t = std::int8_t;
    using index_t = std::size_t;

    constexpr auto a = md::ones<value_t>(md::extents<index_t, 128>{});
    constexpr auto b = md::sum(a);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, std::intptr_t>);

    static_assert(b == 128);
    static_assert(md::sum<value_t>(a) == -128);
}

TEST(compile_time, 8) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 1>>{{10}};
    constexpr auto b = md::sum(a, 5);

    static_assert(
        std::is_same_v<std::remove_cvref_t<decltype(b)>, default_int_sum_t>);

    static_assert(b == 15);
}

namespace {
template <typename T, std::size_t... shape>
using Fixed = md::tensor<T, md::extents<std::size_t, shape...>>;

constexpr auto last = md::axes<-1>{};

template <typename Dtype, typename Input, typename Output>
concept CanSumInto = requires(const Input &x, Output &&out) {
    md::sum<Dtype>(x, last, std::forward<Output>(out));
};

TEST(SumAxes, DistinguishesAxesFromInitial) {
    static_assert(std::is_same_v<md::axes<>, std::integer_sequence<int>>);
    static_assert(
        std::is_same_v<md::axes<0, -1>, std::integer_sequence<int, 0, -1>>);

    constexpr Fixed<std::int32_t, 2, 3> x{{1, 2, 3, 4, 5, 6}};
    static_assert(md::sum(x, 1) == 22);
    static_assert(md::sum(x, md::axes<>{}) == md::sum(x));
    constexpr auto rows = md::sum(x, md::axes<1>{});
    static_assert(rows(0) == 6 && rows(1) == 15);
    STATIC_ASSERT_MD_EQ(rows, md::sum(x, md::axes<-1>{}));

    // Preserve standard sequences with index types other than int.
    STATIC_ASSERT_MD_EQ(rows, md::sum(x, std::index_sequence<1>{}));
    STATIC_ASSERT_MD_EQ(rows, md::sum(x, std::integer_sequence<long, -1>{}));
}

TEST(SumAxes, MixedAxesKeepStaticShape) {
    // NumPy 2.3.5, np.sum(x, axis=(0, -1), keepdims=True), x.dtype=int32.
    constexpr Fixed<std::int32_t, 2, 2, 2> x{{1, 2, 3, 4, 5, 6, 7, 8}};
    constexpr auto y = md::sum<void, true>(x, md::axes<0, -1>{});
    static_assert(std::is_same_v<typename decltype(y)::extents_type,
                                 md::extents<std::size_t, 1, 2, 1>>);
    static_assert(y(0, 0, 0) == 14 && y(0, 1, 0) == 22);

    const md::tensor<std::int32_t, md::dims<3>> dynamic{
        {1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2};
    const auto result = md::sum<void, true>(dynamic, md::axes<-1, 0>{});
    EXPECT_MD_EQ(result, y);
}

TEST(SumDtype, OutputMustAcceptTheAccumulator) {
    using Bytes = Fixed<std::int8_t, 3>;
    using Flags = Fixed<bool, 3>;
    using Narrow = decltype(md::noalias(std::declval<std::int8_t &>()));
    static_assert(!CanSumInto<void, Bytes, std::int8_t &>);
    static_assert(!CanSumInto<void, Bytes, Narrow>);
    static_assert(CanSumInto<void, Bytes, std::intptr_t &>);
    static_assert(CanSumInto<std::int8_t, Bytes, std::int8_t &>);
    static_assert(CanSumInto<std::int8_t, Bytes, Narrow>);
    static_assert(CanSumInto<std::intptr_t, Bytes, std::intptr_t &>);
    static_assert(!CanSumInto<std::intptr_t, Bytes, std::int8_t &>);
    static_assert(!CanSumInto<std::intptr_t, Bytes, Narrow>);
    static_assert(!CanSumInto<void, Bytes, const std::int8_t &>);
    static_assert(!CanSumInto<void, Bytes, std::int8_t>);
    static_assert(CanSumInto<void, Flags, std::intptr_t &>);
    static_assert(!CanSumInto<void, Flags, bool &>);
    static_assert(CanSumInto<bool, Flags, bool &>);
}

TEST(SumDtype, DefaultNeverNarrowsAnInteger) {
    static_assert(
        std::is_same_v<decltype(md::sum(std::intptr_t{1})), std::intptr_t>);
    static_assert(
        std::is_same_v<decltype(md::sum(std::uintptr_t{1})), std::uintptr_t>);
    static_assert(
        std::is_same_v<decltype(md::sum(std::int64_t{1})), std::int64_t>);
    static_assert(
        std::is_same_v<decltype(md::sum(std::uint64_t{1})), std::uint64_t>);
    constexpr Fixed<std::uint16_t, 2> x{{65535, 1}};
    static_assert(md::sum(x) == 65536);
    static_assert(md::sum<std::uint16_t>(x) == 0);
}

TEST(SumDtype, WideByDefaultAndNarrowOnRequest) {
    // NumPy 2.3.5, axis=-1, initial=5, where=[True, False, True].
    // Signed int8 and unsigned uint8 widen independently. An explicit
    // accumulator reproduces NumPy's dtype=x.dtype behavior.
    constexpr Fixed<bool, 3> mask{{true, false, true}};
    constexpr Fixed<std::int8_t, 2, 3> x{{120, 99, 5, 110, 88, 18}};
    constexpr auto narrow =
        md::sum<std::int8_t>(x, last, std::nullopt, 5, mask);
    constexpr auto wide = md::sum(x, last, std::nullopt, 5, mask);
    static_assert(
        std::is_same_v<typename decltype(narrow)::value_type, std::int8_t>);
    static_assert(
        std::is_same_v<typename decltype(wide)::value_type, std::intptr_t>);
    STATIC_ASSERT_MD_EQ(narrow, (Fixed<std::int8_t, 2>{{-126, -123}}));
    STATIC_ASSERT_MD_EQ(wide, (Fixed<std::intptr_t, 2>{{130, 133}}));

    const md::tensor<std::uint8_t, md::dims<2>> y{
        {250, 99, 5, 247, 88, 18}, 2, 3};
    const auto bytes = md::sum<std::uint8_t>(y, last, std::nullopt, 5, mask);
    const auto counts = md::sum(y, last, std::nullopt, 5, mask);
    static_assert(
        std::is_same_v<typename decltype(bytes)::value_type, std::uint8_t>);
    static_assert(
        std::is_same_v<typename decltype(counts)::value_type, std::uintptr_t>);
    EXPECT_MD_EQ(bytes, (Fixed<std::uint8_t, 2>{{4, 14}}));
    EXPECT_MD_EQ(counts, (Fixed<std::uintptr_t, 2>{{260, 270}}));

    Fixed<std::uintptr_t, 2> out{};
    const auto view = md::sum(y, last, md::noalias(out), 5, mask);
    EXPECT_EQ(view.data_handle(), out.data());
    EXPECT_MD_EQ(out, counts);
    static_cast<void>(md::sum<std::uint8_t>(y, last, out, 5, mask));
    EXPECT_MD_EQ(out, bytes);
}

TEST(SumDtype, FloatingOutputConvertsOnlyCompletedIntegerSums) {
    // 2^53 + 1 rounds in double, even though the final sums are exact.
    constexpr auto n = std::int64_t{1} << 53;
    constexpr Fixed<std::int64_t, 2, 3> x{{n, 1, -n, -n, -1, n}};
    constexpr auto expected = md::sum(x, last);
    static_assert(expected(0) == 1 && expected(1) == -1);
    Fixed<double, 2> out{};
    static_cast<void>(md::sum(x, last, out));
    EXPECT_MD_EQ(out, expected);

    constexpr auto scalar = [=] {
        double value = 0.;
        static_cast<void>(
            md::sum(Fixed<std::int64_t, 3>{{n, 1, -n}}, last, value));
        return value;
    }();
    static_assert(scalar == 1.);
}

#ifdef MDTENSOR_USE_OPENMP
constexpr auto row_policy = md::exec::openmp;
#else
constexpr auto row_policy = md::exec::accurate;
#endif

TEST(SumRows, BooleanCountsAndExplicitBooleanDtype) {
    constexpr Fixed<bool, 2, 3> x{{true, true, true, false, true, false}};
    constexpr Fixed<bool, 3> mask{{true, false, true}};
    constexpr auto counts =
        md::sum<void, true>(row_policy, x, last, std::nullopt, 1, mask);
    static_assert(
        std::is_same_v<typename decltype(counts)::value_type, std::intptr_t>);
    STATIC_ASSERT_MD_EQ(counts, (Fixed<std::intptr_t, 2, 1>{{3, 1}}));
    constexpr auto flags = md::sum<bool>(x, last, std::nullopt, false, mask);
    STATIC_ASSERT_MD_EQ(flags, (Fixed<bool, 2>{{true, false}}));
}

TEST(SumRows, StagesOverlappingInputMaskAndBroadcastInitial) {
    // Output aliases a later row, which also supplies the column mask.
    // The initial is broadcast from the first output element.
    Fixed<int, 3, 3> x{{1, 4, 2, 3, 7, 5, 2, 0, 1}};
    auto out = md::submdspan(x, 2, md::full_extent);
    auto initial = md::submdspan(out, md::slice<0, 1>{});
    static_cast<void>(md::sum<int>(row_policy, x, last, out, initial, out));
    EXPECT_MD_EQ(out, (Fixed<int, 3>{{5, 10, 5}}));
}

TEST(SumRows, FloatingBatchesPreserveSlices) {
    constexpr Fixed<float, 1, 2, 2, 2> a{{1, 2, 3, 4, 5, 6, 7, 8}};
    constexpr auto sums = md::sum<float, true>(row_policy, a, md::axes<1, 3>{});
    STATIC_ASSERT_MD_EQ(sums, (Fixed<float, 1, 1, 2, 1>{{14, 22}}));

    // The final row supplies a broadcast mask and a seed. Its first eight
    // elements also receive the outputs. Keep the native pairwise order
    // across cancellation and the 128-element block boundary.
    auto x = md::ones<float>(md::dims<3>{1, 8, 257});
    for (int i = 0; i < 7; ++i) {
        x(0, i, 8) = 1e20f;
        x(0, i, 9) = -1e20f;
        x(0, i, 10) = static_cast<float>(i);
    }
    x(0, 7, 7) = 0;
    x(0, 7, 139) = 0;
    auto out = md::submdspan(x, md::full_extent, 7, md::slice<0, 8>{});
    const auto mask = md::submdspan(x, 0, 7, md::full_extent);
    const auto seed = md::submdspan(mask, md::slice<0, 1>{});
    const auto ref =
        md::sum<float>(md::exec::native, x, last, std::nullopt, seed, mask);
    static_cast<void>(md::sum<float>(row_policy, x, last, out, seed, mask));
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(out(0, i), ref(0, i));
}

TEST(SumRows, StridedInputAndEmptyReduction) {
    Fixed<int, 2, 4> x{{-1, 99, 2, 99, 3, 99, 4, 99}};
    using View = md::mdspan<int, md::extents<std::size_t, 2, 2>,
                            md::core::stdex::layout_stride>;
    View pairs(x.data(), View::mapping_type{{}, std::array{4, 2}});
    EXPECT_MD_EQ(md::sum(pairs, last), (Fixed<default_int_sum_t, 2>{{1, 7}}));
    View padded(x.data(), View::mapping_type{{}, std::array{4, 1}});
    EXPECT_MD_EQ(md::sum(padded, last),
                 (Fixed<default_int_sum_t, 2>{{98, 102}}));

    const Fixed<int, 2> seeds{{-3, 8}};
    const auto empty = md::ones<int>(md::dims<2>{2, 0});
    EXPECT_MD_EQ(md::sum(empty, last, std::nullopt, seeds), seeds);
#ifdef MDTENSOR_USE_OPENMP
    // Reducing an empty axis still initializes every existing output.
    const auto fill =
        md::sum<int>(md::exec::openmp, empty, last, std::nullopt, 7);
    EXPECT_EQ(fill(0), 7);
    EXPECT_EQ(fill(1), 7);
    const auto none = md::ones<int>(md::dims<2>{0, 4});
    const auto empty_rows =
        md::sum<int>(md::exec::openmp, none, last, std::nullopt, 7);
    EXPECT_EQ(empty_rows.size(), 0u);
#endif
    EXPECT_MD_EQ(md::sum(pairs, last, std::nullopt, seeds, false), seeds);
}

TEST(SumRows, DensePoliciesCoverEveryVectorTail) {
    // The signed dyadic terms and all partial sums are exactly representable
    // in both dtypes. Check every tail at and around recursive split points.
    const auto check = []<typename T>() {
        for (int base : {0, 127, 255, 1023, 2047}) {
            for (int n = base; n <= base + 32; ++n) {
                SCOPED_TRACE(n);
                auto x = md::ones<T>(md::dims<1>{n});
                int units = 0;
                for (int i = 0; i < n; ++i) {
                    const int term = (17 * i + 1) % 64 - 31;
                    x(i) = T(term) / T(32);
                    units += term;
                }
                const T expected = T(units) / T(32);
                EXPECT_EQ(md::sum(md::exec::accurate, x), expected);
                EXPECT_EQ(md::sum(md::exec::balanced, x), expected);
                EXPECT_EQ(md::sum(md::exec::fast, x), expected);
            }
        }
    };
    check.template operator()<float>();
    check.template operator()<double>();
}

TEST(SumRows, CancellationDependsOnTheReductionTree) {
    // A pair of equal and opposite powers of two leaves a unit residual.
    // In a 16-lane leaf the unit is rounded away before cancellation.
    // Keep both trees within the scale-aware budget, without requiring a
    // runtime implementation to lose the unit if it can recover it.
    const auto check = []<class T>() {
        constexpr T scale =
            T(std::uint64_t{1} << std::numeric_limits<T>::digits);
        constexpr auto make = [](T h) {
            Fixed<T, 129> x{};
            x(0) = h;
            x(8) = -h;
            x(16) = T{1};
            return x;
        };
        static_assert(md::sum(make(scale)) == T{1});
        volatile T input = scale;
        const auto x = make(input);
        EXPECT_EQ(md::sum(md::exec::accurate, x), T{1});
        EXPECT_EQ(md::sum(x, std::nullopt, true), T{1});
        EXPECT_EQ(md::sum(x, T{}), T{1});
        const T value = md::sum(x);
        EXPECT_EQ(value, md::sum(md::exec::balanced, x));
        for (const T y : {value, md::sum(md::exec::fast, x)})
            EXPECT_TRUE(y == T{} || y == T{1}) << y;
        if constexpr (std::is_same_v<T, float>) {
            EXPECT_EQ(md::sum<double>(x), 1.);
        }
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

TEST(SumRows, DensePolicyErrorBudgetAndOverflowRetry) {
    // Each input is the same representable value, so n * double(x) is an
    // independent exact reference for all of these binary32 samples.
    const auto check = [](auto execution, double budget) {
        for (int n : {127, 128, 129, 255, 256, 257, 1023, 1024, 1025, 4096}) {
            SCOPED_TRACE(n);
            auto x = md::ones<float>(md::dims<2>{2, n});
            for (int i = 0; i < n; ++i) {
                x(0, i) = .1f;
                x(1, i) = i % 2 == 0 ? .1f : -.1f;
            }
            const double scale = n * double(.1f);
            const auto y = md::sum(execution, x, last);
            const double tol =
                scale * budget * std::numeric_limits<float>::epsilon();
            EXPECT_NEAR(y(0), scale, tol);
            EXPECT_NEAR(y(1), n % 2 * double(.1f), tol);
            Fixed<float, 2> out{};
            static_cast<void>(
                md::sum(execution, x, last, md::always_copy(out)));
            EXPECT_MD_EQ(y, out);
        }

        // A longer leaf adds the two maxima in the same lane before
        // cancellation. Independent 128-element blocks each sum to zero.
        Fixed<float, 256> edge{};
        edge(0) = edge(128) = std::numeric_limits<float>::max();
        edge(1) = edge(129) = -edge(0);
        EXPECT_EQ(md::sum(execution, edge), 0.f);
        edge(1) = edge(129) = 0;
        EXPECT_EQ(md::sum(execution, edge),
                  std::numeric_limits<float>::infinity());
    };
    md_test::for_each_denormal_mode([&] {
        check(md::exec::accurate, 20.);
        check(md::exec::balanced, 20.);
        check(md::exec::fast, 32.);
    });
}

TEST(SumRows, BackendsPreserveModularArithmetic) {
    // Enough work for AUTO on a four-worker OpenMP build. The first
    // addition wraps at INT32_MAX, including when the output is wider.
    constexpr auto hi = std::numeric_limits<std::int32_t>::max();
    constexpr auto lo = std::numeric_limits<std::int32_t>::min();
    constexpr std::size_t rows = 512, cols = 257;
    auto values = md::ones<std::int32_t>(md::dims<2>{rows, cols});
    for (std::size_t i = 0; i < rows; ++i) {
        values(i, 0) += static_cast<std::int32_t>(i);
    }
    const auto check = [&]<md::Backend backend>() {
        auto out = md::ones<std::int64_t>(md::dims<1>{rows});
        static_cast<void>(md::sum<std::int32_t>(
            md::exec::accurate.on<backend>(), values, last, out, hi));
        for (std::size_t i = 0; i < rows; ++i) {
            EXPECT_EQ(out(i), lo + static_cast<std::int32_t>(cols + i - 1));
        }
    };
    check.template operator()<md::Backend::NATIVE>();
    check.template operator()<md::Backend::SIMD>();
    check.template operator()<md::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
#endif
}
} // namespace

TEST(SumRows, SkipLeadingSingletonsBeforeSplitting) {
    using Shape = md::extents<std::size_t, 1, 1, md::core::dyn, 256>;
    auto src = md::ones<int>(Shape{512});
    for (int i = 0; i < 512; ++i)
        src(0, 0, i, 0) = i;
    const auto check = [&]<md::Backend backend>() {
        const auto sums = md::sum<void, true>(md::exec::accurate.on<backend>(),
                                              src, md::axes<-1>{});
        static_assert(decltype(sums)::static_extent(0) == 1);
        static_assert(decltype(sums)::static_extent(3) == 1);
        for (int i = 0; i < 512; ++i) {
            EXPECT_EQ(sums(0, 0, i, 0), 255 + i);
        }
    };
    check.template operator()<md::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
    const auto in = md::core::to_mdspan(src);
    EXPECT_EQ((md::detail::parallel_sum_rows<md::Backend::AUTO, 3>(in)),
              !omp_in_parallel() && omp_get_max_threads() > 1 &&
                  omp_get_max_threads() <= 4);
    const auto one = md::ones<int>(md::dims<3>{1, 1, 256});
    EXPECT_FALSE((md::detail::parallel_sum_rows<md::Backend::OPENMP, 2>(
        md::core::to_mdspan(one))));
#endif
}

TEST(SumRows, ShortPrefixKeepsBroadcastSeedsAndMasks) {
    using Shape = md::extents<std::size_t, 2, 4, md::core::dyn, 256>;
    auto src = md::ones<int>(Shape{64});
    auto where = md::ones<bool>(md::extents<std::size_t, 256>{});
    where(1) = false;
    auto seed = md::ones<int>(md::extents<std::size_t, 64>{});
    for (int k = 0; k < 64; ++k)
        seed(k) = k;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 4; ++j)
            src(i, j, 63, 0) += 4 * i + j;
    }
    const auto check = [&]<md::Backend backend>() {
        const auto out = md::sum(md::exec::accurate.on<backend>(), src,
                                 md::axes<-1>{}, std::nullopt, seed, where);
        static_assert(decltype(out)::static_extent(1) == 4);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 4; ++j) {
                EXPECT_EQ(out(i, j, 0), 255);
                EXPECT_EQ(out(i, j, 63), 255 + 63 + 4 * i + j);
            }
        }
    };
    check.template operator()<md::Backend::AUTO>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::Backend::OPENMP>();
    const auto workers = omp_get_max_threads();
    const auto eligible = [&](const auto &input) {
        return md::detail::parallel_sum_rows<md::Backend::AUTO, 3>(
            md::core::to_mdspan(input));
    };
    // Small sums can still use the original first axis with two workers.
    EXPECT_EQ(eligible(src), !omp_in_parallel() && workers == 2);
    EXPECT_EQ(eligible(md::ones<int>(Shape{511})),
              !omp_in_parallel() && workers == 2);
    EXPECT_EQ(eligible(md::ones<int>(Shape{512})),
              !omp_in_parallel() && workers > 1 && workers <= 32);
#endif
}

namespace {
struct CountingMask {
    using element_type = const bool;
    using data_handle_type = const bool *;
    using reference = bool;
    using offset_policy = CountingMask;
    int *reads;

    bool access(const bool *p, std::size_t i) const {
        ++*reads;
        return p[i];
    }
    auto offset(const bool *p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(SumRows, ReadRunTerminatorOnce) {
    using E = md::extents<std::size_t, 5>;
    using Mask =
        md::mdspan<const bool, E, md::core::stdex::layout_right, CountingMask>;
    const bool use[]{true, false, true, false, true};
    int reads = 0;
    const Mask mask(use, Mask::mapping_type(E{}), CountingMask{&reads});
    const md::tensor<float, E> x{{1, 2, 3, 4, 5}};
    EXPECT_EQ(md::sum(x, 0.f, mask), 9.f);
    EXPECT_EQ(reads, 5);
}

TEST(SumRows, ShortStaticRunsRespectAllSelections) {
    using E = md::extents<std::size_t, 7>;
    const md::tensor<float, E> values{{1, 2, 4, 8, 16, 32, 64}};
    md::tensor<bool, E> select{};
    for (unsigned mask = 0; mask < 128; ++mask) {
        for (unsigned i = 0; i < 7; ++i)
            select(i) = (mask >> i) & 1u;
        EXPECT_EQ(md::sum(values, -3.f, select), static_cast<float>(mask) - 3);
    }
}

TEST(SumAxes, CheckEveryOutputOfPaddedMaskedSlices) {
    // NumPy 2.3.5, float32. Gaps separate the rows and outer planes.
    // np.sum(x, axis=axes, where=mask) with mask = (arange(51) % 5 != 0)
    // reshaped to (1,3,1,17). Cancellation makes slice order observable.
    using E = md::extents<std::size_t, 2, 3, 4, 17>;
    using V = md::mdspan<const float, E, md::core::stdex::layout_stride>;
    const V::mapping_type map(E{}, std::array<std::size_t, 4>{229, 76, 19, 1});
    std::array<float, 457> data{};
    constexpr float values[]{0x1p24f, 1, 1, -0x1p24f, -1, 3, 0};
    for (std::size_t i = 0; i < data.size(); ++i)
        data[i] = values[i % 7];
    const V x(data.data(), map);
    md::tensor<bool, md::extents<std::size_t, 1, 3, 1, 17>> mask{};
    for (std::size_t i = 0; i < mask.size(); ++i)
        mask.data()[i] = i % 5 != 0;
    const auto verify = [&](auto axes, const auto &expected) {
        const auto y = md::sum(x, axes, std::nullopt, std::nullopt, mask);
        static_assert(decltype(y)::rank() == 1);
        ASSERT_EQ(y.size(), expected.size());
        for (std::size_t i = 0; i < y.size(); ++i)
            EXPECT_EQ(y(i), expected[i]) << i;
    };
    verify(md::axes<0, 2, 3>{},
           std::array{50331700.f, 83886112.f, -50331612.f});
    verify(md::axes<1, 2, 3>{}, std::array{33554488.f, 50331724.f});
    verify(md::axes<0, 1, 3>{},
           std::array{16777256.f, -16777184.f, 16777248.f, 67108896.f});
}
