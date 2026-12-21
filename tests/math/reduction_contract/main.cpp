/**
 * @file
 * @brief Reduction contracts shared by sum, extrema and logical reductions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"
#include "tests/common/property.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/full.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;
template <typename T, std::size_t... D>
using Fixed = md::tensor<T, md::extents<std::size_t, D...>>;
constexpr auto last = md::axes<-1>{};

template <typename T>
concept accepts_scalar_axis = requires(T x) { md::sum(x, md::axes<4>{}); } ||
                              requires(T x) { md::max(x, md::axes<4>{}); } ||
                              requires(T x) { md::nanmin(x, md::axes<4>{}); } ||
                              requires(T x) { md::all(x, md::axes<4>{}); };

template <typename T>
concept accepts_extreme_out =
    requires(Fixed<double, 2> x, T &o) { md::max(x, last, o); } ||
    requires(Fixed<double, 2> x, T &o) { md::min(x, last, o); } ||
    requires(Fixed<double, 2> x, T &o) { md::nanmax(x, last, o); } ||
    requires(Fixed<double, 2> x, T &o) { md::nanmin(x, last, o); };

template <typename T>
concept accepts_logical_out = requires(Fixed<int, 2> x, T &o) {
    md::all(x, last, o);
} || requires(Fixed<int, 2> x, T &o) { md::any(x, last, o); };

using Matrix = Fixed<double, 2, 3>;

// Each call must reject an impossible shape independently. Using a single
// requires block here would stop probing after the first rejection.
template <class Axis, class Out = std::nullopt_t, bool Keep = false>
concept accepts_any_reduction =
    requires(Matrix x, Out &o) { md::sum<void, Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::min<void, Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::max<void, Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::nanmin<void, Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::nanmax<void, Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::all<Keep>(x, Axis{}, o); } ||
    requires(Matrix x, Out &o) { md::any<Keep>(x, Axis{}, o); };

template <class T>
concept accepts_bad_operand =
    requires(Matrix x, T &y) { md::sum(x, last, md::noalias(y)); } ||
    requires(Matrix x, T &y) { md::sum(x, last, std::nullopt, y); } ||
    requires(Matrix x, T &y) { md::min(x, last, std::nullopt, 1., y); } ||
    requires(Matrix x, T &y) { md::max(x, y); } ||
    requires(Matrix x, T &y) { md::all(x, y); };

TEST(ReductionContract, StaticAxesAndShapesMatchOverloadResolution) {
    using Row = Fixed<double, 2>;
    using Keep = Fixed<double, 2, 1>;
    static_assert(!accepts_any_reduction<md::axes<2>>);
    static_assert(!accepts_any_reduction<md::axes<-3>>);
    static_assert(!accepts_any_reduction<md::axes<-1, 1>>);
    static_assert(!accepts_any_reduction<md::axes<0, 1, 0>>);
    static_assert(!accepts_any_reduction<
                  std::integer_sequence<int, std::numeric_limits<int>::min()>>);
    static_assert(!accepts_any_reduction<
                  std::index_sequence<std::numeric_limits<std::size_t>::max()>>);
    static_assert(!accepts_any_reduction<md::axes<-1>, Fixed<double, 3>>);
    static_assert(!accepts_any_reduction<md::axes<-1>, Keep>);
    static_assert(!accepts_any_reduction<md::axes<-1>, Row, true>);
    static_assert(!accepts_any_reduction<md::axes<-1>, Matrix, true>);
    static_assert(!accepts_any_reduction<md::axes<>, Keep, true>);
    static_assert(!accepts_bad_operand<Fixed<double, 4>>);

    constexpr Matrix x{{1., 2., 3., 4., 5., 6.}};
    static_assert(md::sum(x, 1) == 22.);
    static_assert(md::sum(md::exec::fast, x, 1) == 22.);
    static_assert(md::sum(md::exec::balanced, x, last)(1) == 15.);
    static_assert(md::sum(x, std::index_sequence<1>{})(1) == 15.);
    static_assert(md::sum(x, std::integer_sequence<short, -2, 1>{}) == 21.);
    static_assert([](const Matrix &m) {
        Keep out{};
        return md::sum<void, true>(m, last, md::always_copy(out))(0, 0) == 6.;
    }(x));

    // An unknown dimension admits both shapes until the actual call.
    const md::tensor<double, md::dims<2>> dynamic(md::dims<2>{2, 3});
    Row out{};
    EXPECT_EQ(md::sum(dynamic, last, out).size(), 2u);
    Fixed<double, 3> wrong{{1., 2., 3.}};
    EXPECT_THROW(static_cast<void>(md::sum(dynamic, last, wrong)),
                 std::invalid_argument);
    EXPECT_EQ(wrong(0), 1.);
}

TEST(ReductionContract, RejectsInvalidAxisAndStorage) {
    static_assert(!accepts_scalar_axis<int>);
    static_assert(!accepts_scalar_axis<md::mdspan<int, md::dims<0>>>);
    static_assert(md::max(3, md::axes<>{}) == 3);
    static_assert(!accepts_extreme_out<float>);
    static_assert(!accepts_extreme_out<const double>);
    static_assert(accepts_extreme_out<double>);
    static_assert(!accepts_logical_out<const bool>);
    static_assert(accepts_logical_out<bool>);
}

template <typename T> constexpr bool exact_comparison() {
    constexpr auto max = std::numeric_limits<T>::max();
    constexpr Fixed<T, 2, 2> x{{max, 0, 0, max}};
    constexpr Fixed<bool, 2> mask{{true, true}};
    Fixed<double, 2> out{};
    static_cast<void>(md::max(x, last, out));
    const auto rounded = static_cast<double>(max);
    if (out(0) != rounded || out(1) != rounded)
        return false;
    static_cast<void>(md::nanmin(x, last, out));
    if (out(0) != 0 || out(1) != 0)
        return false;
    static_cast<void>(md::nanmax(x, last, md::noalias(out), T{1}, mask));
    if (out(0) != rounded || out(1) != rounded)
        return false;
    static_cast<void>(md::min(x, last, md::always_copy(out), max, mask));
    return out(0) == 0 && out(1) == 0;
}

TEST(ReductionContract, IntegerExtremaRoundOnlyOnce) {
    static_assert(exact_comparison<std::int64_t>());
    static_assert(exact_comparison<std::uint64_t>());
    EXPECT_TRUE(exact_comparison<std::int64_t>());
    EXPECT_TRUE(exact_comparison<std::uint64_t>());

    // The final conversion must wait until unread inputs have been consumed.
    Fixed<double, 2, 2> x{{0x1p62, 1., 2., 3.}};
    auto out = md::submdspan(x, 1, md::full_extent);
    static_cast<void>(md::max<std::int64_t>(x, last, out, 0.));
    EXPECT_EQ(out(0), 0x1p62);
    EXPECT_EQ(out(1), 3.);
}

TEST(ReductionContract, BooleanInitialUsesStoredTruth) {
    // NumPy 2.3.5 treats every nonzero seed (including NaN) as true.
    // Check both signs of zero and subnormal values even in flush modes.
    using L = std::numeric_limits<double>;
    constexpr Fixed<double, 7> seeds{{0., -0., L::denorm_min(), -L::denorm_min(),
                                      L::infinity(), -L::infinity(),
                                      L::quiet_NaN()}};
    constexpr Fixed<double, 1> zero{{0.}};
    constexpr Fixed<bool, 1> flags{{false}};
    constexpr Fixed<bool, 7, 1> rows{};
    constexpr auto masked = md::sum<bool>(rows, last, std::nullopt, seeds, false);
    static_assert(!masked(1) && masked(2) && masked(6));
    const auto empty = md::full<bool>(md::dims<2>{7, 0}, false);
    const auto sums = md::sum<bool>(empty, last, std::nullopt, seeds);
    const auto minima = md::nanmin(empty, last, std::nullopt, seeds);
    Fixed<bool, 7> out{};
    static_cast<void>(md::max(rows, last, md::always_copy(out), seeds, false));
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        SCOPED_TRACE(i);
        const bool expected = i > 1;
        const volatile double stored = seeds(i);
        const double seed = stored;
        EXPECT_EQ(md::sum<bool>(zero, seed), expected);
        EXPECT_EQ(md::max(flags, seed), expected);
        EXPECT_EQ(md::min(flags, seed, false), expected);
        EXPECT_EQ(md::nanmax(flags, seed), expected);
        EXPECT_EQ(out(i), expected);
        EXPECT_EQ(masked(i), expected);
        EXPECT_EQ(sums(i), expected);
        EXPECT_EQ(minima(i), expected);
    }
}

TEST(ReductionContract, ChecksSeedsAndSelectedInputBeforeWriting) {
    using limits = std::numeric_limits<double>;
    const Fixed<int, 2, 2> x{{1, 2, 3, 4}};
    const Fixed<double, 2> seeds{{2., limits::infinity()}};
    Fixed<int, 2> out{{7, 8}};
    EXPECT_THROW(static_cast<void>(md::min(x, last, out, seeds)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::max(x, last, out, limits::quiet_NaN())),
                 std::invalid_argument);
    EXPECT_THROW(
        static_cast<void>(md::nanmin(x, last, out, -limits::infinity())),
        std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::nanmax(x, last, out, 0x1p31)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::sum<int>(x, last, out, seeds)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, (Fixed<int, 2>{{7, 8}}));

    constexpr Fixed<double, 2> y{{3.5, limits::infinity()}};
    constexpr Fixed<bool, 2> mask{{true, false}};
    static_assert(md::sum<int>(y, 1.5, mask) == 4);
    static_assert(md::min<int>(y, 8.5, mask) == 3);
    EXPECT_THROW(static_cast<void>(md::sum<int>(y)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::nanmin<int>(y)), std::invalid_argument);
}

TEST(ReductionContract, EmptyBatchAndEmptyReducedAxis) {
    const md::tensor<int, md::dims<2>> empty(md::dims<2>{0, 0});
    const md::tensor<int, md::dims<2>> batch(md::dims<2>{0, 3});
    EXPECT_THROW(static_cast<void>(md::max(empty, last)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::min(empty, last)), std::runtime_error);
    EXPECT_EQ(md::max(batch, last).size(), 0u);
    EXPECT_EQ(md::min(empty, last, std::nullopt, 4).size(), 0u);
}

TEST(ReductionContract, EqualZeroTie) {
    // NumPy 2.3.5, float64, axis=-1. min/max keep the last equal zero.
    constexpr Fixed<double, 2> x{{0., -0.}};
    static_assert(std::bit_cast<std::uint64_t>(md::max(x)) ==
                  std::bit_cast<std::uint64_t>(-0.));
    static_assert(std::bit_cast<std::uint64_t>(md::min(x)) ==
                  std::bit_cast<std::uint64_t>(-0.));
    static_assert(std::bit_cast<std::uint64_t>(md::nanmax(x)) == 0);
    static_assert(std::bit_cast<std::uint64_t>(md::nanmin(x)) == 0);
}

TEST(ReductionContract, SumInLogicalOrderAndContiguousBlocks) {
    // NumPy 2.3.5, float64, C order, axis=None and axis=(0,-1).
    constexpr Fixed<double, 2, 2> x{{1e16, -1e16, 1., 1.}};
    static_assert(md::sum(x) == 2.);
    static_assert(md::sum(x, 0., true) == 2.);
    constexpr Fixed<double, 2, 1, 2> y{{1e16, -1e16, 1., 1.}};
    constexpr auto a = md::sum<void, true>(y, md::axes<0, -1>{});
    static_assert(a(0, 0, 0) == 2.);
    constexpr auto b = md::sum(y, md::axes<-1, 0>{});
    static_assert(b(0) == 2.);

    auto data = md::full<double>(257, 1.);
    data(0) = 1e16;
    data(256) = -1e16;
    // NumPy's 128-term blocks yield 240. The exact sum is 255.
    // Changing the leaf width can recover more of the cancelled terms.
    const double reference = md::sum(md::exec::accurate, data);
    EXPECT_EQ(reference, 240.);
    const double balanced = md::sum(md::exec::balanced, data);
    EXPECT_NEAR(balanced, 255., 255. - reference);
    EXPECT_EQ(md::sum(data), balanced);
    const auto kept = md::sum<void, true>(data, last);
    EXPECT_EQ(kept(0), balanced);
    static_cast<void>(md::sum(data, last, md::always_copy(data(256))));
    EXPECT_EQ(data(256), balanced);
}

TEST(ReductionContract, MaskedExtremaRejectBeforeWritingAnySlice) {
    // mdtensor supports masks without initial when every slice has data.
    const Fixed<double, 2, 2> data{{2., 8., 6., 9.}};
    const Fixed<bool, 2, 2> mask{{true, true, false, false}};
    Fixed<double, 2> out{{99., 98.}};
    EXPECT_THROW(
        static_cast<void>(md::max(data, last, out, std::nullopt, mask)),
        std::runtime_error);
    EXPECT_THROW(static_cast<void>(
                     md::min(data, last, md::noalias(out), std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmax(data, last, md::always_copy(out),
                                              std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_MD_EQ(out, (Fixed<double, 2>{{99., 98.}}));

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Fixed<double, 2, 2> missing{{1., 2., nan, nan}};
    Fixed<int, 2, 1> ints{{3, 4}};
    EXPECT_THROW(
        static_cast<void>((md::nanmin<int, true>(missing, last, ints))),
        std::runtime_error);
    EXPECT_MD_EQ(ints, (Fixed<int, 2, 1>{{3, 4}}));
}

TEST(ReductionContract, ContiguousBlocksRespectPolicySeedsAndMasks) {
    // NumPy 2.3.5, float64, C order. The exact real sum is 255.
    auto x = md::full<double>(md::dims<2>{1, 257}, 1.);
    x(0, 0) = 1e16;
    x(0, 256) = -1e16;
    const auto balanced = md::sum(md::exec::balanced, x);
    EXPECT_NEAR(balanced, 255., 15.);
    EXPECT_EQ(md::sum(x), balanced);
    EXPECT_EQ(md::sum(x, last)(0), balanced);
    EXPECT_EQ(md::sum(md::exec::accurate, x, last)(0), 240.);
    // A seed or explicit mask retains the reference grouping.
    EXPECT_EQ(md::sum(x, 0.), 240.);
    EXPECT_EQ(md::sum(x, std::nullopt, true), 240.);
    EXPECT_EQ(md::sum(x, 7., false), 7.);
    const auto kept =
        md::sum<void, true>(x, md::axes<1>{}, std::nullopt, 0., true);
    EXPECT_EQ(kept(0, 0), 240.);

    constexpr Fixed<double, 2, 2> fixed{{1., 2., 3., 4.}};
    constexpr auto rows = md::sum(fixed, last);
    static_assert(rows(0) == 3. && rows(1) == 7.);
    auto shared = fixed;
    auto out = md::submdspan(shared, 1, md::full_extent);
    static_cast<void>(md::sum(shared, last, out, out(0)));
    EXPECT_EQ(out(0), 6.);
    EXPECT_EQ(out(1), 10.);

    const md::tensor<double, md::dims<2>> empty(md::dims<2>{3, 0});
    EXPECT_MD_EQ(md::sum(empty, last), (Fixed<double, 3>{{0., 0., 0.}}));
}

TEST(ReductionContract, MaskedSumsUseContiguousSelectedRuns) {
    // NumPy 2.3.5, float64. Serial accumulation overflows after item three.
    constexpr Fixed<double, 1, 8> x{
        {1e308, 0., 1e308, -1e308, -1e308, 0., 0., 0.}};
    constexpr Fixed<bool, 8> all{{1, 1, 1, 1, 1, 1, 1, 1}};
    constexpr Fixed<bool, 1> repeated{{true}};
    static_assert(md::sum(x, last, std::nullopt, 0., all)(0) == 0.);
    EXPECT_EQ(md::sum(x, last, std::nullopt, 0., repeated)(0), 0.);

    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const Fixed<double, 10> mixed{
        {1e308, 0., 1e308, -1e308, -1e308, 0., 0., 0., nan, 4.}};
    const Fixed<bool, 10> use{{1, 1, 1, 1, 1, 1, 1, 1, 0, 1}};
    EXPECT_EQ(md::sum(mixed, 2., use), 6.);

    // The mask aliases the output across rows. Row zero must not change
    // the selection of row one.
    const Fixed<double, 2, 2> values{{0., 4., 3., 2.}};
    Fixed<double, 2> selected{{1., 0.}};
    static_cast<void>(md::sum(values, last, selected, 0., selected));
    EXPECT_MD_EQ(selected, (Fixed<double, 2>{{0., 3.}}));
}

TEST(ReductionContract, SumsUsePhysicalUnitStride) {
    // NumPy 2.3.5. A singleton axis does not break a contiguous slice.
    const Fixed<double, 8, 1> col{
        {1e308, 0., 1e308, -1e308, -1e308, 0., 0., 0.}};
    const Fixed<double, 2, 1, 4> both{
        {1e308, 0., 1e308, -1e308, -1e308, 0., 0., 0.}};
    EXPECT_EQ(md::sum(col, md::axes<0>{})(0), 0.);
    EXPECT_EQ(md::sum(md::transpose(col), last)(0), 0.);
    EXPECT_EQ((md::sum<void, true>(both, md::axes<0, 2>{})(0, 0, 0)), 0.);
}

TEST(ReductionContract, SumPreservesOriginalRunsAcrossSnapshots) {
    // NumPy 2.3.5, float64, strided last axis. A C-order snapshot must not
    // change the first result from serial (1) to pairwise (0), or vice versa.
    constexpr auto check = [] {
        Fixed<double, 8, 2> x{{1e16, 1., 1., 2., -1e16, 3., 1., 4., 0., 5., 0.,
                               6., 0., 7., 0., 8.}};
        const auto rows = md::transpose(x);
        const auto direct = md::sum(rows, last);
        Fixed<double, 2> copied{};
        static_cast<void>(md::sum(rows, last, md::always_copy(copied)));
        auto shared = md::submdspan(x, 0, md::full_extent);
        static_cast<void>(md::sum(rows, last, shared));
        return direct(0) == 1. && copied(0) == 1. && shared(0) == 1. &&
               direct(1) == 36. && copied(1) == 36. && shared(1) == 36.;
    };
    static_assert(check());
    EXPECT_TRUE(check());

    // A physically contiguous column must still use pairwise summation
    // when the staged input would otherwise have strided columns.
    Fixed<double, 2, 8> data{};
    data(0, 0) = 1e16;
    data(0, 1) = 1.;
    data(0, 2) = -1e16;
    data(0, 3) = 1.;
    data(1, 3) = 7.;
    Fixed<double, 2> result{};
    const Fixed<bool, 2> use{{true, false}};
    static_cast<void>(md::sum(md::transpose(data), md::axes<0>{},
                              md::always_copy(result), 0., use));
    EXPECT_MD_EQ(result, (Fixed<double, 2>{{0., 0.}}));
}

TEST(ReductionContract, SumInnerRunsAndRankZeroInitial) {
    // NumPy 2.3.5, float64. The last axis forms independent contiguous
    // runs even though the outer reduced axis has a gap between runs.
    constexpr auto check = [] {
        Fixed<double, 2, 2, 8> x{};
        x(0, 0, 0) = 1e16;
        x(0, 0, 1) = 1.;
        x(0, 0, 2) = -1e16;
        x(0, 0, 3) = 1.;
        x(0, 1, 4) = 7.;
        x(1, 1, 4) = 9.;
        const Fixed<bool, 8> all{{1, 1, 1, 1, 1, 1, 1, 1}};
        const auto sum = md::sum(x, md::axes<0, -1>{});
        const auto kept =
            md::sum<void, true>(x, md::axes<-1, 0>{}, std::nullopt, 0., all);
        Fixed<double, 2, 2> out{};
        md::mdspan<double, md::dims<0>> initial(&out(0, 1));
        out(0, 1) = 2.;
        static_cast<void>(md::sum(x, last, out, initial));
        return sum(0) == 0. && sum(1) == 16. && kept(0, 0, 0) == 0. &&
               kept(0, 1, 0) == 16. && out(0, 0) == 2. && out(0, 1) == 9. &&
               out(1, 1) == 11.;
    };
    static_assert(check());
    EXPECT_TRUE(check());
}

TEST(ReductionContract, PairwiseSumUsesFastestPositiveStride) {
    // NumPy 2.3.5, float64. The serial third addition overflows.
    constexpr auto check = [] {
        Fixed<double, 2, 16> t{};
        using View = md::mdspan<double, md::extents<std::size_t, 2, 8>,
                                md::core::stdex::layout_stride>;
        View q(t.data(), View::mapping_type{{}, std::array{16, 2}});
        q(0, 0) = q(0, 2) = 1e308;
        q(0, 3) = q(0, 4) = -1e308;
        q(1, 0) = 5.;
        q(1, 1) = 7.;
        const auto direct = md::sum(q, last);
        Fixed<double, 2> copied{};
        static_cast<void>(md::sum(q, last, md::always_copy(copied)));
        auto out = md::submdspan(t, md::full_extent, 0);
        static_cast<void>(md::sum(q, last, out));
        return direct(0) == 0. && copied(0) == 0. && out(0) == 0. &&
               direct(1) == 12. && copied(1) == 12. && out(1) == 12.;
    };
    static_assert(check());
    EXPECT_TRUE(check());
}

TEST(ReductionContract, SumTraversesTransposedReducedAxesInPhysicalOrder) {
    // NumPy 2.3.5, float64, axis=None and axis=(0,-1).
    constexpr Fixed<double, 2, 4> x{
        {1e308, -1e308, 0., 0., 1e308, -1e308, 0., 0.}};
    static_assert(md::sum(md::transpose(x)) == 0.);
    double full = 1.;
    static_cast<void>(
        md::sum(md::transpose(x), md::axes<>{}, md::always_copy(full)));
    EXPECT_EQ(full, 0.);

    Fixed<double, 2, 2, 8> a{};
    a(0, 0, 0) = a(1, 0, 0) = 1e308;
    a(0, 0, 1) = a(1, 0, 1) = -1e308;
    a(0, 1, 0) = 5.;
    a(1, 1, 0) = 7.;
    constexpr auto axes = md::axes<0, -1>{};
    constexpr Fixed<double, 2> expected{{0., 12.}};
    EXPECT_MD_EQ(md::sum(a, axes), expected);
    EXPECT_MD_EQ(md::sum(md::transpose(a), axes), expected);
    const auto kept = md::sum<void, true>(md::transpose(a), axes);
    EXPECT_MD_EQ(kept, (Fixed<double, 1, 2, 1>{{0., 12.}}));
}

TEST(ReductionContract, StridedMaskedSumIsInvariantUnderPermutationAndStaging) {
    md_test::for_cases(0x53554du, 64, [](auto &rng) {
        const auto step = static_cast<std::size_t>(rng.integer(1, 4));
        const auto pitch = 8 * step + rng.integer(0, 3);
        Fixed<double, 4 * 35> storage{};
        using View = md::mdspan<double, md::extents<std::size_t, 2, 2, 8>,
                                md::core::stdex::layout_stride>;
        View x(storage.data(),
               View::mapping_type{{}, std::array{2 * pitch, pitch, step}});
        const double initial = rng.integer(-4, 4);
        Fixed<double, 2> expected{{initial, initial}};
        Fixed<bool, 2, 2, 8> mask{};
        // One lane needs pairwise summation. The other has an exact
        // integer oracle and NaNs outside the selected runs.
        for (int i = 0; i < 2; ++i) {
            x(i, 0, 0) = x(i, 0, 2) = 1e308;
            x(i, 0, 3) = x(i, 0, 4) = -1e308;
            for (int k = 0; k < 8; ++k) {
                mask(i, 0, k) = true;
                mask(i, 1, k) = rng.integer(0, 1) != 0;
                if (mask(i, 1, k)) {
                    x(i, 1, k) = rng.integer(-64, 64);
                    expected(1) += x(i, 1, k);
                } else {
                    x(i, 1, k) = std::numeric_limits<double>::quiet_NaN();
                }
            }
        }

        constexpr auto axes = md::axes<0, -1>{};
        EXPECT_MD_EQ(md::sum(x, axes, std::nullopt, initial, mask), expected);
        const auto t = md::transpose(x);
        const auto use = md::transpose(mask);
        EXPECT_MD_EQ(md::sum(t, axes, std::nullopt, initial, use), expected);
        Fixed<double, 2> copied{};
        static_cast<void>(
            md::sum(t, axes, md::always_copy(copied), initial, use));
        EXPECT_MD_EQ(copied, expected);
        auto out = md::submdspan(x, 1, 1, std::pair{0, 2});
        static_cast<void>(md::sum(t, axes, out, initial, use));
        EXPECT_MD_EQ(out, expected);
    });
}

TEST(ReductionContract, MaskedPairwiseBlockSpansPadding) {
    // NumPy 2.3.5, float64. The eight selected terms form a single block.
    // Serial accumulation and independent row sums both overflow.
    constexpr auto check = [] {
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        Fixed<double, 2, 6> storage{
            {nan, 1e308, 0., 1e308, -1e308, nan, -1e308, 0., 0., 0., nan, nan}};
        const auto x = md::submdspan(storage, md::full_extent, std::pair{0, 5});
        const Fixed<bool, 2, 5> mask{{0, 1, 1, 1, 1, 1, 1, 1, 1, 0}};
        return md::sum(x, 4., mask) == 4.;
    };
    static_assert(check());
    EXPECT_TRUE(check());
}

TEST(ReductionContract, PaddingDoesNotRestartTheSum) {
    // NumPy 2.3.5, float64. Restarting in row two loses the small terms
    // or overflows before cancellation, depending on the final pair.
    md_test::for_cases(0x535531u, 64, [](auto &rng) {
        const auto step = static_cast<std::size_t>(rng.integer(1, 4));
        const auto pitch = 3 * step + rng.integer(0, 4);
        Fixed<double, 32> storage{};
        using View = md::mdspan<double, md::extents<std::size_t, 2, 3>,
                                md::core::stdex::layout_stride>;
        View x(storage.data(), View::mapping_type{{}, std::array{pitch, step}});
        const bool extreme = rng.integer(0, 1) != 0;
        x(0, 0) = extreme ? 1e308 : 1e16;
        x(1, 0) = -x(0, 0);
        x(1, 1) = extreme ? -1e308 : 1.;
        x(1, 2) = extreme ? 1e308 : 1.;
        const double expected = extreme ? 0. : 2.;
        const double initial = rng.integer(-4, 4);
        const auto t = md::transpose(x);
        EXPECT_EQ(md::sum(x), expected);
        EXPECT_EQ(md::sum(t), expected);
        const Fixed<bool, 2, 3> mask{{1, 1, 1, 1, 1, 1}};
        double out{};
        static_cast<void>(md::sum(t, md::axes<>{}, md::always_copy(out),
                                  initial, md::transpose(mask)));
        EXPECT_EQ(out, initial + expected);
        static_cast<void>(md::sum(x, md::axes<>{}, x(1, 2)));
        EXPECT_EQ(x(1, 2), expected);
    });
}

TEST(ReductionContract, MaskAndInputGapsUseOriginalStrides) {
    // NumPy 2.3.5, float64. Only two jointly discontinuous rows split
    // this reduction. A third row or a uniformly strided operand joins it.
    md_test::for_cases(0x535532u, 48, [](auto &rng) {
        const auto step = static_cast<std::size_t>(rng.integer(1, 4));
        const auto pitch = 3 * step + rng.integer(0, 4);
        const auto rows = static_cast<std::size_t>(rng.integer(2, 3));
        using View =
            md::mdspan<double, md::dims<2>, md::core::stdex::layout_stride>;
        Fixed<double, 48> storage{};
        View x(storage.data(), View::mapping_type{md::dims<2>{rows, 3},
                                                  std::array{pitch, step}});
        x(0, 0) = 1e16;
        x(1, 0) = -1e16;
        x(1, 1) = x(1, 2) = 1.;
        const double expected = rows == 2 && pitch != 3 * step ? 0. : 2.;
        const Fixed<bool, 3> repeated{{1, 1, 1}};
        const Fixed<bool, 1, 1> uniform{{1}};
        EXPECT_EQ(md::sum(x, 0., repeated), expected);
        EXPECT_EQ(md::sum(x, 0., uniform), 2.);
        auto padded = md::full<double>(md::dims<2>{rows, 4}, 1.);
        auto mask = md::submdspan(padded, md::full_extent, std::pair{0, 3});
        double copied{};
        static_cast<void>(
            md::sum(x, md::axes<>{}, md::always_copy(copied), 0., mask));
        EXPECT_EQ(copied, expected);
        static_cast<void>(md::sum(x, md::axes<>{}, mask(1, 1), 0., mask));
        EXPECT_EQ(mask(1, 1), expected);
    });
}

TEST(ReductionContract, CompleteMaskedRowsBeforeKeptAxis) {
    // NumPy 2.3.5 with the default 8192-element buffer. In each group,
    // use an all-true mask, then exclude the first or last of row two.
    constexpr std::size_t widths[]{2048, 2049, 2050, 2730, 2731};
    constexpr float two[][3] = {
        {1, 1, 0}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}, {1, 1, 1}};
    constexpr float more[][3] = {
        {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {1, 1, 1}};
    for (std::size_t rows : {2, 3, 4}) {
        for (std::size_t j = 0; j < std::size(widths); ++j) {
            const auto n = widths[j];
            const md::dims<3> padded{2, rows, n + 1};
            auto data = md::full<float>(padded, 0.f);
            auto flags = md::full<bool>(padded, true);
            const auto trim = [n](auto &v) {
                return md::submdspan(v, md::full_extent, md::full_extent,
                                     std::pair{std::size_t{0}, n});
            };
            auto a = trim(data);
            auto m = trim(flags);
            a(0, 0, 0) = 0x1p24f;
            a(0, 0, n / 2) = 1;
            a(0, 0, n - 1) = -0x1p24f;
            a(1, 0, 0) = a(1, 0, n / 2) = 2e38f;
            a(1, 0, n - 1) = -2e38f;
            constexpr auto axes = md::axes<1, 2>{};
            for (int k = 0; k < 3; ++k) {
                m(0, 1, 0) = k != 1;
                m(0, 1, n - 1) = k != 2;
                auto y = md::sum(a, axes, std::nullopt, std::nullopt, m);
                const auto expected = rows == 2 || (rows == 4 && j == 0)
                                          ? two[j][k]
                                          : more[j][k];
                EXPECT_EQ(y(0), expected);
                Fixed<float, 2> copy{};
                static_cast<void>(md::sum(a, axes, md::always_copy(copy),
                                          std::nullopt, m));
                EXPECT_EQ(copy(0), y(0));
                if (rows == 2 && n == 2049) {
                    EXPECT_EQ(y(1), 2e38f);
                    EXPECT_EQ(copy(1), 2e38f);
                    const auto plain = md::sum(a, axes);
                    EXPECT_EQ(plain(0), 0);
                    EXPECT_EQ(plain(1), std::numeric_limits<float>::infinity());
                }
            }
        }
    }
}

TEST(ReductionContract, SerialSumKeepsPhysicalOrderWhenAxesAreSwapped) {
    // NumPy 2.3.5, float64, axis=(0,1). Keeping the fastest axis requires
    // a serial sum. Logical order after the swap overflows the first lane.
    md_test::for_cases(0x535533u, 64, [](auto &rng) {
        Fixed<double, 2, 2, 2> x{};
        Fixed<bool, 2, 2, 2> mask{};
        Fixed<double, 2> total{}, selected{};
        for (int i = 0; i < 2; ++i) {
            x(i, 0, 0) = 1e308;
            x(i, 1, 0) = -1e308;
            for (int j = 0; j < 2; ++j) {
                mask(i, j, 0) = true;
                mask(i, j, 1) = rng.integer(0, 1) != 0;
                x(i, j, 1) = rng.integer(-64, 64);
                total(1) += x(i, j, 1);
                if (mask(i, j, 1)) {
                    selected(1) += x(i, j, 1);
                }
            }
        }
        constexpr auto axes = md::axes<0, 1>{};
        const auto t = md::transpose<1, 0, 2>(x);
        const auto use = md::transpose<1, 0, 2>(mask);
        EXPECT_MD_EQ(md::sum(t, axes), total);
        Fixed<double, 2> copied{};
        static_cast<void>(md::sum(t, axes, md::always_copy(copied), 0., use));
        EXPECT_MD_EQ(copied, selected);
        auto out = md::submdspan(x, 1, 1, md::full_extent);
        static_cast<void>(md::sum(t, axes, out));
        EXPECT_MD_EQ(out, total);
    });
}

TEST(ReductionContract, ConflictingMaskStridesRetainCOrder) {
    // NumPy 2.3.5. The input prefers axis 0 and the C-order mask prefers
    // axis 1. Swapping both instead would lose a unit or overflow.
    md_test::for_cases(0x535641u, 32, [](auto &rng) {
        const bool extreme = rng.integer(0, 1) != 0;
        const double a = extreme ? 1e308 : 1e16;
        Fixed<double, 2, 2, 2> x{
            {a, 0., extreme ? a : 1., 0., -a, 0., extreme ? -a : 1., 0.}};
        const auto t = md::transpose<1, 0, 2>(x);
        Fixed<bool, 2, 2, 2> mask{};
        Fixed<double, 2> expected{{extreme ? 0. : 2., 0.}};
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                mask(i, j, 0) = true;
                mask(i, j, 1) = rng.integer(0, 1) != 0;
                t(i, j, 1) = rng.integer(-64, 64);
                if (mask(i, j, 1)) {
                    expected(1) += t(i, j, 1);
                }
            }
        }
        constexpr auto axes = md::axes<0, 1>{};
        EXPECT_MD_EQ(md::sum(t, axes, std::nullopt, 0., mask), expected);
        const Fixed<bool, 2, 2, 1> repeated{{1, 1, 1, 1}};
        EXPECT_EQ(md::sum(t, axes, std::nullopt, 0., repeated)(0), expected(0));
        Fixed<double, 2> copied{};
        static_cast<void>(md::sum(t, axes, md::always_copy(copied), 0., mask));
        EXPECT_MD_EQ(copied, expected);
        auto out = md::submdspan(x, 1, 1, md::full_extent);
        static_cast<void>(md::sum(t, axes, out, 0., mask));
        EXPECT_MD_EQ(out, expected);
    });
}

TEST(ReductionContract, BroadcastAxesHaveNoStridePreference) {
    // NumPy 2.3.5. Repeated values cancel first in C order. Transposing
    // the two reduced axes retains only the final unit in the first lane.
    static_assert([] {
        Fixed<double, 4, 1> x{{1e308, 1e308, -1e308, -1e308}};
        return md::sum(md::broadcast_to(x, md::extents<std::size_t, 4, 4>{})) ==
               0.;
    }());
    md_test::for_cases(0x535642u, 32, [](auto &rng) {
        const int n = rng.integer(2, 7);
        const double unit = rng.integer(0, 1) ? 1. : -1.;
        Fixed<double, 3, 1, 2> x{{1e16, 3., -1e16, 5., unit, 1.}};
        const auto t = md::broadcast_to(x, md::dims<3>{3, n, 2});
        constexpr auto axes = md::axes<0, 1>{};
        const Fixed<double, 2> expected{{n * unit, 9. * n}};
        EXPECT_MD_EQ(md::sum(t, axes), expected);
        EXPECT_EQ(md::sum(md::transpose<1, 0, 2>(t), axes)(0), unit);
        Fixed<double, 2> copied{};
        static_cast<void>(md::sum(t, axes, md::always_copy(copied), 0., true));
        EXPECT_MD_EQ(copied, expected);
        auto out = md::submdspan(x, 1, 0, md::full_extent);
        static_cast<void>(md::sum(t, axes, out));
        EXPECT_MD_EQ(out, expected);
    });
}

TEST(ReductionContract, BufferedSumsKeepWholeRowsAcrossSnapshots) {
    // NumPy 2.3.5, float64, default 8192-element buffer. A uniform input
    // and mask use one tree. A gap in either can split it at a row boundary.
    md_test::for_cases(0x535643u, 24, [](auto &rng) {
        constexpr std::array widths{2048, 2731, 4095, 4096, 4097, 8192};
        const auto n = widths[rng.integer(0, 5)];
        const int pad = rng.integer(1, 5);
        md::tensor<double, md::dims<2>> storage(3, n + pad);
        auto x = md::submdspan(storage, md::full_extent, std::pair{0, n});
        x(0, 0) = 1e16;
        x(1, 0) = x(1, n - 1) = 1.;
        x(2, n - 1) = -1e16;
        const double expected = 3 * n > 8192 ? 2. : 0.;
        EXPECT_EQ(md::sum(x), expected);
        EXPECT_EQ(md::sum(md::transpose(x)), expected);
        auto dense = md::full<double>(md::dims<2>{3, n}, 0.);
        dense(0, 0) = 1e16;
        dense(1, 0) = dense(1, n - 1) = 1.;
        dense(2, n - 1) = -1e16;
        EXPECT_EQ(md::sum(dense), 0.);
        const Fixed<bool, 3, 1> mask{{1, 1, 1}};
        EXPECT_EQ(md::sum(dense, 0., mask), expected);
        double copied{};
        static_cast<void>(md::sum(x, md::axes<>{}, md::always_copy(copied)));
        EXPECT_EQ(copied, expected);
        static_cast<void>(md::sum(x, md::axes<>{}, x(2, n - 1)));
        EXPECT_EQ(x(2, n - 1), expected);
    });
    md::tensor<double, md::dims<2>> storage(3, 4097);
    auto x = md::submdspan(storage, md::full_extent, std::pair{0, 4096});
    x(0, 0) = x(1, 0) = 1e308;
    x(1, 4095) = x(2, 4095) = -1e308;
    EXPECT_EQ(md::sum(x), 0.);
}

TEST(ReductionContract, RestartBufferedSumsAtOuterPlanes) {
    // NumPy 2.3.5, float64. Two stride gaps delimit a plane. A plane
    // longer than 8192 elements also has an internal buffer boundary.
    const auto check = [](std::size_t n, std::size_t pad, double unit) {
        md::tensor<double, md::dims<3>> dense(2, n, 2), storage(2, n + pad, 3);
        using View =
            md::mdspan<double, md::dims<3>, md::core::stdex::layout_stride>;
        const View padded(storage.data(),
                          View::mapping_type{
                              md::dims<3>{2, n, 2},
                              std::array<std::size_t, 3>{3 * (n + pad), 3, 1}});
        const auto mask = md::full<bool>(md::dims<3>{1, n, 1}, true);
        const auto joined = md::full<bool>(md::dims<3>{2, n, 1}, true);
        for (bool extreme : {false, true}) {
            const auto set = [&](auto &x) {
                const double a = extreme ? 1.e308 : 1.e16;
                const auto plane = n > 4096 ? 1 : 0;
                const auto rows = plane ? 4096 : n;
                x(plane, 0, 0) = a;
                x(plane, rows / 2, 0) = extreme ? a : unit;
                x(plane, rows - 1, 1) = extreme ? -a : unit;
                x(1, plane ? rows : 0, 0) = -a;
            };
            set(dense);
            set(padded);
            const double expected = extreme ? 0. : 2 * unit;
            EXPECT_EQ(md::sum(dense, 0., mask), expected);
            EXPECT_EQ(md::sum(padded), expected);
            EXPECT_EQ(md::sum(md::transpose(padded)), expected);
            double out{};
            static_cast<void>(
                md::sum(dense, md::axes<>{}, md::always_copy(out), 0., mask));
            EXPECT_EQ(out, expected);
            static_cast<void>(md::sum(padded, md::axes<>{}, padded(0, 0, 0)));
            EXPECT_EQ(padded(0, 0, 0), expected);
            // The outer mask axis is now contiguous with the middle one.
            const double ref =
                extreme ? std::numeric_limits<double>::quiet_NaN() : 0.;
            EXPECT_MD_EQ_NAN(md::sum(dense, 0., joined), ref);
        }
    };
    check(3072, 1, 1.);
    check(5000, 1, 1.);
    md_test::for_cases(0x535644u, 24, [&](auto &rng) {
        constexpr std::array widths{2049, 2300, 2731, 3500,
                                    4095, 4097, 4800, 5500};
        const auto n = widths[rng.integer(0, 7)];
        const auto pad = rng.integer(1, 5);
        check(n, pad, rng.integer(0, 1) ? 1. : -1.);
    });
}

TEST(ReductionContract, AccumulatorConversionBuffersEvenDenseInput) {
    // NumPy 2.3.5 casts the first 8192 elements together. The opposing
    // final term starts a new block even when the input is contiguous.
    md_test::for_cases(0x535645u, 24, [](auto &rng) {
        const int n = rng.integer(8193, 16384);
        const int sign = rng.integer(0, 1) ? 1 : -1;
        md::tensor<float, md::dims<1>> x(n);
        md::tensor<double, md::dims<1>> y(n);
        x(0) = 1.e16f;
        x(4096) = x(8191) = sign;
        x(n - 1) = -x(0);
        y(0) = y(4096) = sign * 2.e38;
        y(8191) = y(n - 1) = -y(0);
        const auto mask = md::full<bool>(md::dims<1>{n}, true);
        EXPECT_EQ(md::sum<double>(x), 2 * sign);
        EXPECT_EQ(md::sum<double>(x, 0., mask), 2 * sign);
        EXPECT_EQ(md::sum<float>(y), 0.f);
        EXPECT_EQ(md::sum<float>(y, 0.f, mask), 0.f);
    });
}

template <typename T> struct SumReader {
    using offset_policy = SumReader;
    using element_type = const T;
    using reference = T;
    using data_handle_type = const T *;
    int *reads = nullptr;
    constexpr T access(const T *p, std::size_t i) const {
        if (reads)
            ++*reads;
        return p[i];
    }
    constexpr const T *offset(const T *p, std::size_t i) const { return p + i; }
};

TEST(ReductionContract, SumKeepsRowOrderForTensorSeedsAndAccessors) {
    // NumPy 2.3.5 with a scalar zero initial. A per-row initial is a C++
    // extension and must only change the starting value of each row.
    using E = md::extents<std::size_t, 2, 8>;
    using L = md::core::stdex::layout_right;
    using Input = md::mdspan<const double, E, L, SumReader<double>>;
    using Mask = md::mdspan<const bool, E, L, SumReader<bool>>;
    constexpr Fixed<double, 2, 8> a{{1e308, 0, 1e308, -1e308, -1e308, 0, 0, 0,
                                     1e16, 0, 1, 1, -1e16, 0, 0, 0}};
    constexpr auto sums = md::sum(a, last, std::nullopt, Fixed<double, 2>{});
    static_assert(sums(0) == 0. && sums(1) == 2.);
    const auto mask = md::full<bool>(E{}, true);
    const Mask use(mask.data());
    EXPECT_MD_EQ(md::sum(Input(a.data()), last), sums);
    EXPECT_MD_EQ(md::sum(a, last, std::nullopt, 0., use), sums);
    md_test::for_cases(0x91d3u, 32, [&](auto &rng) {
        const double x = rng.integer(-12, 12), y = rng.integer(-12, 12);
        const Fixed<double, 2, 1> seed{{x, y}};
        const auto kept =
            md::sum<void, true>(Input(a.data()), last, std::nullopt, seed, use);
        EXPECT_EQ(kept(0, 0), x);
        EXPECT_EQ(kept(1, 0), y + 2);

        // The first write would destroy the second seed.
        double buffer[]{x, y, 0};
        using Row = md::mdspan<double, md::extents<std::size_t, 2>>;
        Row out(buffer + 1);
        static_cast<void>(md::sum(a, last, out, Row(buffer)));
        EXPECT_EQ(out(0), x);
        EXPECT_EQ(out(1), y + 2);
    });

    // Staging for overlap must not evaluate a masked-out input accessor.
    auto data = a;
    auto selected = mask;
    selected(0, 0) = false;
    int reads = 0;
    const Input in(data.data(), L::mapping<E>{}, SumReader<double>{&reads});
    md::mdspan<double, md::extents<std::size_t, 2>> out(data.data() + 8);
    static_cast<void>(md::sum(in, last, out, 0., selected));
    EXPECT_EQ(reads, 15);
    EXPECT_EQ(out(0), -1e308);
    EXPECT_EQ(out(1), 2.);
    reads = 0;
    static_cast<void>(md::sum(in, last, md::always_copy(out), 0., false));
    EXPECT_EQ(reads, 0);
    EXPECT_EQ(out(0), 0.);
}

TEST(ReductionContract,
     MaskPrecedesAccessorInValidationSnapshotsAndReductions) {
    using E = md::extents<std::size_t, 2, 2>;
    using L = md::core::stdex::layout_right;
    constexpr auto check = []<md::core::AliasMode mode>() {
        int reads = 0;
        const int data[]{1, 42, 3, 99};
        const md::mdspan<const int, E, L, SumReader<int>> a(
            data, L::mapping<E>{}, SumReader<int>{&reads});
        const Fixed<bool, 2> mask{{true, false}};
        Fixed<int, 2> out{};
        static_cast<void>(md::sum<int>(
            md::exec::native, a, last, md::with_alias_mode<mode>(out), 0, mask));
        if (reads != 2 || out(0) != 1 || out(1) != 3)
            return false;

        // No read is allowed in either the integer cast preflight or the sum.
        reads = 0;
        const double values[]{1., 2., 3., 4.};
        const md::mdspan<const double, E, L, SumReader<double>> b(
            values, L::mapping<E>{}, SumReader<double>{&reads});
        static_cast<void>(md::sum<int>(md::exec::native, b, last,
                                       md::with_alias_mode<mode>(out), 7,
                                       false));
        if (reads || out(0) != 7 || out(1) != 7)
            return false;
        const auto scalar = md::submdspan(b, 0, 0);
        double total = 0;
        static_cast<void>(md::sum(
            md::exec::native, scalar, md::axes<>{},
            md::with_alias_mode<mode>(total), 8., false));
        const auto r = md::sum(md::exec::native, scalar, 8., false);
        return r == 8. && total == 8. && md::min(a, 9, false) == 9 &&
               md::all(a, false) && !md::any(a, false) && reads == 0;
    };
    using enum md::core::AliasMode;
    static_assert(check.template operator()<ALWAYS_COPY>());
    EXPECT_TRUE(check.template operator()<ALWAYS_COPY>());
    EXPECT_TRUE(check.template operator()<AUTO>());
    EXPECT_TRUE(check.template operator()<NO_ALIAS>());
}

struct SumEntry {
    double value;
    constexpr explicit SumEntry(double v) : value(v) {}
    SumEntry(const SumEntry &) = delete;
    constexpr operator const double &() const { return value; }
};

struct SumProxy {
    using offset_policy = SumProxy;
    using element_type = const double;
    using reference = const SumEntry &;
    using data_handle_type = const SumEntry *;
    constexpr reference access(data_handle_type p, std::size_t i) const {
        return p[i];
    }
    constexpr data_handle_type offset(data_handle_type p, std::size_t i) const {
        return p + i;
    }
};

TEST(ReductionContract, SumReadsNoncopyableProxyValues) {
    using View = md::mdspan<const double, md::extents<std::size_t, 2, 2>,
                            md::core::stdex::layout_right, SumProxy>;
    const SumEntry values[]{SumEntry(1.5), SumEntry(2.), SumEntry(3.),
                            SumEntry(4.)};
    const View input(values);
    EXPECT_EQ(md::sum(input), 10.5);
    EXPECT_EQ(md::sum<int>(input), 10);
}

TEST(ReductionContract, LogicalReductionsReadNoncopyableProxyValues) {
    using View = md::mdspan<const double, md::extents<std::size_t, 3, 2>,
                            md::core::stdex::layout_right, SumProxy>;
    const SumEntry values[]{SumEntry(.5), SumEntry(0.), SumEntry(0.),
                            SumEntry(0.), SumEntry(2.), SumEntry(-3.)};
    const View input(values);
    EXPECT_FALSE(md::all(input));
    EXPECT_TRUE(md::any(input));
    EXPECT_MD_EQ(md::all(input, last), (Fixed<bool, 3>{{false, false, true}}));
    EXPECT_MD_EQ(md::any(input, last), (Fixed<bool, 3>{{true, false, true}}));

    // The first row excludes a zero. The last row keeps each identity.
    const Fixed<bool, 3, 2> mask{{true, false, true, true, false, false}};
    const auto check = [&]<md::core::AliasMode mode>() {
        Fixed<bool, 3> out{};
        static_cast<void>(md::all(md::exec::native, input, last,
                                  md::with_alias_mode<mode>(out), mask));
        EXPECT_MD_EQ(out, (Fixed<bool, 3>{{true, false, true}}));
        static_cast<void>(md::any(md::exec::native, input, last,
                                  md::with_alias_mode<mode>(out), mask));
        EXPECT_MD_EQ(out, (Fixed<bool, 3>{{true, false, false}}));
    };
    using enum md::core::AliasMode;
    check.template operator()<AUTO>();
    check.template operator()<NO_ALIAS>();
    check.template operator()<ALWAYS_COPY>();
}

TEST(ReductionContract, NanExtremaConvertProxyBeforeCheckingNan) {
    using View = md::mdspan<const double, md::extents<std::size_t, 2, 2>,
                            md::core::stdex::layout_right, SumProxy>;
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const SumEntry values[]{SumEntry(nan), SumEntry(2.5), SumEntry(3.),
                            SumEntry(4.)};
    const View input(values);
    EXPECT_EQ(md::nanmin(input), 2.5);
    EXPECT_EQ(md::nanmax(input), 4.);
    Fixed<int, 2> out{};
    static_cast<void>(md::nanmax<int>(input, last, out));
    EXPECT_MD_EQ(out, (Fixed<int, 2>{{2, 4}}));
    static_cast<void>(md::nanmin<int>(input, last, md::noalias(out)));
    EXPECT_MD_EQ(out, (Fixed<int, 2>{{2, 3}}));
}

template <typename T> struct SingleRead {
    using offset_policy = SingleRead;
    using element_type = const T;
    using reference = T;
    using data_handle_type = const T *;
    int *reads;
    T access(const T *p, std::size_t i) const {
        if (++*reads != 1)
            throw std::runtime_error("access repeated");
        return p[i];
    }
    auto offset(const T *p, std::size_t i) const { return p + i; }
};

template <class T, class E>
auto once(const T *p, E e, int &count) {
    using V = md::mdspan<const T, E, md::core::stdex::layout_right,
                         SingleRead<T>>;
    return V(p, typename V::mapping_type(e), SingleRead<T>{&count});
}

TEST(ReductionContract, BroadcastSeedsStayStableAcrossOutputPolicies) {
    const Fixed<bool, 3, 1> x{};
    const int one = 1;
    const bool yes = true;
    int reads = 0;
    auto seed = once(&one, md::extents<std::size_t, 1>{}, reads);
    auto flag = once(&yes, md::dims<0>{}, reads);
    Fixed<bool, 3> dest{};
    const auto check = [&](auto &&out) {
        reads = 0;
        const auto sums = md::sum<bool>(md::exec::fast, x, last, out, seed);
        EXPECT_EQ(reads, 1);
        EXPECT_TRUE(md::all(sums));
        reads = 0;
        const auto hi = md::max(md::exec::balanced, x, last, out, flag);
        EXPECT_EQ(reads, 1);
        EXPECT_TRUE(md::all(hi));
    };
    check(std::nullopt);
    check(dest);
    check(md::noalias(dest));
    check(md::always_copy(dest));
}

TEST(ReductionContract, ValidateAndConsumeSameSelectedValue) {
    constexpr md::extents<std::size_t, 1, 1> shape;
    const double x = 2.5;
    const bool use = true;
    int reads = 0, masks = 0, seeds = 0;
    const auto input = once(&x, shape, reads);
    const auto mask = once(&use, shape, masks);
    const auto seed = once(&x, md::dims<0>{}, seeds);
    Fixed<int, 1> out{{99}};
    static_cast<void>(md::sum<int>(input, last, md::noalias(out), seed, mask));
    EXPECT_EQ(out(0), 4);
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(seeds, 1);
    EXPECT_EQ(masks, 1);
    reads = masks = 0;
    static_cast<void>(md::nanmax<int>(input, last, out, std::nullopt, mask));
    EXPECT_EQ(out(0), 2);
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(masks, 1);
    masks = 0;
    Fixed<double, 1> hi{{99.}};
    static_cast<void>(md::max(Fixed<double, 1, 1>{{x}}, last,
                              md::always_copy(hi), std::nullopt, mask));
    EXPECT_EQ(hi(0), x);
    EXPECT_EQ(masks, 1);
    reads = seeds = 0;
    EXPECT_EQ(md::max<int>(input, seed), 2);
    EXPECT_EQ(reads, 1);
    EXPECT_EQ(seeds, 1);

    // The single stored truth value must reach every slice, even when
    // noalias bypasses the usual overlap snapshot.
    seeds = 0;
    Fixed<bool, 2> dest{};
    static_cast<void>(md::max(Fixed<bool, 2, 1>{}, last, md::noalias(dest),
                              seed));
    EXPECT_EQ(seeds, 1);
    EXPECT_TRUE(dest(0) && dest(1));
}

TEST(ReductionContract, ValidateShapeBeforeReadingInputsAndSeeds) {
    const double data[]{1., 2.};
    int reads = 0;
    const auto input = once(data, md::dims<2>{2, 1}, reads);
    const auto seed = once(data, md::dims<0>{}, reads);
    const md::tensor<double, md::dims<2>> batch(md::dims<2>{0, 1});
    md::tensor<int, md::dims<1>> wrong(1);
    EXPECT_THROW(static_cast<void>(md::sum<int>(input, last, wrong)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::max<int>(input, last, wrong)),
                 std::invalid_argument);
    EXPECT_EQ(md::sum<int>(batch, last, std::nullopt, seed).size(), 0u);
    EXPECT_EQ(md::max<int>(batch, last, std::nullopt, seed).size(), 0u);
    EXPECT_EQ(reads, 0);
}

template <typename T> struct WideRead {
    using element_type = const T;
    using reference = double;
    using data_handle_type = const double *;
    using offset_policy = WideRead;
    double access(data_handle_type p, std::size_t i) const { return p[i]; }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};

TEST(ReductionContract, DeclaredDtypePrecedesSeedAndMaskPromotion) {
    // The public float view rounds 2^24 + 1 down and 1e-50 to zero.
    using View = md::mdspan<const float, md::extents<std::size_t, 1>,
                            md::core::stdex::layout_right, WideRead<float>>;
    using Scalar = md::mdspan<const float, md::dims<0>,
                              md::core::stdex::layout_right, WideRead<float>>;
    const double init = 16777217., tiny = 1e-50;
    const Fixed<float, 1, 2> values{{1.f, 1.f}};
    Fixed<double, 1> out{};
    EXPECT_EQ(md::sum<double>(values, Scalar(&init)), 16777218.);
    EXPECT_EQ(md::sum<double>(values, 0., Scalar(&tiny)), 0.);
    EXPECT_EQ(md::sum<double>(values, last, std::nullopt, View(&init))(0),
              16777218.);
    static_cast<void>(md::sum<double>(values, last, md::always_copy(out),
                                      View(&init)));
    EXPECT_EQ(out(0), 16777218.);
}

TEST(ReductionContract, CheckedReadsPrecedeNoAliasInitialization) {
    using Shape = md::extents<std::size_t, 2, 1>;
    using View = md::mdspan<const int, Shape, md::core::stdex::layout_right,
                            WideRead<int>>;
    const double data[]{1., 0x1p40};
    const View x(data);
    Fixed<int, 2> result{{7, 8}};
    Fixed<bool, 2> flags{{true, false}};
    EXPECT_THROW(static_cast<void>(md::sum<int>(x, last, md::noalias(result))),
                 std::invalid_argument);
    EXPECT_MD_EQ(result, (Fixed<int, 2>{{7, 8}}));
    EXPECT_THROW(static_cast<void>(md::max(x, last, md::noalias(result))),
                 std::invalid_argument);
    EXPECT_MD_EQ(result, (Fixed<int, 2>{{7, 8}}));
    EXPECT_THROW(static_cast<void>(md::any(x, last, md::noalias(flags))),
                 std::invalid_argument);
    EXPECT_MD_EQ(flags, (Fixed<bool, 2>{{true, false}}));
    EXPECT_THROW(static_cast<void>(md::all(x, last, md::noalias(flags))),
                 std::invalid_argument);
    EXPECT_MD_EQ(flags, (Fixed<bool, 2>{{true, false}}));
    const Fixed<bool, 2, 1> mask{{true, false}};
    static_cast<void>(md::sum<int>(x, last, md::noalias(result), 0, mask));
    EXPECT_MD_EQ(result, (Fixed<int, 2>{{1, 0}}));
}

struct MaskProxy {
    operator bool() const { throw std::runtime_error("mask conversion"); }
};

struct MaskReader {
    using element_type = const bool;
    using reference = MaskProxy;
    using data_handle_type = const bool *;
    using offset_policy = MaskReader;
    reference access(data_handle_type, std::size_t) const { return {}; }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};

TEST(ReductionContract, ThrowingScalarMaskReturnsToCaller) {
    const bool selected = true;
    const md::mdspan<const bool, md::dims<0>, md::core::stdex::layout_right,
                     MaskReader> mask(&selected);
    Fixed<float, 2, 2> x{{1.f, 2.f, 3.f, 4.f}};
    Fixed<float, 2> out{{7.f, 9.f}};
    EXPECT_THROW(static_cast<void>(md::sum(x, 0, mask)), std::runtime_error);
#ifdef MDTENSOR_USE_OPENMP
    EXPECT_THROW(static_cast<void>(
                     md::sum(md::exec::openmp, x, last, out, 0, mask)),
                 std::runtime_error);
#endif
    EXPECT_MD_EQ(out, (Fixed<float, 2>{{7.f, 9.f}}));
}

template <class T> void tiny_reductions() {
    // NumPy 2.3.5, float32 and float64. All three inputs and the final
    // result are normal. Only the partial sum is subnormal.
    using U = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    constexpr T t = std::numeric_limits<T>::min();
    volatile T a = 1.5 * t, b = -t, c = t / 2;
    const Fixed<T, 3> short_row{{a, b, a}};
    EXPECT_EQ(md::sum(short_row), 2 * t);
    const Fixed<T, 2, 2> columns{{a, c, b, c}};
    const auto sums = md::sum(columns, md::axes<0>{});
    EXPECT_EQ(std::bit_cast<U>(sums(0)), std::bit_cast<U>(t / 2));
    EXPECT_EQ(sums(1), t);
    const Fixed<T, 2> positive{{0, c}}, negative{{0, -c}};
    EXPECT_EQ(std::bit_cast<U>(md::nanmax(positive)), std::bit_cast<U>(t / 2));
    EXPECT_EQ(std::bit_cast<U>(md::nanmin(negative)), std::bit_cast<U>(-t / 2));
    EXPECT_TRUE(md::sum<bool>(positive));
    EXPECT_TRUE(md::max<bool>(positive));
    auto long_row = md::full<T>(257, c);
    EXPECT_EQ(md::sum(long_row), T{128.5} * t);
}

TEST(ReductionContract, TinyPartialSumsAndExtrema) {
    md_test::for_each_denormal_mode([] {
        tiny_reductions<float>();
        tiny_reductions<double>();
        volatile float half = std::numeric_limits<float>::min() / 2;
        const Fixed<float, 1, 2> x{{0, half}};
        Fixed<double, 1> out{};
        constexpr double expected = 0x1p-127;
        EXPECT_EQ(md::sum<double>(x), expected);
        static_cast<void>(md::sum(x, last, out));
        EXPECT_EQ(out(0), expected);
        static_cast<void>(md::max(x, last, out));
        EXPECT_EQ(out(0), expected);
    });
}

TEST(ReductionContract, NegativeZeroInitialSurvivesEmptyAndNegativeZeros) {
    // NumPy 2.3.5. Constant evaluation preserves IEEE signed zeros even when
    // the runtime optimizer is allowed to ignore the sign of zero.
    constexpr auto signs = [](int n) {
        const auto x = md::full<double>(n, -0.);
        return std::bit_cast<std::uint64_t>(md::sum(x, -0.)) ==
                   std::bit_cast<std::uint64_t>(-0.) &&
               std::bit_cast<std::uint64_t>(md::sum(x)) == 0;
    };
    static_assert(signs(0) && signs(1) && signs(8) && signs(129));
}
} // namespace
