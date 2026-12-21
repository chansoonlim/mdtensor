/**
 * @file
 * @brief Alias policies for batches and reductions with multiple outputs.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/creation/eye.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/linspace.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#include "mdtensor/random/rand.hpp"
#include "mdtensor/random/randint.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/random/uniform.hpp"
#include "mdtensor/util/fill.hpp"
#endif

namespace {
namespace md = mdtensor;
using md::AliasMode;
using md::Backend;
using Shape = md::extents<std::size_t, 3>;
using View = md::mdspan<int, Shape>;
using Row = md::tensor<int, Shape>;
constexpr auto flags = std::integer_sequence<bool, true, false, false>{};
constexpr auto split = [](const int &x, int &a, int &b) {
    a = x + 10;
    b = -x;
};

constexpr bool interleaved() {
    md::tensor<int, md::extents<std::size_t, 3, 2>> dst{};
    const Row x{{1, 2, 3}};
    md::core::batch(split, flags, x, md::submdspan(dst, md::full_extent, 0),
                    md::submdspan(dst, md::full_extent, 1));
    return dst(0, 0) == 11 && dst(0, 1) == -1 && dst(2, 0) == 13 &&
           dst(2, 1) == -3;
}

TEST(CoreAlias, TaggedAssignmentChecksBeforeWriting) {
    // Match the portable truncation and modulo policy of copyto<int8_t>.
    static_assert([] {
        using E = md::dims<1>;
        double data[]{1.5, -129., 200.25};
        std::int8_t values[3]{};
        const md::mdspan<double, E> src(data, 3);
        const md::mdspan<std::int8_t, E> dst(values, 3);
        md::always_copy(dst) = src;
        return values[0] == 1 && values[1] == 127 && values[2] == -56;
    }());
    md::tensor<double, Shape> source{{1.5, -129., 200.25}};
    md::tensor<std::int8_t, Shape> out{};
    const auto check = [&](auto dst) {
        source(2) = 200.25;
        dst = source;
        EXPECT_MD_EQ(out, (decltype(out){{1, 127, -56}}));
        for (const double v : {std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity()}) {
            md::fill(out, 9);
            source(2) = v;
            EXPECT_THROW(dst = source, std::invalid_argument);
            EXPECT_MD_EQ(out, 9);
        }
    };
    check(md::noalias(out));
    check(md::always_copy(out));
    check(md::with_alias_mode<md::AliasMode::AUTO>(out));
}

TEST(CoreAlias, DisjointColumnsAreAllowed) {
    static_assert(interleaved());
    EXPECT_TRUE(interleaved());
}

TEST(CoreAlias, SnapshotBothInputsBeforeFirstWrite) {
    int a[] = {1, 2, 3, 4}, b[] = {5, 6, 7, 8};
    md::core::batch(
        [](int &sum, const int &x, int &diff, const int &y) {
            sum = x + y;
            diff = x - y;
        },
        std::integer_sequence<bool, false, true, false, true>{},
        View(a + 1, Shape{}), View(b, Shape{}), View(b + 1, Shape{}),
        View(a, Shape{}));
    EXPECT_MD_EQ(View(a + 1, Shape{}), (Row{{6, 8, 10}}));
    EXPECT_MD_EQ(View(b + 1, Shape{}), (Row{{4, 4, 4}}));
}

TEST(CoreAlias, SharedElementCanBeReadAfterFirstOutputWrite) {
    Row x{{1, 2, 3}}, b{};
    md::core::batch(split, flags, x, x, b);
    EXPECT_MD_EQ(x, (Row{{11, 12, 13}}));
    EXPECT_MD_EQ(b, (Row{{-1, -2, -3}}));
}

TEST(CoreAlias, RejectPartialOutputCollisionBeforeKernel) {
    int dst[] = {1, 2, 3, 4};
    const Row x{{1, 2, 3}};
    bool called = false;
    const auto kernel = [&](auto &&...) { called = true; };
    View a(dst, Shape{}), b(dst + 1, Shape{});
    EXPECT_THROW(md::core::batch(kernel, flags, x, a, b),
                 std::invalid_argument);
    EXPECT_THROW(md::core::batch(kernel, flags, x, a, md::always_copy(b)),
                 std::invalid_argument);
    EXPECT_THROW(
        md::core::reduce(kernel, md::axes<0>{}, flags, x, dst[0], dst[0]),
        std::invalid_argument);
    EXPECT_FALSE(called);
}

TEST(CoreAlias, RejectOverlappingStridedOutputsWithoutInputs) {
    md::tensor<int, md::extents<std::size_t, 4, 2>> x{};
    const auto first = md::submdspan(x, md::slice<0, 3>{}, 0);
    const auto last = md::submdspan(x, md::slice<1, 4>{}, 0);
    constexpr auto outputs = std::integer_sequence<bool, false, false>{};
    EXPECT_THROW(md::core::batch([](int &, int &) {}, outputs, first, last),
                 std::invalid_argument);
}

template <AliasMode mode> void check_policy() {
    const Row x{{1, 2, 3}};
    Row a{}, b{};
    std::size_t i = 0;
    md::core::batch(
        [&](const int &value, int &first, int &second) {
            EXPECT_EQ(&value != &x(i++), mode == AliasMode::ALWAYS_COPY);
            split(value, first, second);
        },
        flags, x, a, md::with_alias_mode<mode>(b));
    EXPECT_EQ(i, 3u);

    i = 0;
    int sum = 0, neg = 0;
    md::core::reduce<false, false, mode>(
        [&](const int &value, int &first, int &second) {
            EXPECT_EQ(&value != &x(i++), mode == AliasMode::ALWAYS_COPY);
            first += value;
            second -= value;
        },
        md::axes<0>{}, std::index_sequence<0, 0, 0>{}, flags, x, sum, neg);
    EXPECT_EQ(i, 3u);
    EXPECT_EQ(sum, 6);
    EXPECT_EQ(neg, -6);
}

TEST(CoreAlias, DisjointInputAddressMatchesPolicy) {
    check_policy<AliasMode::AUTO>();
    check_policy<AliasMode::NO_ALIAS>();
    check_policy<AliasMode::ALWAYS_COPY>();
}

TEST(CoreAlias, ReduceSnapshotsBeforeEscape) {
    Row x{{1, 2, 3}};
    int calls = 0, sum = 0;
    const bool completed = md::core::reduce<false, true>(
        [&](const int &value, int &first, int &second) {
            first += value;
            second = -value;
            return ++calls < 2;
        },
        md::axes<0>{}, flags, x, sum, x(1));
    EXPECT_FALSE(completed);
    EXPECT_EQ(calls, 2);
    EXPECT_EQ(sum, 3);
    EXPECT_EQ(x(1), -2);
}

TEST(CoreAlias, ReduceWithNonzeroKernelRank) {
    md::tensor<int, md::extents<std::size_t, 2, 3>> x{{1, 2, 3, 4, 5, 6}};
    auto dst = md::submdspan(x, 1, md::full_extent);
    Row other{};
    md::core::reduce(
        [](const auto &row, const auto &a, const auto &b) {
            for (std::size_t i = 0; i < 3; i++) {
                a(i) = row(i);
                b(i) += row(i);
            }
        },
        md::axes<0>{}, std::index_sequence<1, 1, 1>{}, flags, x, dst,
        md::always_copy(other));
    EXPECT_MD_EQ(dst, (Row{{4, 5, 6}}));
    EXPECT_MD_EQ(other, (Row{{5, 7, 9}}));
}

TEST(CoreAlias, CreationForwardsOutputTags) {
    md::tensor<double, Shape> a{{4, 0, 2}};
    static_cast<void>(md::linspace<3>(a(2), a(0), true, md::always_copy(a)));
    EXPECT_EQ(a(1), 3);
    EXPECT_EQ(a(2), 4);

    static_cast<void>(md::full(Shape{}, a(1), md::always_copy(a)));
    EXPECT_MD_EQ(a, 3.0);
    Row b{};
    static_cast<void>(md::arange<3>(1, 2, md::noalias(b)));
    EXPECT_MD_EQ(b, (Row{{1, 3, 5}}));

    using E = md::extents<std::size_t, 2, 2>;
    md::tensor<int, E> eye{};
    static_cast<void>(md::eye<int>(2, eye(0, 0), md::always_copy(eye)));
    EXPECT_MD_EQ(eye, (md::eye<2, int>()));
    md::fill(md::always_copy(eye), eye(0, 0));
    EXPECT_MD_EQ(eye, 1);
}

TEST(CoreAlias, RandomForwardsOutputTags) {
    constexpr auto seed = md::random::seed_t{13};
    md::tensor<double, Shape> a{{4, 0, 2}};
    Row b{{4, 0, 2}};
    static_cast<void>(
        md::random::uniform(Shape{}, a(0), 10.0, md::always_copy(a), seed));
    EXPECT_MD_EQ(a,
                 md::random::uniform(Shape{}, 4.0, 10.0, std::nullopt, seed));
    static_cast<void>(
        md::random::randint<int>(Shape{}, b(0), 10, md::always_copy(b), seed));
    EXPECT_MD_EQ(b,
                 md::random::randint<int>(Shape{}, 4, 10, std::nullopt, seed));
    static_cast<void>(md::random::rand(Shape{}, md::noalias(a), seed));
    EXPECT_MD_EQ(a, md::random::rand(Shape{}, std::nullopt, seed));
}

TEST(CoreAlias, CopytoRejectsExpansionOfDestinationBeforeWriting) {
    auto dst = md::full<int>(1, 42);
    const auto larger = md::ones<int>(3);
    const auto check = [&](auto &&out) {
        dst(0) = 42;
        EXPECT_THROW(md::copyto(out, larger), std::invalid_argument);
        EXPECT_EQ(dst(0), 42);
        dst(0) = 42;
        EXPECT_THROW(md::copyto(out, 7, larger), std::invalid_argument);
        EXPECT_EQ(dst(0), 42);
    };
    check(dst);
    check(md::noalias(dst));
    check(md::always_copy(dst));
}

TEST(CoreAlias, CopytoBroadcastsInputsToFixedDestination) {
    using Matrix = md::tensor<int, md::extents<std::size_t, 2, 3>>;
    const Row row{{1, 2, 3}}, mask{{1, 0, 1}};
    Matrix dst{};
    md::copyto(dst, 7);
    md::copyto(md::noalias(dst), row, mask);
    EXPECT_MD_EQ(dst, (Matrix{{1, 7, 3, 1, 7, 3}}));
    md::copyto(md::always_copy(dst), 4, mask);
    EXPECT_MD_EQ(dst, (Matrix{{4, 7, 4, 4, 7, 4}}));
}

TEST(CoreAlias, FillSnapshotsScalarBeforeWriting) {
    if (sizeof(std::uint16_t) != 2) {
        GTEST_SKIP() << "Requires two-byte uint16_t";
    }
    md::tensor<std::uint16_t, Shape> dst{{0x0201, 0, 0}};
    const auto bytes = std::as_bytes(std::span{&dst(0), 1});
    const auto high = bytes.front() == std::byte{2} ? 0 : 1;
    const auto &value = reinterpret_cast<const unsigned char &>(bytes[high]);
    ASSERT_EQ(value, 2);
    // Writing 2 to dst(0) clears the high byte referenced by value.
    md::fill(dst, value);
    EXPECT_MD_EQ(dst, 2);
    dst(0) = 0x0201;
    dst(1) = dst(2) = 0;
    md::fill(md::always_copy(dst), value);
    EXPECT_MD_EQ(dst, 2);
}

#ifdef MDTENSOR_USE_OPENMP
TEST(CoreAlias, ParallelFillWithScalarInDestination) {
    auto dst = md::ones<double>(4096);
    dst(0) = 2;
    md::fill(md::exec::openmp, dst, dst(0));
    EXPECT_MD_EQ(dst, 2.0);
    dst(0) = 3;
    md::fill(md::exec::openmp, md::always_copy(dst), dst(0));
    EXPECT_MD_EQ(dst, 3.0);
}
#endif
} // namespace
