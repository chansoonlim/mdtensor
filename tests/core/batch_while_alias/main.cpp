/**
 * @file
 * @brief Overlap protection and early exit for custom batch kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/logic/allclose.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#endif

namespace {
namespace md = mdtensor;
using md::AliasMode;
using E = md::extents<std::size_t, 3>;
using Row = md::tensor<int, E>;
using View = md::mdspan<int, E>;
constexpr auto flags = std::integer_sequence<bool, true, false>{};
constexpr auto split = std::integer_sequence<bool, true, false, false>{};

constexpr bool shifted_escape() {
    int data[] = {1, 2, 3, 4};
    int calls = 0;
    const bool complete = md::core::batch_while(
        [&](const int &in, int &out) {
            out = in + 10;
            return ++calls < 2;
        },
        flags, View(data, E{}), View(data + 1, E{}));

    return !complete && calls == 2 && data[0] == 1 && data[1] == 11 &&
           data[2] == 12 && data[3] == 4;
}

TEST(BatchWhileAlias, ShiftedInputAndUnvisitedTail) {
    static_assert(shifted_escape());
    EXPECT_TRUE(shifted_escape());
}

TEST(BatchWhileAlias, InferOnlyConstElementsAsInputs) {
    int data[] = {1, 2, 3, 4};
    const View writable(data, E{}), out(data + 1, E{});
    const md::mdspan<const int, E> input(data, E{});
    int calls = 0;
    const auto copy = [&](const int &x, int &y) {
        ++calls;
        y = x;
        return true;
    };

    EXPECT_THROW(md::core::batch(copy, writable, out), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::core::batch_while(copy, writable, out)),
                 std::invalid_argument);
    EXPECT_EQ(calls, 0);

    md::core::batch(copy, input, out);
    EXPECT_MD_EQ(out, (Row{{1, 2, 3}}));
    for (int i = 0; i < 4; i++) {
        data[i] = i + 1;
    }
    EXPECT_TRUE(md::core::batch_while(copy, input, out));
    EXPECT_MD_EQ(out, (Row{{1, 2, 3}}));
}

TEST(BatchWhileAlias, OutputBatchShapeIsCheckedBeforeCallingKernel) {
    const auto in = md::ones<int>(3);
    auto out = md::full<int>(1, 42);
    int calls = 0;
    const auto visit = [&](int, int &) {
        ++calls;
        return true;
    };
    EXPECT_THROW(md::core::batch(visit, flags, in, out), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(
                     md::core::batch_while(visit, flags, in, md::noalias(out))),
                 std::invalid_argument);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(out(0), 42);
}

TEST(BatchWhileAlias, EmptyBatchStopsBeforeSlicingOuterDimensions) {
    // An outer traversal would exceed the default constexpr step limit.
    constexpr md::mdspan<const int, md::dims<2>> a(nullptr, 1000000, 0);
    constexpr md::mdspan<const int, md::extents<std::size_t, 1000000, 0>> b(
        nullptr);
    static_assert(md::array_equal(a, b));
    static_assert(md::array_equiv(a, 0));
    static_assert(md::allclose(b, 1));
    constexpr md::mdspan<const int, md::dims<2>> mismatch(nullptr, 2, 0);
    static_assert(!md::array_equal(a, mismatch));
    static_assert(!md::array_equiv(a, mismatch));
    EXPECT_THROW((void)md::allclose(a, mismatch), std::invalid_argument);
}

TEST(BatchWhileAlias, EmptyKernelAxesStillVisitEveryRow) {
    const md::mdspan<const int, md::dims<2>> input(nullptr, 3, 0);
    int calls = 0;
    EXPECT_TRUE(md::core::batch_while(
        [&](const auto &row) {
            ++calls;
            return row.empty();
        },
        std::index_sequence<1>{}, std::integer_sequence<bool, true>{}, input));
    EXPECT_EQ(calls, 3);
}

TEST(BatchWhileAlias, BroadcastInputPreservedAcrossRows) {
    using Matrix = md::tensor<int, md::extents<std::size_t, 2, 3>>;
    Matrix a{{1, 2, 3, 4, 5, 6}};
    auto src = md::submdspan(a, 0, md::full_extent);
    const bool complete = md::core::batch_while(
        [](const int &value, int &out) {
            out = value + 10;
            return true;
        },
        flags, src, a);
    ASSERT_TRUE(complete);
    EXPECT_MD_EQ(a, (Matrix{{11, 12, 13, 11, 12, 13}}));
}

TEST(BatchWhileAlias, PreserveLaterBatchesForRankedKernel) {
    using Shape = md::extents<std::size_t, 2, 2>;
    using Matrix = md::mdspan<int, Shape>;
    int data[] = {1, 2, 3, 4, 5, 6};
    const Matrix src(data, Shape{}), dst(data + 2, Shape{});
    const bool complete = md::core::batch_while(
        [](const auto &row, const auto &out) {
            out(0) = row(1);
            out(1) = row(0);
            return true;
        },
        std::index_sequence<1, 1>{}, flags, src, dst);
    ASSERT_TRUE(complete);
    const md::tensor<int, Shape> expected{{2, 1, 4, 3}};
    EXPECT_MD_EQ(dst, expected);
}

TEST(BatchWhileAlias, CheckEveryOutputBeforeFirstWrite) {
    const Row x{{1, 2, 3}};
    int data[] = {4, 5, 6, 7};
    View a(data, E{}), b(data + 1, E{});
    bool called = false;
    const auto kernel = [&](const int &, int &, int &) {
        called = true;
        return false;
    };
    EXPECT_THROW(
        static_cast<void>(md::core::batch_while(kernel, split, x, a, b)),
        std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::core::batch_while(
                     kernel, split, x, md::always_copy(a), b)),
                 std::invalid_argument);
    EXPECT_FALSE(called);
}

TEST(BatchWhileAlias, OverlapWithLastOutput) {
    int data[] = {1, 2, 3, 4};
    Row first{};
    const bool complete = md::core::batch_while(
        [](const int &in, int &a, int &b) {
            a = in;
            b = -in;
            return true;
        },
        split, View(data, E{}), first, View(data + 1, E{}));
    ASSERT_TRUE(complete);
    EXPECT_MD_EQ(first, (Row{{1, 2, 3}}));
    EXPECT_MD_EQ(View(data + 1, E{}), (Row{{-1, -2, -3}}));
}

TEST(BatchWhileAlias, InPlaceKernelReadsAfterWriting) {
    const auto update = [](const int &in, int &out) {
        out = 0;
        out += in;
        return true;
    };
    const Row expected{{1, 2, 3}};
    Row x = expected, y = expected;

    md::core::batch(update, flags, x, x);
    EXPECT_TRUE(md::core::batch_while(update, flags, y, y));
    EXPECT_MD_EQ(x, expected);
    EXPECT_MD_EQ(y, expected);
}

template <AliasMode mode> void check_policy() {
    const Row x{{1, 2, 3}};
    Row dst{};
    std::size_t i = 0;
    const auto copy = [&](const int &value, int &out) {
        EXPECT_EQ(&value == &x(i), mode != AliasMode::ALWAYS_COPY);
        i++;
        out = value;
        return true;
    };
    EXPECT_TRUE(md::core::batch_while<mode>(copy, flags, x, dst));
    EXPECT_EQ(i, 3u);
    EXPECT_MD_EQ(dst, x);

    i = 0;
    EXPECT_TRUE(md::core::batch_while(copy, std::index_sequence<0, 0>{}, flags,
                                      x, md::with_alias_mode<mode>(dst)));
    EXPECT_EQ(i, 3u);
}

TEST(BatchWhileAlias, ExplicitModesAndOutputTags) {
    check_policy<AliasMode::AUTO>();
    check_policy<AliasMode::NO_ALIAS>();
    check_policy<AliasMode::ALWAYS_COPY>();
}
} // namespace
