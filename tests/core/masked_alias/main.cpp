/**
 * @file
 * @brief Masked snapshots must skip indeterminate, excluded inputs.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;
using Row = md::extents<std::size_t, 2>;
using Matrix = md::extents<std::size_t, 2, 2>;
constexpr auto rows = std::index_sequence<0>{};
constexpr md::tensor<int, Matrix> mask{{1, 0, 1, 1}};

// Leave excluded elements indeterminate in constant evaluation so even a
// speculative read fails the static_assert. Use sentinels at runtime.
template <md::AliasMode mode> constexpr bool shifted_add() {
    int a[4], b[3];
    a[0] = 1;
    a[2] = 3;
    a[3] = 4;
    b[0] = 6;
    b[2] = 9;
    if (!std::is_constant_evaluated()) {
        a[1] = b[1] = -99;
    }
    using Shape = md::dims<1>;
    const md::mdspan<int, Shape> x(a, 3), y(b, 3), out(a + 1, 3);
    const md::tensor<int, md::extents<std::size_t, 3>> where{{1, 0, 1}};

    static_cast<void>(md::add(x, y, md::with_alias_mode<mode>(out), where));
    return a[0] == 1 && a[1] == 7 && a[2] == 3 && a[3] == 12;
}

TEST(MaskedAlias, ShiftedDynamicAdd) {
    static_assert(shifted_add<md::AliasMode::AUTO>());
    static_assert(shifted_add<md::AliasMode::ALWAYS_COPY>());
    EXPECT_TRUE(shifted_add<md::AliasMode::AUTO>());
    EXPECT_TRUE(shifted_add<md::AliasMode::ALWAYS_COPY>());
}

constexpr bool broadcast_copy() {
    using Source = md::extents<std::size_t, 3>;
    using Target = md::extents<std::size_t, 2, 3>;
    int a[6];
    a[1] = 3;
    a[3] = 7;
    if (!std::is_constant_evaluated()) {
        a[2] = -99;
    }
    const md::mdspan<int, Source> src(a + 1);
    const md::mdspan<int, Target> out(a);
    const md::tensor<int, Target> where{{1, 0, 0, 0, 0, 1}};

    // Each live source element is needed in only one of the two rows.
    md::copyto(out, src, where);
    return a[0] == 3 && a[1] == 3 && a[3] == 7 && a[5] == 7;
}

TEST(MaskedAlias, BroadcastSourceAcrossLargerMask) {
    static_assert(broadcast_copy());
    EXPECT_TRUE(broadcast_copy());
}

constexpr bool sum_with_initial() {
    int a[4];
    if (!std::is_constant_evaluated()) {
        a[1] = -99;
    }
    a[0] = 2;
    a[2] = 3;
    a[3] = 4;
    const md::mdspan<int, Matrix> in(a);
    const md::mdspan<int, Row> out(a + 2);

    static_cast<void>(md::sum<int>(in, rows, out, 5, mask));
    return out(0) == 10 && out(1) == 9;
}

TEST(MaskedAlias, SumBeforeInitialFill) {
    static_assert(sum_with_initial());
    EXPECT_TRUE(sum_with_initial());
}

constexpr bool logical_all() {
    bool a[4];
    if (!std::is_constant_evaluated()) {
        a[1] = false;
    }
    a[0] = true;
    a[2] = false;
    a[3] = true;
    const md::mdspan<bool, Matrix> in(a);
    const md::mdspan<bool, Row> out(a + 2);

    static_cast<void>(md::all(in, rows, md::always_copy(out), mask));
    return !out(0) && out(1);
}

TEST(MaskedAlias, LogicalReductionWithExplicitOutput) {
    static_assert(logical_all());
    EXPECT_TRUE(logical_all());
}

template <bool maximum> constexpr bool nan_extreme() {
    double a[4];
    if (!std::is_constant_evaluated()) {
        a[1] = -99;
    }
    a[0] = 2;
    a[2] = 3;
    a[3] = 4;
    const md::mdspan<double, Matrix> in(a);
    const md::mdspan<double, Row> out(a + 2);

    if constexpr (maximum) {
        static_cast<void>(md::nanmax(in, rows, out, std::nullopt, mask));
    } else {
        static_cast<void>(md::nanmin(in, rows, out, std::nullopt, mask));
    }
    return out(0) == (maximum ? 3 : 2) && out(1) == 4;
}

TEST(MaskedAlias, NanPrepassSkipsExcludedValues) {
    static_assert(nan_extreme<false>() && nan_extreme<true>());
    EXPECT_TRUE(nan_extreme<false>());
    EXPECT_TRUE(nan_extreme<true>());
}
} // namespace
