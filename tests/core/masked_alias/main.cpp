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
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#include "mdtensor/math/absolute.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;
using Row = md::extents<std::size_t, 2>;
using Matrix = md::extents<std::size_t, 2, 2>;
constexpr auto rows = md::axes<0>{};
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

struct CheckedReader {
    using reference = int;
    using data_handle_type = const int *;
    using offset_policy = CheckedReader;
    using element_type = const int;

    const int *excluded;
    std::size_t *reads;
    constexpr int access(const int *p, std::size_t i) const {
        ++*reads;
        if (p + i == excluded)
            throw std::runtime_error("excluded element read");
        return p[i];
    }
    constexpr const int *offset(const int *p, std::size_t i) const {
        return p + i;
    }
};

constexpr auto checked(const int *p, auto shape, const int *excluded,
                       std::size_t &reads) {
    using Layout = md::core::stdex::layout_right;
    using E = decltype(shape);
    return md::mdspan<const int, E, Layout, CheckedReader>{
        p, Layout::mapping<E>{shape}, CheckedReader{excluded, &reads}};
}

template <md::AliasMode mode> constexpr bool selected_inputs() {
    using Source = md::extents<std::size_t, 1, 3>;
    using Target = md::extents<std::size_t, 2, 3>;
    const int data[]{-2, -4, -6};
    std::size_t reads = 0;
    const auto in = checked(data, Source{}, data + 1, reads);
    const md::tensor<int, Target> where{{1, 0, 0, 1, 0, 1}};
    md::tensor<int, Target> out{{9, 9, 9, 9, 9, 9}};
    const auto dst = md::with_alias_mode<mode>(out);
    md::copyto(dst, in, where);
    if (out(0, 0) != -2 || out(0, 1) != 9 || out(0, 2) != 9 ||
        out(1, 0) != -2 || out(1, 1) != 9 || out(1, 2) != -6)
        return false;

    static_cast<void>(md::absolute(in, dst, where));
    if (out(0, 0) != 2 || out(0, 1) != 9 || out(0, 2) != 9 || out(1, 0) != 2 ||
        out(1, 1) != 9 || out(1, 2) != 6)
        return false;
    // AUTO stages each distinct selected coordinate once per operation.
    if (mode == md::AliasMode::AUTO && reads != 4)
        return false;

    const auto scalar = checked(data, md::extents<std::size_t>{}, data, reads);
    const md::tensor<int, Row> none{{0, 0}};
    md::tensor<int, Row> row{{8, 7}};
    static_cast<void>(
        md::absolute(scalar, md::with_alias_mode<mode>(row), none));
    return row(0) == 8 && row(1) == 7;
}

TEST(MaskedAlias, CustomReadsFollowBroadcastSelection) {
    static_assert(selected_inputs<md::AliasMode::AUTO>());
    static_assert(selected_inputs<md::AliasMode::NO_ALIAS>());
    EXPECT_TRUE(selected_inputs<md::AliasMode::AUTO>());
    EXPECT_TRUE(selected_inputs<md::AliasMode::NO_ALIAS>());
}

constexpr bool excluded_scalar() {
    int value;
    if (!std::is_constant_evaluated())
        value = 42;
    const md::mdspan<int, md::extents<std::size_t>> scalar(&value);
    const md::tensor<int, Row> none{{0, 0}};
    md::tensor<int, Row> out{{8, 9}};
    static_cast<void>(md::absolute(scalar, out, none));
    static_cast<void>(md::absolute(scalar, md::noalias(out), none));
    return out(0) == 8 && out(1) == 9;
}

TEST(MaskedAlias, ExcludedDirectScalarNeedsNoValue) {
    static_assert(excluded_scalar());
    EXPECT_TRUE(excluded_scalar());
}

constexpr bool no_scalar_reads() {
    using Scalar = md::extents<std::size_t>;
    using Empty = md::extents<std::size_t, 0>;
    int value;
    bool mask;
    if (!std::is_constant_evaluated()) {
        value = 42;
        mask = true;
    }
    const md::mdspan<int, Scalar> scalar(&value);
    const md::mdspan<bool, Scalar> where(&mask);
    const md::tensor<int, Empty> empty{};
    // No output is supplied. Check shape and access, never the contents
    // of a result at a masked-off position.
    static_cast<void>(md::absolute(scalar, std::nullopt, false));
    int out = 9;
    static_cast<void>(md::absolute(scalar, md::always_copy(out), false));
    return out == 9 && md::add(scalar, empty).size() == 0 &&
           md::add(empty, scalar, std::nullopt, where).size() == 0;
}

TEST(MaskedAlias, OmittedOutputAndEmptyResultSkipScalarReads) {
    static_assert(no_scalar_reads());
    EXPECT_TRUE(no_scalar_reads());
}

// Inspect the staged mapping directly. A complete dense copy would produce
// identical values while needlessly reserving one slot per output element.
constexpr bool repeated_alias() {
    md::tensor<int, Matrix> out{{1, 9, 3, 4}};
    const auto repeated = md::core::broadcast_to(out(0, 0), Matrix{});
    bool compact = false;
    const auto inspect = [&](const auto &src, const auto &dst) {
        compact = src.data_handle() != dst.data_handle() &&
                  src.mapping().required_span_size() == 1;
    };
    md::core::detail::with_safe_ios<true, md::AliasMode::AUTO>(
        std::integer_sequence<bool, true, false>{}, inspect, repeated, out);
    static_cast<void>(md::add(repeated, 1, out, mask));
    return compact && out(0, 0) == 2 && out(0, 1) == 9 && out(1, 0) == 2 &&
           out(1, 1) == 2;
}

TEST(MaskedAlias, SingleRepeatedAddressNeedsOneSnapshotValue) {
    static_assert(repeated_alias());
    EXPECT_TRUE(repeated_alias());
}

constexpr bool custom_mask_once() {
    const int values[]{2, 3}, choices[]{0, 1};
    std::size_t reads = 0, masks = 0;
    const auto in = checked(values, Row{}, values, reads);
    const auto where = checked(choices, Row{}, nullptr, masks);
    md::tensor<int, Row> out{{9, 9}};
    static_cast<void>(md::add(in, in, out, where));
    return out(0) == 9 && out(1) == 6 && reads == 2 && masks == 2;
}

TEST(MaskedAlias, CustomMaskStagedOnceForAllInputs) {
    static_assert(custom_mask_once());
    EXPECT_TRUE(custom_mask_once());
}

TEST(MaskedAlias, CustomAccessAfterValidationAndExplicitSnapshot) {
    const int data[]{-2, -4, -6};
    std::size_t reads = 0;
    const auto in = checked(data, md::dims<1>{3}, data, reads);
    const md::tensor<int, Row> none{{0, 0}};
    md::tensor<int, Row> out{{8, 7}};
    EXPECT_THROW(md::copyto(out, in, none), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::absolute(in, out, none)),
                 std::invalid_argument);
    EXPECT_EQ(reads, 0u);
    const auto row = checked(data, Row{}, data, reads);
    EXPECT_THROW(md::copyto(md::always_copy(out), row, none),
                 std::runtime_error);
    EXPECT_THROW(
        static_cast<void>(md::absolute(row, md::always_copy(out), none)),
        std::runtime_error);
    EXPECT_EQ(out(0), 8);
    EXPECT_EQ(out(1), 7);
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
