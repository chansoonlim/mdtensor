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
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;

    auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
    const auto B = md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

    md::copyto(A, B);

    const md::tensor<value_t, md::extents<std::size_t, 3>> expected{{1, 2, 3}};
    EXPECT_MD_EQ(A, expected);
}

TEST(run_time, 2) {
    using value_t = double;

    auto A =
        md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4, 5, 6}, md::dims<2>{2, 3}};
    const auto B =
        md::tensor<value_t, md::dims<2>>{{4, 5, 6, 7, 8, 9}, md::dims<2>{2, 3}};

    md::copyto(A, B);

    const md::tensor<value_t, md::extents<std::size_t, 2, 3>> expected{
        {4, 5, 6, 7, 8, 9}};
    EXPECT_MD_EQ(A, expected);
}

TEST(compile_time, 1) {
    using value_t = double;

    static_assert([] {
        auto A = md::tensor<value_t, md::dims<1>>{{4, 5, 6}, md::dims<1>{3}};
        const auto B =
            md::tensor<value_t, md::dims<1>>{{1, 2, 3}, md::dims<1>{3}};

        md::copyto(A, B);

        constexpr md::tensor<value_t, md::extents<std::size_t, 3>> expected{
            {1, 2, 3}};
        return md_test::equal(A, expected);
    }());
}

TEST(compile_time, 2) {
    using value_t = double;

    static_assert([] {
        auto A = md::tensor<value_t, md::dims<2>>{{1, 2, 3, 4, 5, 6},
                                                  md::dims<2>{2, 3}};
        const auto B = md::tensor<value_t, md::dims<2>>{{4, 5, 6, 7, 8, 9},
                                                        md::dims<2>{2, 3}};

        md::copyto(A, B);

        constexpr md::tensor<value_t, md::extents<std::size_t, 2, 3>> expected{
            {4, 5, 6, 7, 8, 9}};
        return md_test::equal(A, expected);
    }());
}

namespace {
template <typename D, typename Dst, typename Src,
          typename Mask = std::nullopt_t>
concept can_copyto = requires(Dst &&dst, const Src &src, const Mask &mask) {
    md::copyto<D>(std::forward<Dst>(dst), src, mask);
};

template <class Dst, class Src>
concept can_copy_with_policy = requires(Dst &&dst, const Src &src) {
    md::copyto(md::exec::fast, std::forward<Dst>(dst), src);
};

constexpr bool singleton_source() {
    using S = md::extents<std::size_t, 1, 1, 3>;
    using D = md::extents<std::size_t, 3>;
    int data[]{1, 2, 3, 9};
    const md::mdspan<int, S> src(data);
    const md::mdspan<int, D> dst(data + 1);
    md::copyto(dst, src);
    if (data[1] != 1 || data[2] != 2 || data[3] != 3)
        return false;

    const int values[]{4, 5, 6};
    const md::mdspan<const int, md::dims<2>> dynamic(values, 1, 3);
    const md::tensor<bool, D> mask{{true, false, true}};
    md::copyto(md::noalias(dst), dynamic, mask);
    int scalar = 9;
    const md::mdspan<const int, md::dims<2>> one(values, 1, 1);
    md::copyto(md::always_copy(scalar), one);
    return scalar == 4 && data[1] == 4 && data[2] == 2 && data[3] == 6;
}

TEST(CopytoShape, SourceOnlyLeadingSingletons) {
    using Row = md::tensor<int, md::extents<std::size_t, 3>>;
    using One = md::tensor<int, md::extents<std::size_t, 1, 3>>;
    using Two = md::tensor<int, md::extents<std::size_t, 2, 3>>;
    using Short = md::tensor<int, md::extents<std::size_t, 1, 2>>;
    static_assert(can_copyto<void, Row &, One>);
    static_assert(!can_copyto<void, Row &, Two>);
    static_assert(!can_copyto<void, Row &, Short>);
    static_assert(!can_copyto<void, Row &, Row, One>);
    static_assert(can_copy_with_policy<Row &, One>);
    static_assert(!can_copy_with_policy<Row &, Two>);
    static_assert(!can_copy_with_policy<const Row &, One>);
    static_assert(singleton_source());
    EXPECT_TRUE(singleton_source());
}

TEST(CopytoShape, TrimKeepsStridesAndEmptyViews) {
    using Layout = md::core::stdex::layout_stride;
    const int data[]{1, 9, 2, 9, 3};
    const md::mdspan<const int, md::dims<2>, Layout> row{
        data, Layout::mapping{md::dims<2>{1, 3}, std::array{6, 2}}};
    md::tensor<int, md::dims<1>> out{{0, 0, 0}, 3};
    md::copyto(out, row);
    EXPECT_EQ(out(0), 1);
    EXPECT_EQ(out(1), 2);
    EXPECT_EQ(out(2), 3);

    const md::mdspan<const int, md::dims<2>> empty(data, 1, 0);
    const md::mdspan<int, md::dims<1>> dst(out.data(), 0);
    md::copyto(dst, empty);
    EXPECT_THROW(md::copyto(dst, row), std::invalid_argument);
}

TEST(CopytoShape, DynamicMismatchBeforeWriting) {
    const int data[]{1, 2, 3, 4, 5, 6};
    using Source = md::mdspan<const int, md::dims<2>>;
    md::tensor<int, md::dims<1>> out{{7, 8, 9}, 3};
    EXPECT_THROW(md::copyto(out, Source(data, 0, 3)), std::invalid_argument);
    EXPECT_THROW(md::copyto(out, Source(data, 2, 3)), std::invalid_argument);
    EXPECT_THROW(md::copyto(out, Source(data, 1, 2)), std::invalid_argument);
    EXPECT_EQ(out(0), 7);
    EXPECT_EQ(out(1), 8);
    EXPECT_EQ(out(2), 9);
}

TEST(CopytoDtype, DirectConversionAndExplicitIntermediate) {
    using Row = md::tensor<std::int32_t, md::extents<std::size_t, 2>>;
    // NumPy 2.3.5, copyto(int32, float64) rejects the default same_kind cast.
    static_assert(!can_copyto<void, Row &, double>);
    static_assert(!can_copyto<void, unsigned &, int>);
    static_assert(!can_copyto<void, bool &, int>);
    static_assert(can_copyto<void, float &, double>);
    static_assert(can_copyto<void, std::int8_t &, unsigned>);
    static_assert(can_copyto<void, std::uint8_t &, bool>);
    static_assert(can_copyto<std::int32_t, Row &, double>);
    using Tagged = decltype(md::noalias(std::declval<Row &>()));
    static_assert(!can_copyto<void, Tagged, double>);
    static_assert(!can_copyto<void, const Row &, double>);
    static_assert(!can_copyto<void, Row, int>);
    static_assert(!can_copyto<void, int, int>);
    static_assert(!can_copyto<void, std::nullopt_t, int>);
    static_assert(!can_copyto<std::nullptr_t, Row &, int>);
    static_assert(!can_copyto<void, Row &, int, std::index_sequence<1>>);

    Row out{{-1, -2}};
    const md::tensor<bool, Row::extents_type> mask{{true, false}};
    md::copyto<std::int32_t>(md::noalias(out), 1.75, mask);
    EXPECT_EQ(out(0), 1);
    EXPECT_EQ(out(1), -2);

    double wide = 0.;
    md::copyto<std::int32_t>(wide, -2.75);
    EXPECT_EQ(wide, -2.);
}

TEST(CopytoDtype, MixedIntegerWidthsDoNotRoundThroughDouble) {
    constexpr auto exact = (std::uint64_t{1} << 53) + 1;
    static_assert([] {
        std::int64_t dst = 0;
        md::copyto(dst, std::uint64_t{9007199254740993ULL});
        return dst == 9007199254740993LL;
    }());
    std::int64_t dst = 0;
    md::copyto(md::always_copy(dst), exact);
    EXPECT_EQ(dst, static_cast<std::int64_t>(exact));
}
} // namespace

namespace {
struct CountedFloat {
    using element_type = const double;
    using reference = double;
    using data_handle_type = const double *;
    using offset_policy = CountedFloat;
    int *reads;
    double access(data_handle_type p, std::size_t i) const {
        ++*reads;
        return p[i];
    }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};

TEST(CopytoDtype, ValidateSelectedValuesBeforeWriting) {
    using E = md::extents<std::size_t, 3>;
    using L = md::core::stdex::layout_right;
    const double values[]{200.25, std::numeric_limits<double>::infinity(),
                          -2.5};
    md::tensor<double, E> dst{{9., 9., 9.}};
    int reads = 0;
    const md::mdspan<const double, E, L, CountedFloat> src{
        values, L::mapping<E>{}, CountedFloat{&reads}};
    EXPECT_THROW(md::copyto<std::int8_t>(dst, src), std::invalid_argument);
    EXPECT_MD_EQ(dst, 9.);
    const md::tensor<bool, E> mask{{true, false, true}};
    reads = 0;
    md::copyto<std::int8_t>(dst, src, mask);
    EXPECT_EQ(reads, 2);
    EXPECT_EQ(dst(0), -56.);
    EXPECT_EQ(dst(1), 9.);
    EXPECT_EQ(dst(2), -2.);
    reads = 0;
    md::copyto<std::int8_t>(md::noalias(dst), src, mask);
    EXPECT_EQ(reads, 2);
    EXPECT_EQ(dst(1), 9.);
    reads = 0;
    md::copyto<std::int8_t>(md::exec::fast, md::always_copy(dst), src, mask);
    EXPECT_EQ(reads, 3);
    EXPECT_EQ(dst(1), 9.);
    const md::mdspan<const double, E> direct(values);
#ifdef MDTENSOR_USE_OPENMP
    EXPECT_THROW(md::copyto<int>(md::exec::openmp, dst, direct),
                 std::invalid_argument);
#else
    EXPECT_THROW(md::copyto<int>(dst, direct), std::invalid_argument);
#endif
    EXPECT_EQ(dst(0), -56.);
}
} // namespace

TEST(CopytoDtype, PreserveTinyFloatingIntermediates) {
    volatile float input = std::numeric_limits<float>::denorm_min();
    const float tiny = input;
    double wide = 0.;
    md::copyto(wide, tiny);
    EXPECT_EQ(wide, 0x1p-149);
    volatile double source = 0x1p-149;
    const double value = source;
    float narrow = 0.f;
    md::copyto(narrow, value);
    EXPECT_EQ(std::bit_cast<std::uint32_t>(narrow), 1u);
    wide = 0.;
    md::copyto<float>(wide, value);
    EXPECT_EQ(wide, 0x1p-149);
}
