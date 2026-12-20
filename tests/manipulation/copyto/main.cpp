/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstdint>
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
