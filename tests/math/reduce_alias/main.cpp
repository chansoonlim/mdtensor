/**
 * @file
 * @brief Reduction inputs must survive writes to a shared destination.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace {
namespace md = mdtensor;

template <typename T, std::size_t... shape>
using tensor = md::tensor<T, md::extents<std::size_t, shape...>>;

constexpr auto rows = md::axes<0>{};

TEST(ReduceAlias, SumIntoUnreadRow) {
    tensor<int, 2, 2> a{{1, 2, 3, 4}};
    auto out = md::submdspan(a, 1, md::full_extent);

    const auto result = md::sum<int>(a, rows, out);

    EXPECT_EQ(result.data_handle(), out.data_handle());
    EXPECT_MD_EQ(a, (tensor<int, 2, 2>{{1, 2, 4, 6}}));
}

TEST(ReduceAlias, BeforeInitialFill) {
    tensor<int, 2, 2> a{{1, 2, 3, 4}};
    auto out = md::submdspan(a, 1, md::full_extent);

    static_cast<void>(md::sum<int>(a, rows, out, a(1, 0)));

    EXPECT_MD_EQ(out, (tensor<int, 2>{{7, 9}}));
}

TEST(ReduceAlias, BroadcastWhereIsOutput) {
    const tensor<int, 2, 2> a{{0, 0, 5, 8}};
    tensor<int, 2> mask{{1, 0}};

    static_cast<void>(md::sum<int>(a, rows, mask, 0, mask));

    EXPECT_MD_EQ(mask, (tensor<int, 2>{{5, 0}}));
}

TEST(ReduceAlias, StridedKeepdims) {
    tensor<int, 2, 2, 2> a{{1, 2, 3, 4, 5, 6, 7, 8}};
    auto out =
        md::submdspan(a, md::slice<1, 2>{}, md::full_extent, md::slice<1, 2>{});

    static_cast<void>(md::sum<int, true>(a, md::axes<0, 2>{}, out));

    EXPECT_MD_EQ(out, (tensor<int, 1, 2, 1>{{14, 22}}));
}

TEST(ReduceAlias, FullReductionIntoLastElement) {
    tensor<int, 3> a{{1, 2, 4}};
    static_cast<void>(md::sum<int>(a, md::axes<>{}, a(2)));
    EXPECT_EQ(a(2), 7);

    tensor<bool, 2> b{{false, true}};
    static_cast<void>(md::all(b, md::axes<>{}, b(1)));
    EXPECT_FALSE(b(1));

    tensor<bool, 2> c{{true, false}};
    static_cast<void>(md::any(c, md::axes<>{}, c(1)));
    EXPECT_TRUE(c(1));
}

TEST(ReduceAlias, ExtremaIntoUnreadRow) {
    tensor<int, 2, 2> a{{1, 4, 3, 2}};
    auto b = a;
    const auto hi = md::max(a, rows, md::submdspan(a, 1, md::full_extent));
    const auto lo = md::min(b, rows, md::submdspan(b, 1, md::full_extent));

    EXPECT_MD_EQ(hi, (tensor<int, 2>{{3, 4}}));
    EXPECT_MD_EQ(lo, (tensor<int, 2>{{1, 2}}));
}

TEST(ReduceAlias, NanExtremaIntoUnreadRow) {
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    tensor<double, 3, 2> a{{1, 4, nan, nan, 3, 2}};
    auto b = a;
    auto hi = md::submdspan(a, 2, md::full_extent);
    auto lo = md::submdspan(b, 2, md::full_extent);

    static_cast<void>(md::nanmax(a, rows, md::always_copy(hi)));
    static_cast<void>(md::nanmin(b, rows, lo));

    EXPECT_MD_EQ(hi, (tensor<double, 2>{{3, 4}}));
    EXPECT_MD_EQ(lo, (tensor<double, 2>{{1, 2}}));
}

TEST(ReduceAlias, LogicalIntoUnreadRow) {
    tensor<bool, 2, 2> a{{false, true, true, false}};
    auto b = a;
    auto both = md::submdspan(a, 1, md::full_extent);
    auto either = md::submdspan(b, 1, md::full_extent);

    static_cast<void>(md::all(a, rows, both));
    static_cast<void>(md::any(b, rows, either));

    EXPECT_MD_EQ(both, (tensor<bool, 2>{{false, false}}));
    EXPECT_MD_EQ(either, (tensor<bool, 2>{{true, true}}));
}

TEST(ReduceAlias, EmptyInput) {
    const auto a = md::zeros<int>(md::dims<2>{0, 2});
    tensor<int, 2> out{{4, 5}};

    static_cast<void>(md::sum<int>(a, rows, out, 3));
    EXPECT_MD_EQ(out, (tensor<int, 2>{{3, 3}}));

    static_cast<void>(md::sum<int>(a, rows, out));
    EXPECT_MD_EQ(out, (tensor<int, 2>{{0, 0}}));
}

TEST(ReduceAlias, ExplicitModes) {
    tensor<int, 2, 2> a{{1, 2, 3, 4}};
    auto row = md::submdspan(a, 1, md::full_extent);
    tensor<int, 2> out{};

    static_cast<void>(md::sum<int>(a, rows, md::noalias(out)));
    static_cast<void>(
        md::sum<int, false, md::Backend::NATIVE, md::AliasMode::ALWAYS_COPY>(
            a, rows, row));

    EXPECT_MD_EQ(out, (tensor<int, 2>{{4, 6}}));
    EXPECT_MD_EQ(row, out);

    const tensor<bool, 2, 2> b{{true, false, true, true}};
    tensor<bool, 2> mask{};
    static_cast<void>(md::all(b, rows, md::always_copy(mask)));
    EXPECT_MD_EQ(mask, (tensor<bool, 2>{{true, false}}));
    static_cast<void>(
        md::any<false, md::Backend::NATIVE, md::AliasMode::NO_ALIAS>(b, rows,
                                                                     mask));
    EXPECT_MD_EQ(mask, (tensor<bool, 2>{{true, true}}));
}

#ifdef MDTENSOR_USE_OPENMP
TEST(ReduceAlias, ParallelStridedOutputsShareInputMaskAndSeed) {
    constexpr auto backend = md::Backend::OPENMP;
    tensor<int, 2, 3, 2> x{{1, 2, 3, 4, 5, 6, 7, 8, 0, 10, 11, 12}};
    auto out =
        md::submdspan(x, md::slice<1, 2>{}, md::full_extent, md::slice<0, 1>{});
    auto mask = md::submdspan(x, 1, 1, md::full_extent);
    // The first output supplies the seed and the second controls selection
    // for all three slices. Only the odd-indexed elements are selected.
    static_cast<void>(md::sum<int, true, backend>(x, md::axes<-1, 0>{}, out,
                                                  out(0, 0, 0), mask));
    EXPECT_MD_EQ(out, (tensor<int, 1, 3, 1>{{17, 21, 25}}));
}

TEST(ReduceAlias, ParallelExtremaRejectBeforeWritingAnySlice) {
    constexpr auto backend = md::Backend::OPENMP;
    tensor<int, 2, 3> x{{1, 2, 3, 4, 5, 6}};
    auto out = md::submdspan(x, 1, md::full_extent);
    const tensor<bool, 2, 3> mask{{true, true, false, true, false, false}};
    EXPECT_THROW(static_cast<void>(md::min<int, false, backend>(
                     x, rows, out, std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_MD_EQ(out, (tensor<int, 3>{{4, 5, 6}}));
    EXPECT_THROW(static_cast<void>(md::max<int, false, backend>(
                     x, rows, out, std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_MD_EQ(out, (tensor<int, 3>{{4, 5, 6}}));
}

TEST(ReduceAlias, ParallelSharedInputAndMask) {
    auto a = md::ones<int>(md::dims<2>{3, 128});
    auto out = md::submdspan(a, 2, md::full_extent);
    out(2) = 0;

    static_cast<void>(
        md::sum<int, false, md::Backend::OPENMP>(a, rows, out, 0, out));

    for (std::size_t i = 0; i < out.extent(0); i++) {
        EXPECT_EQ(out(i), i == 2 ? 0 : 3);
    }
}
#endif

} // namespace
