/**
 * @file
 * @brief Distinguish all-NaN slices from empty selections in nanmax/nanmin.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#endif

namespace {
namespace md = mdtensor;

template <typename T, std::size_t... shape>
using Tensor = md::tensor<T, md::extents<std::size_t, shape...>>;

constexpr auto last = md::axes<-1>{};
constexpr double missing = std::numeric_limits<double>::quiet_NaN();

// Check the IEEE binary64 representation independently of the library, even
// when fast-math assumes all floating-point comparisons are ordered.
constexpr bool nan_bits(double value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    return (bits & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL;
}

TEST(NanExtrema, MixedSlicesKeepShapeAndDtype) {
    // NumPy 2.3.5, axis=-1, keepdims=True. Compare np.nanmax(x) for
    // float32 x and np.nanmin(x.astype(np.float64)) for the explicit dtype.
    constexpr float q = std::numeric_limits<float>::quiet_NaN();
    const md::tensor<float, md::dims<2>> x{{q, q, q, q, -2, 4, 5, q, q}, 3, 3};
    const auto hi = md::nanmax<void, true>(x, last);
    const auto lo = md::nanmin<double, true>(x, last);
    static_assert(std::is_same_v<typename decltype(hi)::value_type, float>);
    static_assert(std::is_same_v<typename decltype(lo)::value_type, double>);
    static_assert(decltype(hi)::rank() == 2 && decltype(lo)::rank() == 2);
    ASSERT_EQ(hi.extent(0), 3u);
    ASSERT_EQ(lo.extent(0), 3u);
    ASSERT_EQ(hi.extent(1), 1u);
    ASSERT_EQ(lo.extent(1), 1u);
    EXPECT_TRUE(nan_bits(hi(0, 0)));
    EXPECT_TRUE(nan_bits(lo(0, 0)));
    EXPECT_EQ(hi(1, 0), 4.);
    EXPECT_EQ(lo(1, 0), -2.);
    EXPECT_EQ(hi(2, 0), 5.);
    EXPECT_EQ(lo(2, 0), 5.);
}

TEST(NanExtrema, ExtendedPrecisionAcceptsNumericValuesAfterNaN) {
    constexpr auto nan = std::numeric_limits<long double>::quiet_NaN();
    constexpr auto inf = std::numeric_limits<long double>::infinity();
    const Tensor<long double, 4> x{{nan, -2.5L, nan, 3.25L}};
    EXPECT_EQ(md::nanmin(x), -2.5L);
    EXPECT_EQ(md::nanmax(x), 3.25L);
    EXPECT_EQ(md::nanmax(1.25L), 1.25L);
    EXPECT_EQ(md::nanmin(-inf), -inf);
    EXPECT_EQ(md::nanmax(inf), inf);
    EXPECT_TRUE(nan_bits(static_cast<double>(md::nanmax(nan))));
}

TEST(NanExtrema, MultipleAxesKeepInfinitiesAndSkipNaNs) {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto axes = md::axes<0, -1>{};
    constexpr Tensor<double, 2, 2, 2> x{
        {missing, -inf, missing, missing, inf, 4., missing, missing}};
    constexpr auto hi = md::nanmax(x, axes);
    constexpr auto lo = md::nanmin(x, axes);
    static_assert(hi(0) == inf && lo(0) == -inf);
    static_assert(nan_bits(hi(1)) && nan_bits(lo(1)));
}

TEST(NanExtrema, NumericAndNaNInitial) {
    const Tensor<double, 2, 2> x{{missing, missing, 3., -2.}};
    EXPECT_MD_EQ(md::nanmax(x, last, std::nullopt, 4.),
                 (Tensor<double, 2>{{4., 4.}}));
    EXPECT_MD_EQ(md::nanmin(x, last, std::nullopt, 1.),
                 (Tensor<double, 2>{{1., -2.}}));

    const auto hi = md::nanmax(x, last, std::nullopt, missing);
    const auto lo = md::nanmin(x, last, std::nullopt, missing);
    EXPECT_TRUE(nan_bits(hi(0)) && nan_bits(lo(0)));
    EXPECT_EQ(hi(1), 3.);
    EXPECT_EQ(lo(1), -2.);
}

TEST(NanExtrema, SelectedNaNsCountAsANonemptySlice) {
    // mdtensor accepts a mask without an initial if each slice selects data.
    constexpr Tensor<double, 2, 3> x{{missing, -9., missing, 4., 9., 2.}};
    constexpr Tensor<bool, 3> mask{{true, false, true}};
    constexpr auto hi = md::nanmax(x, last, std::nullopt, std::nullopt, mask);
    constexpr auto lo = md::nanmin(x, last, std::nullopt, std::nullopt, mask);
    static_assert(nan_bits(hi(0)) && nan_bits(lo(0)));
    static_assert(hi(1) == 4. && lo(1) == 2.);
    static_assert(nan_bits(md::nanmax(missing)));
    static_assert(nan_bits(md::nanmin(missing)));
}

TEST(NanExtrema, EmptyAxisAndNoOutputSlices) {
    const auto x = md::zeros<double>(md::dims<2>{2, 0});
    EXPECT_THROW(static_cast<void>(md::nanmax(x, last)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmin(x, last)), std::runtime_error);
    EXPECT_MD_EQ(md::nanmax(x, last, std::nullopt, -1.),
                 (Tensor<double, 2>{{-1., -1.}}));
    EXPECT_MD_EQ(md::nanmin(x, last, std::nullopt, 1.),
                 (Tensor<double, 2>{{1., 1.}}));
    EXPECT_TRUE(nan_bits(md::nanmax(x, missing)));
    EXPECT_TRUE(nan_bits(md::nanmin(x, missing)));

    constexpr auto first = md::axes<0>{};
    EXPECT_EQ(md::nanmax(x, first).extent(0), 0u);
    EXPECT_EQ(md::nanmin(x, first).extent(0), 0u);

    const auto both = md::zeros<double>(md::dims<2>{0, 0});
    EXPECT_THROW(static_cast<void>(md::nanmax(both, last)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmin(both, last)), std::runtime_error);
    EXPECT_EQ(md::nanmax(both, last, std::nullopt, 1.).extent(0), 0u);
    EXPECT_EQ(md::nanmin(both, last, std::nullopt, 1.).extent(0), 0u);
}

TEST(NanExtrema, FullyMaskedSliceNeedsInitial) {
    const Tensor<double, 2, 2> x{{missing, missing, 3., -2.}};
    const Tensor<bool, 2, 2> mask{{false, false, true, true}};
    EXPECT_THROW(static_cast<void>(
                     md::nanmax(x, last, std::nullopt, std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_THROW(static_cast<void>(
                     md::nanmin(x, last, std::nullopt, std::nullopt, mask)),
                 std::runtime_error);
    EXPECT_MD_EQ(md::nanmax(x, last, std::nullopt, 0., mask),
                 (Tensor<double, 2>{{0., 3.}}));
    EXPECT_MD_EQ(md::nanmin(x, last, std::nullopt, 0., mask),
                 (Tensor<double, 2>{{0., -2.}}));
}

TEST(NanExtrema, IntegralResultsRequireARepresentableValue) {
    const Tensor<double, 2> x{{missing, missing}};
    EXPECT_THROW(static_cast<void>(md::nanmax<int>(x)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmin<int>(x)), std::runtime_error);
    EXPECT_EQ(md::nanmax<int>(x, 4), 4);
    EXPECT_EQ(md::nanmin<int>(x, 4), 4);
    EXPECT_THROW(static_cast<void>(md::nanmax<int>(x, missing)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::nanmin<int>(x, missing)),
                 std::invalid_argument);

    const auto empty = md::zeros<int>(0);
    EXPECT_THROW(static_cast<void>(md::nanmax(empty)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmin(empty)), std::runtime_error);
    EXPECT_EQ(md::nanmax(empty, -1), -1);
    EXPECT_EQ(md::nanmin(empty, 1), 1);

    const Tensor<int, 2> values{{1, 2}};
    EXPECT_THROW(static_cast<void>(md::nanmax(values, std::nullopt, false)),
                 std::runtime_error);
    EXPECT_THROW(static_cast<void>(md::nanmin(values, std::nullopt, false)),
                 std::runtime_error);
    EXPECT_EQ(md::nanmax(values, -3, false), -3);
    EXPECT_EQ(md::nanmin(values, 3, false), 3);
}

TEST(NanExtrema, RejectsMaskThatWouldExpandInputBeforeWriting) {
    const auto x = md::zeros<double>(md::dims<2>{2, 1});
    const auto mask = md::zeros<bool>(md::dims<2>{2, 3});
    Tensor<double, 2> out{{-1., -2.}};
    EXPECT_THROW(
        static_cast<void>(md::nanmax(x, last, md::noalias(out), 0., mask)),
        std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::nanmin(x, last, out, 0., mask)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, (Tensor<double, 2>{{-1., -2.}}));
}

TEST(NanExtrema, BroadcastMaskSurvivesInitialWriteToSameBuffer) {
    const Tensor<double, 2, 2> x{{2., -5., 4., -8.}};
    constexpr auto first = md::axes<0>{};
    Tensor<double, 2> hi{{1., 0.}}, lo{{0., 1.}};
    static_cast<void>(md::nanmax(x, first, hi, 0., hi));
    static_cast<void>(md::nanmin(x, first, lo, 0., lo));
    EXPECT_MD_EQ(hi, (Tensor<double, 2>{{4., 0.}}));
    EXPECT_MD_EQ(lo, (Tensor<double, 2>{{0., -8.}}));
}

TEST(NanExtrema, StridedInputOverlapsOutput) {
    Tensor<double, 3, 2> x{{missing, 2., missing, -3., missing, 7.}};
    auto out = md::submdspan(x, 2, md::full_extent);
    const auto hi = md::nanmax(md::transpose(x), last, out);
    EXPECT_EQ(hi.data_handle(), out.data_handle());
    EXPECT_TRUE(nan_bits(out(0)));
    EXPECT_EQ(out(1), 7.);

    x(2, 1) = -7.;
    const auto lo = md::nanmin(md::transpose(x), last, md::always_copy(out));
    EXPECT_EQ(lo.data_handle(), out.data_handle());
    EXPECT_TRUE(nan_bits(out(0)));
    EXPECT_EQ(out(1), -7.);
}

TEST(NanExtrema, KeepFirstZeroOnTies) {
    // NumPy's zero sign can vary with the vector reduction order.
    for (auto first : {std::uint64_t{0}, std::uint64_t{1} << 63}) {
        Tensor<double, 17> x{};
        x(0) = std::bit_cast<double>(first);
        for (int i = 1; i < 17; ++i)
            x(i) = std::bit_cast<double>(first ^ (std::uint64_t{1} << 63));
        EXPECT_EQ(std::bit_cast<std::uint64_t>(md::nanmax(x)), first);
        EXPECT_EQ(std::bit_cast<std::uint64_t>(md::nanmin(x)), first);
    }
}
} // namespace
