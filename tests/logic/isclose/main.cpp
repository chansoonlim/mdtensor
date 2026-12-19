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
#include <limits>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/array_equal.hpp"
#include "mdtensor/logic/isclose.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-7}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-8}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.00001e10, 1e-9}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e10, 1e-8}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1.0001e10, 1e-9}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{false, true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 5) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 1e-08, std::nullopt, true);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-8, 1e-7}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 7) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-100, 1e-7}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{0, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 0);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{
        {false, false}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 8) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-10, 1e-10}, md::dims<1>{2}};
    const auto b = md::tensor<value_t, md::dims<1>>{{1e-20, 0}, md::dims<1>{2}};
    const auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(run_time, 9) {
    using value_t = double;
    using index_t = std::size_t;

    const auto a =
        md::tensor<value_t, md::dims<1>>{{1e-10, 1e-10}, md::dims<1>{2}};
    const auto b =
        md::tensor<value_t, md::dims<1>>{{1e-20, 0.999999e-10}, md::dims<1>{2}};
    const auto c = md::isclose(a, b, 1e-05, 0);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{false, true}};
    EXPECT_MD_EQ(c, expected);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-7}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-8}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.00001e10, 1e-9}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e10, 1e-8}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1.0001e10, 1e-9}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{false, true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 4) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 5) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{
        {1, std::numeric_limits<value_t>::quiet_NaN()}};
    constexpr auto c = md::isclose(a, b, 1e-05, 1e-08, std::nullopt, true);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 6) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-8, 1e-7}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{0, 0}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 7) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-100, 1e-7}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{0, 0}};
    constexpr auto c = md::isclose(a, b, 1e-05, 0);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{
        {false, false}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 8) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-10, 1e-10}};
    constexpr auto b = md::tensor<value_t, md::extents<index_t, 2>>{{1e-20, 0}};
    constexpr auto c = md::isclose(a, b);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{true, true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(compile_time, 9) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto a =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-10, 1e-10}};
    constexpr auto b =
        md::tensor<value_t, md::extents<index_t, 2>>{{1e-20, 0.999999e-10}};
    constexpr auto c = md::isclose(a, b, 1e-05, 0);

    constexpr md::tensor<bool, md::extents<index_t, 2>> expected{{false, true}};
    STATIC_ASSERT_MD_EQ(c, expected);
}

TEST(IsCloseInteger, BooleanToleranceAndOverlappingOutput) {
    static_assert(md::isclose(false, true, 0u, 1u));
    static_assert(md::isclose(true, false, 0u, 1u));
    static_assert(!md::isclose(false, true, 0u, 0u));

    auto x = md::zeros<bool>(2);
    const auto y = md::ones<bool>(2);
    static_cast<void>(md::isclose(x, y, 0u, 1u, x));
    EXPECT_MD_EQ(x, y);
}

TEST(IsCloseInteger, MixedSignsAndExtremeValues) {
    constexpr auto hi = std::numeric_limits<std::uint64_t>::max();
    constexpr auto lo = std::numeric_limits<std::int64_t>::lowest();
    static_assert(!md::isclose(std::numeric_limits<unsigned>::max(), -1));
    static_assert(md::isclose(hi, hi - 1, 0., 0.));
    static_assert(md::isclose(hi, hi - 1, 0., 1.));
    static_assert(!md::isclose(lo, hi, 0u, hi));
    static_assert(md::isclose(lo, hi, 2u, 0u));
    static_assert(md::isclose(hi, lo, 3u, 0u));
    static_assert(!md::isclose(hi, lo, 2u, 0u));
}

TEST(IsClose, MixedIntegerAndFloatingPoint) {
    constexpr std::int32_t x = (1 << 24) + 1;
    constexpr std::int64_t y = (std::int64_t{1} << 53) + 1;
    static_assert(!md::isclose(x, 0x1p24f, 0., 0.));
    static_assert(!md::isclose(0x1p24f, x, 0., 0.5));
    static_assert(md::isclose(x, 0x1p24f, 0., 1.));
    static_assert(md::isclose(y, 0x1p53, 0., 0.));
    static_assert(md::isclose(0x1p53, y, 0., 0.5));
    static_assert(md::isclose(y, 0x1p53, 0., 1.));
}

TEST(IsCloseInteger, FloatingToleranceAtIntegerBoundary) {
    constexpr auto n = std::int64_t{1} << 53;
    constexpr auto hi = std::numeric_limits<std::uint64_t>::max();
    // NumPy converts the reference to float64 even at zero tolerance.
    static_assert(!md::array_equal(n + 1, n));
    static_assert(md::isclose(n + 1, n, 0, 0));
    static_assert(!md::isclose(n + 2, n, 0, 0));
    static_assert(md::isclose(n + 1, 0, 0, n));
    static_assert(!md::isclose(n + 2, 0, 0, n));
    static_assert(md::isclose(n + 1, 0, 0., n));
    static_assert(md::isclose(n + 1, 0, 0., 0x1p53));
    static_assert(md::isclose(n, 0, 0., 0x1p53));
    static_assert(md::isclose(hi, -1, 0., hi));
    static_assert(md::isclose(hi - 1, -1, 0., hi));
    static_assert(md::isclose(hi, -2, 0., 0x1p64));
    static_assert(md::isclose(-1, 0x1p53, 0., n));
    static_assert(md::isclose(hi, 0x1p64, 0., 0.5));
    static_assert(md::isclose(hi, 0x1p64, 0., 1.));
}

TEST(IsCloseInteger, RelativeToleranceAtIntegerBoundary) {
    constexpr auto n = std::numeric_limits<std::int64_t>::max() - 2;
    constexpr auto x = static_cast<std::uint64_t>(n) * 2 + 1;
    // Distance exceeds 3*n by one, even though both round to the same value.
    static_assert(md::isclose(x, -n, 3, 0));
    static_assert(md::isclose(x, -n, 3., 0.));
    static_assert(md::isclose(x, -n, 3., 1.));
    static_assert(md::isclose(-(n / 2) - 1, n, 1.5, 0.));

    // The stored double 0.3 is just below 3/10. Multiplication alone
    // rounds the threshold up to the observed integer distance.
    constexpr std::int64_t ref = 2950741774321840LL;
    constexpr std::int64_t val = 2065519242025288LL;
    static_assert(md::isclose(val, ref, 0.3, 0.));
    EXPECT_TRUE(md::isclose(val, ref, 0.3, 0.));
}

TEST(IsClose, RoundedDistanceAndRelativeTolerance) {
    static_assert(md::isclose(7, 10., 0.3, 0.));
    static_assert(md::isclose(7., 10., 0.3, 0.));
    static_assert(!md::isclose(10., 7, 0.3, 0.));
    static_assert(md::isclose(std::int64_t{3000000000}, -1e-8, 0., 3e9));
    static_assert(md::isclose(std::uint32_t{3000000000}, -1e-8, 0., 3e9));
    // The float32 subtraction rounds before comparison with a double.
    static_assert(md::isclose(-1.f, 0x1p24f, 0., 0x1p24));
}

TEST(IsClose, SeparateMultiplyAndAdd) {
    // A fused multiply-add would round the threshold down to 0.6.
    volatile double ref = 3.;
    const double y = ref;
    EXPECT_TRUE(md::isclose(2.4, y, 0.1, 0.3));
    EXPECT_FALSE(md::isclose(2.4, y, 0., 0.6));
}

TEST(IsClose, InfiniteReference) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    static_assert(md::isclose(inf, inf));
    static_assert(!md::isclose(-inf, inf));
    static_assert(!md::isclose(1, inf));
    static_assert(!md::isclose(inf, 1));
}

TEST(IsClose, ConstexprOverflow) {
    constexpr auto hi = std::numeric_limits<double>::max();
    static_assert(!md::isclose(hi, -hi, 0., 0.));
    static_assert(!md::isclose(hi, -hi, 1., 0.));
    // Both sides round to infinity, via multiplication or addition.
    static_assert(md::isclose(hi, -hi, 1.5, 0.));
    static_assert(md::isclose(hi, -hi, 0.5, hi));
    static_assert(!md::isclose(hi, -hi, -2., 0.));

    // The last finite double plus less than half an ULP still rounds
    // to max. At the midpoint it rounds to infinity.
    static_assert(md::isclose(hi, -0x1p969, 0., hi));
    static_assert(!md::isclose(hi, -0x1p970, 0., hi));

    constexpr auto f = std::numeric_limits<float>::max();
    static_assert(md::isclose(-f, f, 2.f, 0.f));
    static_assert(!md::isclose(-f, f, 2., 0.));
}

TEST(IsClose, ConstexprNonFiniteTolerances) {
    constexpr auto inf = std::numeric_limits<double>::infinity();
    constexpr auto nan = std::numeric_limits<double>::quiet_NaN();
    static_assert(!md::isclose(1., 0., inf, 1.));
    static_assert(!md::isclose(1., 2., inf, -inf));
    static_assert(!md::isclose(2., 1., nan, 1.));
    static_assert(md::isclose(1., 1., nan, 0.));
}

TEST(IsClose, Float32DefaultTolerances) {
    // NumPy's default tolerances follow a float32 reference.
    static_assert(md::isclose(25.176252f, 25.176f));
    static_assert(!md::isclose(25.176252f, 25.176f, 1e-5, 1e-8));
}

TEST(IsClose, MdspanAdapters) {
    using shape = md::extents<std::size_t, 2>;
    using mask = md::tensor<bool, shape>;
    struct adapter {
        float data[2];
        auto to_mdspan() { return md::mdspan<float, shape>{data}; }
    };
    adapter b{{25.176f, 25.176f}};
    adapter r{{1e-5f, 0.f}};
    adapter t{{1e-8f, 1.f}};
    constexpr float x = 25.176252f;
    EXPECT_MD_EQ(md::isclose(x, b), (mask{{true, true}}));
    EXPECT_MD_EQ(md::isclose(x, b, r), (mask{{true, false}}));
    EXPECT_MD_EQ(md::isclose(x, b, r, t), (mask{{true, true}}));
}

TEST(IsClose, BroadcastToleranceDtypes) {
    using column = md::extents<std::size_t, 2, 1>;
    using row = md::extents<std::size_t, 2>;
    using result = md::tensor<bool, md::extents<std::size_t, 2, 2>>;
    // Multiplying 0.7f by 10.f rounds to 7 in float32, just below 7 in double.
    const auto r = md::tensor<float, column>{{0.7f, 0.5f}};
    const auto t = md::tensor<double, row>{{0., 2.}};
    const auto r64 = md::tensor<double, column>{{0.7f, 0.5f}};
    const auto t32 = md::tensor<float, row>{{0.f, 2.f}};
    EXPECT_MD_EQ(md::isclose(3.f, 10.f, r, t),
                 (result{{true, true, false, true}}));
    EXPECT_MD_EQ(md::isclose(3.f, 10.f, r64, t32),
                 (result{{false, true, false, true}}));
}

TEST(IsClose, BroadcastInputsToOutput) {
    const auto x = md::ones<int>(1);
    auto out = md::zeros<bool>(2);
    static_cast<void>(md::isclose(x, 1, 0., 0., out));
    EXPECT_TRUE(out(0));
    EXPECT_TRUE(out(1));

    const auto longer = md::ones<int>(3);
    EXPECT_THROW(static_cast<void>(md::isclose(longer, 1, 0., 0., out)),
                 std::invalid_argument);
}

namespace {
template <typename T>
concept can_isclose_to = requires(T &out) {
    md::isclose(1., 1., 0., 0., out);
};

TEST(IsClose, OutputRequiresWritableStorage) {
    using Shape = md::extents<std::size_t, 2>;
    static_assert(can_isclose_to<bool>);
    static_assert(can_isclose_to<md::tensor<bool, Shape>>);
    static_assert(!can_isclose_to<const bool>);
    static_assert(!can_isclose_to<md::mdspan<const bool, Shape>>);
}
} // namespace
