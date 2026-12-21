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
#include "mdtensor/creation/arange.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;
using namespace md::operators;

TEST(run_time, 1) {
    const auto out = md::add(1.0, 4.0);

    std::cout << "out: " << md::to_string(out) << std::endl;

    ASSERT_EQ(out, 5.0);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = md::add(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 2, 4, 3, 5, 7, 6, 8, 10}};
    ASSERT_MD_EQ(out, expected);
}

TEST(run_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x1 = md::reshape(md::arange(9.0), md::dims<2>{3, 3});
    const auto x2 = md::arange(3.0);
    const auto out = x1 + x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 2, 4, 3, 5, 7, 6, 8, 10}};
    ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 1) {
    constexpr auto out = md::add(1.0, 4.0);

    std::cout << "out: " << md::to_string(out) << std::endl;

    static_assert(out == 5.0);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();
    constexpr auto out = md::add(x1, x2);

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 2, 4, 3, 5, 7, 6, 8, 10}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

TEST(compile_time, 3) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x1 =
        md::reshape(md::arange<9, value_t>(), md::extents<index_t, 3, 3>{});
    constexpr auto x2 = md::arange<3, value_t>();
    constexpr auto out = x1 + x2;

    std::cout << "out: " << md::to_string(out) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3, 3>> expected{
        {0, 2, 4, 3, 5, 7, 6, 8, 10}};
    STATIC_ASSERT_MD_EQ(out, expected);
}

namespace {
template <typename D, typename A, typename B, typename Out = std::nullopt_t,
          typename Mask = std::nullopt_t>
concept can_add =
    requires(const A &a, const B &b, Out &&out, const Mask &mask) {
        md::add<D>(a, b, std::forward<Out>(out), mask);
    };

TEST(AddDtype, ExplicitDtypeUsesSameKindInputs) {
    // NumPy 2.3.5, np.add(float64, float64, dtype=int32) raises TypeError.
    static_assert(!can_add<std::int32_t, double, double>);
    static_assert(!can_add<std::int32_t, int, float>);
    static_assert(!can_add<std::int32_t, float, int>);
    static_assert(!can_add<unsigned, int, unsigned>);
    static_assert(!can_add<bool, bool, int>);
    static_assert(!can_add<std::nullptr_t, int, int>);
    static_assert(!can_add<void, int, int, int &, std::index_sequence<0>>);
    static_assert(can_add<std::int8_t, int, std::uint8_t>);
    static_assert(can_add<float, double, int>);
    static_assert(can_add<bool, bool, bool>);
    static_assert(md::add<int>(static_cast<int>(1.7), static_cast<int>(1.7)) ==
                  2);
    EXPECT_EQ(md::add<std::int8_t>(130, 1), -125);
}

TEST(AddDtype, RequiresWritableCompatibleOutput) {
    using Row = md::tensor<float, md::extents<std::size_t, 2>>;
    using Tagged = decltype(md::noalias(std::declval<Row &>()));
    static_assert(can_add<void, Row, float, Row &>);
    static_assert(can_add<void, Row, float, Tagged>);
    static_assert(!can_add<void, Row, double, Row &>);
    static_assert(!can_add<void, Row, double, Tagged>);
    static_assert(!can_add<void, Row, float, const Row &>);
    static_assert(!can_add<void, Row, float, Row>);
    static_assert(!can_add<void, double, double, float &>);
    static_assert(!can_add<void, float, float, const double &>);

    // A double destination cannot recover a value rounded in float32.
    double wide = 0.;
    static_cast<void>(md::add<float>(16777216., 1., md::noalias(wide)));
    EXPECT_EQ(wide, 16777216.);
}
} // namespace
