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
#include "mdtensor/math/sqrt.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(Sqrt, SmallIntegersUseAtLeastFloat) {
    // NumPy 2.3.5 defaults to float16 here. Use its explicit float32 result,
    // without requiring a non-standard half type or rounding via float16.
    const md::tensor<std::uint8_t, md::extents<std::size_t, 1>> x{{2}};
    const auto y = md::sqrt(x);
    static_assert(std::is_same_v<typename decltype(y)::value_type, float>);
    EXPECT_FLOAT_EQ(y(0), 1.41421354f);
}

TEST(run_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{{1, 4, 9}, md::dims<1>{3}};
    const auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{{1, 2, 3}};
    ASSERT_MD_ALLCLOSE(x_sqrt, expected);
}

TEST(run_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    const auto x = md::tensor<value_t, md::dims<1>>{
        {4, -1, std::numeric_limits<value_t>::infinity()}, md::dims<1>{3}};
    const auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 3>> expected{
        {2, std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()}};
    ASSERT_MD_ALLCLOSE(x_sqrt, expected, 1e-05, 1e-08, true);
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{{1, 4, 9}};
    constexpr auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{{1, 2, 3}};
    STATIC_ASSERT_MD_ALLCLOSE(x_sqrt, expected);
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto x = md::tensor<value_t, md::extents<index_t, 3>>{
        {4, -1, std::numeric_limits<value_t>::infinity()}};
    constexpr auto x_sqrt = md::sqrt(x);

    std::cout << "x_sqrt: " << md::to_string(x_sqrt) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 3>> expected{
        {2, std::numeric_limits<value_t>::quiet_NaN(),
         std::numeric_limits<value_t>::infinity()}};
    STATIC_ASSERT_MD_ALLCLOSE(x_sqrt, expected, 1e-05, 1e-08, true);
}

namespace {
template <typename D, typename In, typename Out = std::nullopt_t>
concept can_sqrt = requires(const In &in, Out &&out) {
    md::sqrt<D>(in, std::forward<Out>(out));
};

TEST(SqrtDtype, ExplicitDtypeRequiresFloatingPoint) {
    // NumPy 2.3.5, np.sqrt(int32(2), dtype=int32) raises TypeError.
    static_assert(!can_sqrt<std::int32_t, int>);
    static_assert(!can_sqrt<bool, double>);
    static_assert(can_sqrt<void, std::int32_t>);
    static_assert(can_sqrt<float, double>);
    static_assert(std::is_same_v<decltype(md::sqrt(std::int32_t{2})), double>);
    static_assert(md::sqrt<double>(2) > 1.4);
    EXPECT_DOUBLE_EQ(md::sqrt<double>(2), 1.4142135623730951);
}

TEST(SqrtDtype, ConstrainsStorageUsingTheFloatingResult) {
    static_assert(!can_sqrt<std::nullptr_t, int>);
    static_assert(!can_sqrt<void, std::int32_t, std::int32_t &>);
    static_assert(!can_sqrt<void, std::int32_t, float &>);
    static_assert(!can_sqrt<void, float, const double &>);
    static_assert(can_sqrt<float, double, double &>);
    double wide = 0.;
    static_cast<void>(md::sqrt<float>(2., md::always_copy(wide)));
    EXPECT_EQ(wide, static_cast<double>(md::sqrt<float>(2.)));
}
} // namespace
