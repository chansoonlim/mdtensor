/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/logic/isnan.hpp"
#include "mdtensor/math/sign.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    const auto a = md::tensor<value_t, md::dims<1>>{{-5, 4.5}, md::dims<1>{2}};

    const auto a_sign = md::sign(a);

    std::cout << "a_sign: " << md::to_string(a_sign) << std::endl;

    const md::tensor<int, md::extents<index_t, 2>> expected{{-1, 1}};
    ASSERT_MD_EQ(a_sign, expected);
}

TEST(run_time, 2) { ASSERT_EQ(md::sign(0), 0); }

TEST(compile_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    constexpr auto a = md::tensor<value_t, md::extents<index_t, 2>>{{-5, 4.5}};

    constexpr auto a_sign = md::sign(a);

    std::cout << "a_sign: " << md::to_string(a_sign) << std::endl;

    constexpr md::tensor<int, md::extents<index_t, 2>> expected{{-1, 1}};
    STATIC_ASSERT_MD_EQ(a_sign, expected);
}

TEST(compile_time, 2) { static_assert(md::sign(0) == 0); }

// NumPy 2.3.5: np.sign on float32/float64 maps both signed zeros to +0.
TEST(Sign, FloatingDtypeAndSpecialValues) {
    constexpr auto check = []<typename T>() {
        using bits_t =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        const auto inf = std::numeric_limits<T>::infinity();
        const auto nan = std::numeric_limits<T>::quiet_NaN();
        const md::tensor<T, md::extents<std::size_t, 7>> x{
            {-inf, T{-0.25}, T{-0.0}, T{0.0}, T{0.125}, inf, nan}};
        const auto y = md::sign(x);
        static_assert(std::is_same_v<typename decltype(y)::value_type, T>);
        return y(0) == -1 && y(1) == -1 && std::bit_cast<bits_t>(y(2)) == 0 &&
               std::bit_cast<bits_t>(y(3)) == 0 && y(4) == 1 && y(5) == 1 &&
               md::isnan(y(6));
    };
    static_assert(check.template operator()<float>());
    static_assert(check.template operator()<double>());
    EXPECT_TRUE(check.template operator()<float>());
    EXPECT_TRUE(check.template operator()<double>());
    static_assert(std::is_same_v<decltype(md::sign(1.L)), long double>);
    constexpr auto nan = std::numeric_limits<long double>::quiet_NaN();
    EXPECT_TRUE(md::isnan(md::sign(nan)));
    EXPECT_FALSE(md::isnan(std::numeric_limits<long double>::infinity()));
}

TEST(Sign, MaskPreservesWiderOutput) {
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const md::tensor<float, md::dims<1>> x{{nan, nan, -0.5f, 0.25f}, 4};
    const md::tensor<bool, md::dims<1>> mask{{true, false, false, true}, 4};
    md::tensor<double, md::dims<1>> out{{7., 8., 9., 10.}, 4};
    const auto result = md::sign(x, out, mask);
    EXPECT_EQ(result.data_handle(), md::to_mdspan(out).data_handle());
    EXPECT_TRUE(md::isnan(out(0)));
    EXPECT_EQ(out(1), 8.);
    EXPECT_EQ(out(2), 9.);
    EXPECT_EQ(out(3), 1.);
}

TEST(Sign, PreservesIntegralDefaultsAndExplicitDtypes) {
    static_assert(std::is_same_v<decltype(md::sign(true)), std::int8_t>);
    static_assert(std::is_same_v<decltype(md::sign(42)), std::int8_t>);
    static_assert(std::is_same_v<decltype(md::sign(42u)), std::int8_t>);
    static_assert(std::is_same_v<decltype(md::sign<void>(42)), int>);
    static_assert(std::is_same_v<decltype(md::sign<double>(0.5f)), double>);
    static_assert(std::is_same_v<decltype(md::sign<int>(-0.5)), int>);
    static_assert(md::sign<int>(-0.5) == -1);
    constexpr auto nan = std::numeric_limits<float>::quiet_NaN();
    static_assert(md::sign<std::int8_t>(nan) == 0);
    static_assert(md::isnan(md::sign<double>(nan)));
}
