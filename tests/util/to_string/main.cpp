/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"
#include <limits>

#include <iomanip>
#include <sstream>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/bitwise/left_shift.hpp"
#include "mdtensor/core/core.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = int;

    const value_t a = 2;

    std::cout << "a : " << md::to_string(a) << std::endl;

    EXPECT_EQ(md::to_string(a), "2");
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const value_t value = 2;

    const auto a = md::mdspan<const value_t, md::extents<index_t>>{&value};

    std::cout << "a : " << md::to_string(a) << std::endl;
    std::cout << "a extents : " << md::to_string(a.extents()) << std::endl;
    std::cout << "a rank : " << a.rank() << std::endl;

    EXPECT_EQ(md::to_string(a), "2");
    EXPECT_EQ(md::to_string(a.extents()), "()");
    EXPECT_EQ(a.rank(), 0);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const value_t value = 2;

    const auto a = md::mdspan<const value_t, md::extents<index_t, 1>>{&value};

    std::cout << "a : " << md::to_string(a) << std::endl;
    std::cout << "a extents : " << md::to_string(a.extents()) << std::endl;
    std::cout << "a rank : " << a.rank() << std::endl;

    EXPECT_EQ(md::to_string(a), "[2]");
    EXPECT_EQ(md::to_string(a.extents()), "(1,)");
    EXPECT_EQ(a.rank(), 1);
}

TEST(run_time, 4) {
    const auto a =
        md::tensor<int, md::extents<std::size_t, 2, 1, 2>>{{1, 2, 3, 4}};

    std::cout << "a : " << md::to_string(a) << std::endl;
    std::cout << "a extents : " << md::to_string(a.extents()) << std::endl;
    std::cout << "a rank : " << a.rank() << std::endl;

    EXPECT_EQ(md::to_string(a), "[[[1, 2]], [[3, 4]]]");
    EXPECT_EQ(md::to_string(a.extents()), "(2, 1, 2)");
    EXPECT_EQ(a.rank(), 3);
}

TEST(StreamInsertion, TensorAndExtents) {
    using md::operators::operator<<;
    const md::tensor<int, md::extents<std::size_t, 2, 2>> a{{1, 2, 3, 4}};
    std::ostringstream os;
    auto &result = os << a.extents() << ' ' << a << '\n';

    EXPECT_EQ(&result, &os);
    EXPECT_EQ(os.str(), "(2, 2) [[1, 2], [3, 4]]\n");
}

TEST(StreamInsertion, ScalarViewAndDynamicMask) {
    using namespace md::operators;
    const double value = 1.25;
    const md::mdspan<const double, md::extents<std::size_t>> view{&value};
    const md::tensor<bool, md::dims<1>> mask{{true, false}, 2};

    std::ostringstream os;
    os << std::fixed << std::setprecision(3) << view.extents() << ' ' << view
       << ' ' << mask.extents() << ' ' << mask << ' ' << value;
    EXPECT_EQ(os.str(), "() 1.25 (2,) [true, false] 1.250");
}

TEST(StreamInsertion, CoexistsWithLeftShift) {
    using namespace md::operators;
    const md::tensor<int, md::extents<std::size_t, 2>> a{{1, 3}};
    std::ostringstream os;
    os << (a << 1) << ' ' << (1 << a) << ' ' << (1 << 3);
    EXPECT_EQ(os.str(), "[2, 6] [2, 8] 8");
}

TEST(ToString, PreserveTinyMagnitudesUnderDAZ) {
    md_test::for_each_denormal_mode([] {
        const volatile float f = std::numeric_limits<float>::denorm_min();
        const volatile double d = -std::numeric_limits<double>::denorm_min();
        EXPECT_EQ(md::to_string(float(f)), "1.e-45");
        EXPECT_EQ(md::to_string(double(d)), "-5.e-324");
        const volatile double t = 3 * std::numeric_limits<double>::denorm_min();
        EXPECT_EQ(md::to_string(double(t)), "1.5e-323");
        EXPECT_EQ(md::to_string(-0.0), "-0.");
        EXPECT_EQ(md::to_string(1.25), "1.25");
    });
}
