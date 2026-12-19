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
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/random/generator/splitmix64.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/random/uniform.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    const auto out = md::random::uniform(1000, -1, 0);

    std::cout << md::to_string(out) << std::endl;

    EXPECT_MD_GE(out, -1);
    EXPECT_MD_LT(out, 0);
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::uniform<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 1000>{}, -1, 0, std::nullopt,
            md::random::seed_t{0});

    std::cout << md::to_string(out) << std::endl;

    STATIC_ASSERT_MD_GE(out, -1);
    STATIC_ASSERT_MD_LT(out, 0);
}

TEST(Uniform, PrevalidatesFiniteOrderedIntervals) {
    namespace rng = md::random;
    EXPECT_THROW(static_cast<void>(rng::uniform(4, -1e308, 1e308)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rng::uniform(4, 1., 0.)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(rng::uniform(
                     4, 0., std::numeric_limits<double>::infinity())),
                 std::invalid_argument);
    const md::tensor<double, md::dims<1>> hi{
        {2., std::numeric_limits<double>::quiet_NaN()}, 2};
    md::tensor<double, md::dims<1>> out{{7., 7.}, 2};
    EXPECT_THROW(static_cast<void>(rng::uniform(2, 0., hi, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, 7.);
    EXPECT_MD_EQ(rng::uniform(2, 3., 3.), 3.);
}
