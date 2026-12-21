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
#include <random>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/full.hpp"
#include "mdtensor/random/generator/splitmix64.hpp"
#include "mdtensor/random/generator/wrapper.hpp"
#include "mdtensor/random/randint.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using index_t = std::size_t;

    const auto out1 = md::random::randint(10, 2);
    const auto out2 = md::random::randint(10, 1);

    EXPECT_TRUE(
        md::is_same_extents(out1.extents(), md::extents<index_t, 10>{}));
    EXPECT_TRUE(
        md::is_same_extents(out2.extents(), md::extents<index_t, 10>{}));

    std::cout << "out1: " << md::to_string(out1) << std::endl; // random
    std::cout << "out2: " << md::to_string(out2) << std::endl; // bounded to 0

    EXPECT_MD_EQ(out2, 0);
}

TEST(run_time, 2) {
    using index_t = std::size_t;

    const auto out = md::random::randint(md::dims<2>{2, 4}, 5);

    EXPECT_TRUE(
        md::is_same_extents(out.extents(), md::extents<index_t, 2, 4>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::random::randint(
        md::extents<index_t>{}, 1,
        md::tensor<value_t, md::dims<1>>{{3, 5, 10}, md::dims<1>{3}});

    EXPECT_TRUE(md::is_same_extents(out.extents(), md::extents<index_t, 3>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(run_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    const auto out = md::random::randint(
        md::extents<index_t>{},
        md::tensor<value_t, md::dims<1>>{{1, 5, 7}, md::dims<1>{3}}, 10);

    EXPECT_TRUE(md::is_same_extents(out.extents(), md::extents<index_t, 3>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(run_time, 5) {
    using value_t = uint8_t;
    using index_t = std::size_t;

    const auto out = md::random::randint<value_t>(
        md::extents<index_t>{},
        md::tensor<value_t, md::dims<1>>{{1, 3, 5, 7}, md::dims<1>{4}},
        md::tensor<value_t, md::dims<2>>{{10, 20}, md::dims<2>{2, 1}});

    EXPECT_TRUE(
        md::is_same_extents(out.extents(), md::extents<index_t, 2, 4>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(compile_time, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto out1 =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 10>{}, 2, std::nullopt, std::nullopt,
            md::random::seed_t{0});
    constexpr auto out2 =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 10>{}, 1, std::nullopt, std::nullopt,
            md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out1.extents(), md::extents<index_t, 10>{}));
    static_assert(
        md::is_same_extents(out2.extents(), md::extents<index_t, 10>{}));

    std::cout << "out1: " << md::to_string(out1) << std::endl; // random
    std::cout << "out2: " << md::to_string(out2) << std::endl; // bounded to 0

    STATIC_ASSERT_MD_EQ(out2, 0);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 2, 4>{}, 5, std::nullopt, std::nullopt,
            md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out.extents(), md::extents<index_t, 2, 4>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t>{}, 1,
            md::tensor<value_t, md::extents<index_t, 3>>{{3, 5, 10}},
            std::nullopt, md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out.extents(), md::extents<index_t, 3>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(compile_time, 4) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t>{},
            md::tensor<value_t, md::extents<index_t, 3>>{{1, 5, 7}}, 10,
            std::nullopt, md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out.extents(), md::extents<index_t, 3>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(compile_time, 5) {
    using value_t = uint8_t;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::randint<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t>{},
            md::tensor<value_t, md::extents<index_t, 4>>{{1, 3, 5, 7}},
            md::tensor<value_t, md::extents<index_t, 2, 1>>{{10, 20}},
            std::nullopt, md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out.extents(), md::extents<index_t, 2, 4>{}));

    std::cout << "out: " << md::to_string(out) << std::endl; // random
}

TEST(BoolRandint, ExclusiveBounds) {
    using Shape = md::extents<std::size_t, 4>;
    using Engine = md::random::generator::SplitMix64;
    constexpr auto seed = md::random::seed_t{0};
    constexpr auto zero = md::random::randint<bool, Engine>(
        Shape{}, 1, std::nullopt, std::nullopt, seed);
    constexpr auto one =
        md::random::randint<bool, Engine>(Shape{}, 1, 2, std::nullopt, seed);
    STATIC_ASSERT_MD_EQ(zero, false);
    STATIC_ASSERT_MD_EQ(one, true);

    md::random::generator::EngineWrapper<Engine> engine{0};
    EXPECT_FALSE(engine.get_bounded<bool>(true));
    EXPECT_FALSE(engine.get_bounded<bool>(false, true));
    EXPECT_MD_NONE(md::random::randint<bool>(8, 0, 1));
    EXPECT_MD_NONE(md::random::randint<bool>(8, std::nullopt, 1));
}

TEST(BoolRandint, BroadcastBounds) {
    const md::tensor<int, md::dims<1>> low{{0, 1}, 2};
    const md::tensor<unsigned, md::dims<1>> high{{1, 2}, 2};
    const auto bits = md::random::randint<bool>(md::dims<2>{3, 2}, low, high);
    for (std::size_t i = 0; i < 3; i++) {
        EXPECT_FALSE(bits(i, 0));
        EXPECT_TRUE(bits(i, 1));
    }
}

TEST(BoolRandint, RejectedBounds) {
    md_test::for_each_denormal_mode([] {
        const volatile double x = std::numeric_limits<double>::denorm_min();
        EXPECT_THROW(static_cast<void>(md::random::randint<bool>(4, x, 1)),
                     std::invalid_argument);
    });
    const std::pair<int, int> invalid[] = {{-1, 1}, {0, 3}, {1, 1}, {1, 0}};
    for (const auto &[low, high] : invalid) {
        EXPECT_THROW(static_cast<void>(md::random::randint<bool>(4, low, high)),
                     std::invalid_argument);
    }
}

TEST(BoolRandint, InvalidBroadcastLeavesOutputUnchanged) {
    const md::tensor<int, md::dims<2>> low{{0, 1}, 2, 1};
    const md::tensor<int, md::dims<1>> high{{2, 1}, 2};
    auto out = md::full<int>(md::dims<2>{2, 2}, 7);
    EXPECT_THROW(static_cast<void>(
                     md::random::randint<bool>(out.extents(), low, high, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, 7);
}

TEST(BoolRandint, UsesActualEngineRange) {
    const auto seed = md::random::seed_t{42};
    const auto bits = md::random::randint<bool, std::mt19937>(
        32, std::nullopt, std::nullopt, std::nullopt, seed);
    const auto bounded =
        md::random::randint<bool, std::mt19937>(32, 0, 2, std::nullopt, seed);
    EXPECT_MD_EQ(bits, bounded);
    std::mt19937 reference{42};
    for (std::size_t i = 0; i < bits.size(); i++) {
        EXPECT_EQ(bits(i), reference() > std::mt19937::max() / 2);
    }
}

TEST(Randint, AllowsExclusiveUpperOneBeyondMaximum) {
    using Shape = md::extents<std::size_t, 8>;
    using Engine = md::random::generator::SplitMix64;
    constexpr auto seed = md::random::seed_t{31};
    constexpr auto u = md::random::randint<std::uint8_t, Engine>(
        Shape{}, 255, 256, std::nullopt, seed);
    constexpr auto s = md::random::randint<std::int8_t, Engine>(
        Shape{}, 127, 128u, std::nullopt, seed);
    STATIC_ASSERT_MD_EQ(u, 255);
    STATIC_ASSERT_MD_EQ(s, 127);
    constexpr auto hi = std::uint64_t{1} << 63;
    const auto top = md::random::randint<std::int64_t>(4, hi - 1, hi);
    EXPECT_MD_EQ(top, std::numeric_limits<std::int64_t>::max());

    const auto full =
        md::random::randint<std::int8_t>(64, -128, 128, std::nullopt, seed);
    const auto all = md::random::randint<std::int8_t>(
        64, std::nullopt, std::nullopt, std::nullopt, seed);
    EXPECT_MD_EQ(full, all);
}

TEST(Randint, InvalidIntervalRejectedBeforeWriting) {
    md::tensor<int, md::dims<1>> high{{256, 257}, 2};
    auto out = md::full<int>(md::dims<1>{2}, 7);
    EXPECT_THROW(
        static_cast<void>(md::random::randint<std::uint8_t>(2, 0, high, out)),
        std::invalid_argument);
    EXPECT_MD_EQ(out, 7);
    EXPECT_THROW(static_cast<void>(md::random::randint<int>(4, 2, 2)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::random::randint<unsigned>(4, -1, 2)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::random::randint<std::uint8_t>(4, 257)),
                 std::invalid_argument);
    md::random::generator::EngineWrapper<> engine;
    EXPECT_THROW(static_cast<void>(engine.get_bounded(0u)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(engine.get_bounded(9, 7)),
                 std::invalid_argument);
}

TEST(Randint, ExplicitSizeUsesBroadcastPrefix) {
    // NumPy 2.3.5 randint fills size in C order from the joint grid.
    // Unit-width intervals check the sequence independently of the PRNG.
    using E = md::extents<std::size_t, 3>;
    using Engine = md::random::generator::SplitMix64;
    constexpr md::tensor<int, E> low{{1, 2, 3}}, high{{2, 3, 4}};
    constexpr auto seed = md::random::seed_t{31};
    constexpr auto one = md::random::randint<int, Engine>(
        md::extents<std::size_t, 1>{}, low, high, std::nullopt, seed);
    static_assert(one.static_extent(0) == 1 && one(0) == 1);
    constexpr auto grid = md::random::randint<int, Engine>(
        md::extents<std::size_t, 4, 1>{}, low, high, std::nullopt, seed);
    static_assert(grid(0, 0) == 1 && grid(1, 0) == 2 && grid(2, 0) == 3 &&
                  grid(3, 0) == 1);
    // A product of small axes still requires a widened index.
    const md::dims<2, std::uint8_t> small{20, 20};
    EXPECT_EQ(md::random::randint(small, 0, 1).size(), 400u);
    const auto x = md::random::randint(1, 0, high);
    ASSERT_EQ(x.size(), 1u);
    EXPECT_LT(x(0), 2);
    EXPECT_EQ(md::random::randint(0, low, high).size(), 0u);
    EXPECT_MD_EQ(md::random::randint(3, low, high), low);
    constexpr md::tensor<int, md::extents<std::size_t, 2>> pair{{1, 2}};
    EXPECT_EQ(md::random::randint(0, pair, high).size(), 0u);
    EXPECT_THROW(static_cast<void>(md::random::randint(2, pair, high)),
                 std::invalid_argument);
    const md::tensor<int, md::dims<1>> empty(md::dims<1>{0});
    EXPECT_THROW(static_cast<void>(md::random::randint(1, 0, empty)),
                 std::invalid_argument);

    md::tensor<int, md::dims<1>> out{{7, 7}, 2};
    EXPECT_THROW(static_cast<void>(md::random::randint(2, low, high, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, 7);
    EXPECT_THROW(static_cast<void>(md::random::randint(1, low, high, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, 7);

    // A strided destination overlaps a future input in the prefix.
    int values[]{1, 2, 3, 9};
    md::mdspan<int, E> src(values);
    using View = md::mdspan<int, md::dims<2>, md::core::stdex::layout_stride>;
    View dst(values + 1, View::mapping_type{md::dims<2>{2, 1},
                                            std::array{2, 1}});
    static_cast<void>(md::random::randint(dst.extents(), src, high, dst));
    EXPECT_EQ(dst(0, 0), 1);
    EXPECT_EQ(dst(1, 0), 2);
}
