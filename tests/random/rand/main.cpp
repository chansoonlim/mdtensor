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
#include <random>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/random/generator/splitmix64.hpp"
#include "mdtensor/random/generator/wrapper.hpp"
#include "mdtensor/random/rand.hpp"
#include "mdtensor/random/randint.hpp"
#include "mdtensor/random/seed.hpp"
#include "mdtensor/random/uniform.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    const auto out = md::random::rand<value_t>(md::dims<2>{3, 2});

    EXPECT_TRUE(
        md::is_same_extents(out.extents(), md::extents<index_t, 3, 2>{}));
    EXPECT_MD_NE(out, out(0, 0));

    // NOTE: out changes every runtime.
    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(run_time, 2) {
    using value_t = double;

    const auto out1 = md::random::rand<value_t>(md::dims<2>{3, 2});
    const auto out2 = md::random::rand<value_t>(md::dims<2>{3, 2});

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;

    EXPECT_MD_NE(out1, out2);
}

TEST(run_time, 3) {
    const auto out = md::random::rand();

    static_assert(std::is_floating_point_v<std::remove_cvref_t<decltype(out)>>);

    // NOTE: out changes every runtime.
    std::cout << md::to_string(out) << std::endl;
}

TEST(compile_time, 1) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out =
        md::random::rand<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 3, 2>{}, std::nullopt, md::random::seed_t{0});

    static_assert(
        md::is_same_extents(out.extents(), md::extents<index_t, 3, 2>{}));
    STATIC_ASSERT_MD_NE(out, out(0, 0));

    // NOTE: out looks like random, but is deterministic due to the fixed seed.
    std::cout << "out: " << md::to_string(out) << std::endl;
}

TEST(compile_time, 2) {
    using value_t = double;
    using index_t = std::size_t;

    constexpr auto out1 =
        md::random::rand<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 3, 2>{}, std::nullopt, md::random::seed_t{0});
    constexpr auto out2 =
        md::random::rand<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 3, 2>{}, std::nullopt, md::random::seed_t{0});
    constexpr auto out3 =
        md::random::rand<value_t, md::random::generator::SplitMix64>(
            md::extents<index_t, 3, 2>{}, std::nullopt, md::random::seed_t{1});

    std::cout << "out1: " << md::to_string(out1) << std::endl;
    std::cout << "out2: " << md::to_string(out2) << std::endl;
    std::cout << "out3: " << md::to_string(out3) << std::endl;

    STATIC_ASSERT_MD_EQ(out1, out2);
    STATIC_ASSERT_MD_NE(out1, out3);
}

TEST(compile_time, 3) {
    using value_t = double;

    const auto out =
        md::random::rand<value_t, md::random::generator::SplitMix64>(
            md::extents<std::uint8_t>{}, std::nullopt, md::random::seed_t{0});

    static_assert(std::is_floating_point_v<std::remove_cvref_t<decltype(out)>>);

    // NOTE: out looks like random, but is deterministic due to the fixed seed.
    std::cout << md::to_string(out) << std::endl;
}

namespace {

TEST(RandomEngine, SeedUsesTheEngineResultWidth) {
    // An actual uint32_t result exercises narrowing on hosts whose
    // mt19937::result_type (uint_fast32_t) can represent a full seed.
    using Engine =
        std::linear_congruential_engine<std::uint32_t, 48271, 0, 2147483647>;
    constexpr md::random::seed_t low{42}, high{(std::uint64_t{1} << 32) + 42};
    const auto values = [](auto seed) {
        return md::random::rand<float, Engine>(16, std::nullopt, seed);
    };
    const auto integers = [](auto seed) {
        return md::random::randint<int, Engine>(16, 0, 7, std::nullopt, seed);
    };
    const auto scaled = [](auto seed) {
        return md::random::uniform<double, Engine>(16, -1., 1., std::nullopt,
                                                   seed);
    };
    EXPECT_MD_EQ(values(high), values(low));
    EXPECT_MD_NE(values(high), values(md::random::seed_t{43}));
    EXPECT_MD_EQ(integers(high), integers(low));
    EXPECT_MD_EQ(scaled(high), scaled(low));

    std::mt19937_64 ref{high.value};
    const auto wide =
        md::random::rand<double, std::mt19937_64>(16, std::nullopt, high);
    for (std::size_t i = 0; i < wide.size(); ++i)
        EXPECT_EQ(wide(i), static_cast<double>(ref() >> 11) * 0x1p-53);
}

TEST(RandomEngine, Mt19937Uses32BitsPerDraw) {
    const auto seed = md::random::seed_t{42};
    const auto bits = md::random::randint<std::int32_t, std::mt19937>(
        16, 0, 2, std::nullopt, seed);
    const auto floats =
        md::random::rand<float, std::mt19937>(16, std::nullopt, seed);
    const auto doubles =
        md::random::rand<double, std::mt19937>(16, std::nullopt, seed);
    const auto scaled = md::random::uniform<double, std::mt19937>(
        16, -1., 1., std::nullopt, seed);
    std::mt19937 ref32{42}, ref53{42};
    for (std::size_t i = 0; i < bits.size(); i++) {
        const auto raw = ref32();
        EXPECT_EQ(bits(i), static_cast<int>(raw & 1u));
        EXPECT_EQ(floats(i), static_cast<float>(raw >> 8) * 0x1p-24f);

        const auto high = ref53();
        const auto low = ref53() >> 11;
        const auto sample = high * 0x1p-32 + low * 0x1p-53;
        EXPECT_EQ(doubles(i), sample);
        EXPECT_EQ(scaled(i), 2. * sample - 1.);
    }
}

// Five possible raw results. Discard 11, then normalize [7, 10] to two bits.
struct FiveValues {
    using result_type = std::uint32_t;
    result_type state;
    static constexpr result_type min() { return 7; }
    static constexpr result_type max() { return 11; }
    constexpr result_type operator()() {
        const auto current = state;
        state = state == max() ? min() : state + 1;
        return current;
    }
};

TEST(RandomEngine, NonzeroMinimumAndIncompleteRange) {
    using Wrapper = md::random::generator::EngineWrapper<FiveValues>;
    static_assert(Wrapper::bits_per_draw == 2);
    static_assert([] {
        Wrapper engine{11};
        return engine.get<std::uint8_t>() == 0xe4 && !engine.get<bool>() &&
               !engine.get<bool>() && engine.get<bool>() && engine.get<bool>();
    }());
}

TEST(RandomEngine, FullWidthStreamIsPreserved) {
    std::mt19937_64 ref{42};
    md::random::generator::EngineWrapper<std::mt19937_64> engine{42};
    EXPECT_EQ(engine.get<std::uint64_t>(), ref());
    EXPECT_EQ(engine.get<std::uint32_t>(), ref() >> 32);
    EXPECT_EQ(engine.get<bool>(), (ref() >> 63) != 0);
}

} // namespace
