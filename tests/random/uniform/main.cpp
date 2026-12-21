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

TEST(Uniform, ExplicitSizeCannotGrow) {
    // NumPy 2.3.5 uniform rejects any expansion of an explicit size.
    using E = md::extents<std::size_t, 3>;
    constexpr md::tensor<int, E> bound{{2, 3, 4}};
    using Engine = md::random::generator::SplitMix64;
    constexpr auto seed = md::random::seed_t{31};
    constexpr auto grid = md::random::uniform<double, Engine>(
        md::extents<std::size_t, 2, 3>{}, bound, bound, std::nullopt, seed);
    static_assert(grid.static_extent(0) == 2 && grid(1, 2) == 4);
    const auto inferred =
        md::random::uniform(md::extents<std::size_t>{}, bound, bound);
    EXPECT_MD_EQ(inferred, bound);
    EXPECT_MD_EQ(md::random::uniform(3, bound, bound), bound);
    EXPECT_THROW(static_cast<void>(md::random::uniform(1, 0, bound)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::random::uniform(2, 0, bound)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::random::uniform(
                     md::extents<std::size_t, 1>{}, 0, bound)),
                 std::invalid_argument);
    md::tensor<double, md::dims<1>> out{{7., 7., 7.}, 3};
    EXPECT_THROW(static_cast<void>(md::random::uniform(1, 0, bound, out)),
                 std::invalid_argument);
    EXPECT_MD_EQ(out, 7.);
    EXPECT_EQ(md::random::uniform(md::dims<2>{0, 3}, 0, bound).size(), 0u);
}

TEST(Uniform, KeepExplicitStaticSingletonWithDynamicBounds) {
    constexpr auto grid = [] {
        double value = 2.;
        md::mdspan<double, md::dims<1>> bound(&value, 1);
        using E = md::extents<std::size_t, 2, 1>;
        using Engine = md::random::generator::SplitMix64;
        return md::random::uniform<double, Engine>(
            E{}, bound, bound, std::nullopt, md::random::seed_t{0});
    }();
    static_assert(grid.rank_dynamic() == 0 && grid.static_extent(1) == 1);
    static_assert(grid(1, 0) == 2.);
    using E = md::extents<std::size_t, 3>;
    const md::tensor<int, E> bound{{1, 2, 3}};
    const auto mixed = md::random::uniform(md::dims<2>{2, 3}, bound, bound);
    static_assert(decltype(mixed)::static_extent(1) == 3);
    EXPECT_EQ(mixed(1, 2), 3.);
}

namespace {
struct IntervalReader {
    using element_type = const int;
    using reference = int;
    using data_handle_type = const int *;
    using offset_policy = IntervalReader;
    int access(data_handle_type, std::size_t) const {
        throw std::runtime_error("unexpected interval read");
    }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(Uniform, ValidateDestinationBeforeReadingIntervals) {
    using E = md::dims<1>;
    using L = md::core::stdex::layout_right;
    int bounds[]{1, 2};
    const md::mdspan<const int, E, L, IntervalReader> src(
        bounds, L::mapping<E>(E{2}), IntervalReader{});
    md::tensor<int, E> integers{{8, 8, 8}, 3};
    md::tensor<double, E> reals{{8., 8., 8.}, 3};
    EXPECT_THROW(static_cast<void>(md::random::uniform(2, 0, src, reals)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::random::randint(2, 0, src, integers)),
                 std::invalid_argument);
    EXPECT_MD_EQ(integers, 8);
    EXPECT_MD_EQ(reals, 8.);
    using Fixed = md::extents<std::size_t, 2, 1>;
    const md::tensor<int, md::extents<std::size_t, 3>> large{{1, 2, 3}};
    md::tensor<double, Fixed> fixed{{8., 8.}};
    EXPECT_THROW(
        static_cast<void>(md::random::uniform(Fixed{}, 0, large, fixed)),
        std::invalid_argument);
    EXPECT_MD_EQ(fixed, 8.);
    const md::tensor<int, md::extents<std::size_t, 1, 3>> higher{{1, 2, 3}};
    EXPECT_THROW(static_cast<void>(
                     md::random::uniform(3, 0, higher, md::always_copy(reals))),
                 std::invalid_argument);
    md::tensor<double, md::extents<std::size_t, 3>> vector{{8., 8., 8.}};
    EXPECT_THROW(static_cast<void>(md::random::uniform(3, 0, higher, vector)),
                 std::invalid_argument);
    EXPECT_MD_EQ(vector, 8.);
    static_cast<void>(md::random::uniform(3, 2., 2., md::noalias(reals)));
    static_cast<void>(md::random::randint(3, 0, 1, md::always_copy(integers)));
    EXPECT_MD_EQ(reals, 2.);
    EXPECT_MD_EQ(integers, 0);
}

TEST(Uniform, PreserveTinyRanges) {
    const auto check = []<class T>() {
        using Engine = md::random::generator::SplitMix64;
        constexpr auto seed = md::random::seed_t{31};
        constexpr T t = std::numeric_limits<T>::min();
        const volatile T a = t;
        const auto regular =
            md::random::uniform<T, Engine>(16, T{1}, T{2}, std::nullopt, seed);
        const auto tiny =
            md::random::uniform<T, Engine>(16, T(a), 2 * a, std::nullopt, seed);
        for (int i = 0; i < 16; ++i)
            EXPECT_EQ(tiny(i) / t, regular(i));
    };
    md_test::for_each_denormal_mode([&] {
        check.template operator()<float>();
        check.template operator()<double>();
    });
}

namespace {
struct OnceReader {
    using element_type = const int;
    using reference = int;
    using data_handle_type = const int *;
    using offset_policy = OnceReader;
    data_handle_type base;
    int *reads;
    int access(data_handle_type p, std::size_t i) const {
        if (++reads[p + i - base] != 1)
            throw std::runtime_error("Repeated bound read");
        return p[i];
    }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(Uniform, ReuseValidatedBounds) {
    using E = md::extents<std::size_t, 2>;
    using L = md::core::stdex::layout_right;
    int bounds[]{1, 1}, reads[2]{};
    const md::mdspan<const int, E, L, OnceReader> hi(bounds, L::mapping<E>{},
                                                     OnceReader{bounds, reads});
    md::tensor<double, E> out{{9, 9}};
    static_cast<void>(md::random::uniform(E{}, 1, hi, md::noalias(out)));
    EXPECT_MD_EQ(out, 1.);
    EXPECT_EQ(reads[0], 1);
    EXPECT_EQ(reads[1], 1);
    reads[0] = reads[1] = 0;
    const auto ints = md::random::randint(md::dims<2>{2, 1}, 0, hi);
    EXPECT_MD_EQ(ints, 0);
    EXPECT_EQ(reads[0], 1);
    EXPECT_EQ(reads[1], 1);
}
