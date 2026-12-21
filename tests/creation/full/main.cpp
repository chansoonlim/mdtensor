/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/creation.hpp"
#include "mdtensor/util/fill.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(run_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    const auto x =
        md::full(md::dims<2>{2, 2}, std::numeric_limits<value_t>::infinity());

    std::cout << "x: " << md::to_string(x) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity()}};
    EXPECT_MD_EQ(x, expected);
}

TEST(run_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x = md::full(md::dims<2>{2, 2}, 10);

    std::cout << "x: " << md::to_string(x) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {10, 10, 10, 10}};
    EXPECT_MD_EQ(x, expected);
}

TEST(run_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    const auto x =
        md::full(md::dims<2>{2, 2},
                 md::tensor<value_t, md::dims<1>>{{1, 2}, md::dims<1>{2}});

    std::cout << "x: " << md::to_string(x) << std::endl;

    const md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 2, 1, 2}};
    EXPECT_MD_EQ(x, expected);
}

TEST(compile_time, 1) {
    using value_t = float;
    using index_t = std::size_t;

    constexpr auto x = md::full(md::extents<index_t, 2, 2>{},
                                std::numeric_limits<value_t>::infinity());

    std::cout << "x: " << md::to_string(x) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity(),
         std::numeric_limits<value_t>::infinity()}};
    STATIC_ASSERT_MD_EQ(x, expected);
}

TEST(compile_time, 2) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x = md::full(md::extents<index_t, 2, 2>{}, 10);

    std::cout << "x: " << md::to_string(x) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {10, 10, 10, 10}};
    STATIC_ASSERT_MD_EQ(x, expected);
}

TEST(compile_time, 3) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto x =
        md::full(md::extents<index_t, 2, 2>{},
                 md::tensor<value_t, md::extents<index_t, 2>>{{1, 2}});

    std::cout << "x: " << md::to_string(x) << std::endl;

    constexpr md::tensor<value_t, md::extents<index_t, 2, 2>> expected{
        {1, 2, 1, 2}};
    STATIC_ASSERT_MD_EQ(x, expected);
}

TEST(FullDtype, CastsToRequestedTypeBeforeWiderOutput) {
    const md::tensor<double, md::dims<1>> values{{-2.75, 1.75}, 2};
    auto out = md::zeros<double>(2);
    static_cast<void>(md::full<int>(out.extents(), values, out));
    EXPECT_EQ(out(0), -2.);
    EXPECT_EQ(out(1), 1.);
    static_cast<void>(md::full<float>(out.extents(), 16777217., out));
    EXPECT_EQ(out(0), 16777216.);
    EXPECT_EQ(out(1), 16777216.);
}

namespace {
struct CountedValue {
    using element_type = const int;
    using reference = int;
    using data_handle_type = const int *;
    using offset_policy = CountedValue;
    int *reads;
    int access(data_handle_type p, std::size_t i) const {
        ++*reads;
        return p[i];
    }
    auto offset(data_handle_type p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(FullShape, SourceSingletonsAndValidationBeforeAccess) {
    // NumPy 2.3.5 full((3,), [[1,2,3]]) gives [1,2,3].
    int data[]{1, 2, 3, 4};
    const md::mdspan<const int, md::dims<2>> row(data, 1, 3);
    const md::mdspan<int, md::dims<1>> out(data + 1, 3);
    static_cast<void>(md::full(3, row, out));
    EXPECT_EQ(data[1], 1);
    EXPECT_EQ(data[2], 2);
    EXPECT_EQ(data[3], 3);

    using E = md::dims<1>;
    using L = md::core::stdex::layout_right;
    using View = md::mdspan<const int, E, L, CountedValue>;
    int reads = 0;
    const View two(data, L::mapping<E>(E{2}), CountedValue{&reads});
    const View one(data, L::mapping<E>(E{1}), CountedValue{&reads});
    EXPECT_THROW(static_cast<void>(md::full(3, two, out)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::full(3, two)), std::invalid_argument);
    const md::mdspan<int, E> empty(data, 0);
    static_cast<void>(md::full(0, one, empty));
    EXPECT_EQ(reads, 0);
}

namespace {
template <class T> concept FullShapeArg = requires(T t) {
    md::full(md::exec::fast, t, 1);
};
template <class T> concept FillTarget = requires(T &t) {
    md::fill(md::exec::native, t, 1);
};
template <class T> concept CopyDtype = requires {
    md::copy<T>(md::exec::balanced, 1);
};
static_assert(FullShapeArg<unsigned> && !FullShapeArg<md::Policy<>>);
static_assert(FillTarget<int> && !FillTarget<md::Policy<>>);
static_assert(CopyDtype<double> && !CopyDtype<md::Policy<>>);
} // namespace

TEST(CreationPolicy, KeepStaticShapeAndTaggedDestinations) {
    constexpr auto run = [](auto policy) {
        using E = md::extents<std::size_t, 3>;
        constexpr auto row = md::linspace<3, 0, int>(policy, 1, 3);
        static_assert(std::same_as<decltype(row), const md::tensor<int, E>>);
        auto out = md::zeros_like(policy, row);
        static_cast<void>(md::full(policy, E{}, row, md::noalias(out)));
        if (out(0) != 1 || out(2) != 3)
            return false;
        static_cast<void>(md::full_like(policy, row, out(1),
                                        md::always_copy(out)));
        if (out(0) != 2 || out(2) != 2)
            return false;
        const auto copy = md::copy<double>(policy, out);
        md::fill(policy, md::noalias(out), 0);
        return copy(1) == 2. && out(1) == 0 &&
               md::ones_like(policy, out)(0) == 1 &&
               md::eye<3, int>(policy, -1)(1, 0) == 1;
    };
    static_assert(run(md::exec::fast));
    EXPECT_TRUE(run(md::exec::balanced.on<md::Backend::NATIVE>()));
    EXPECT_TRUE(run(md::exec::accurate));
}
