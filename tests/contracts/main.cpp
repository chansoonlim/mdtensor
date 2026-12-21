/**
 * @file
 * @brief Register operations once for the shared binary contract tests.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/contracts.hpp"

#include <concepts>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>

#ifndef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor/logic/less.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/math/multiply.hpp"
#endif

namespace {
namespace md = mdtensor;

constexpr auto add = [](auto policy, auto &&...args) {
    return md::add(policy, std::forward<decltype(args)>(args)...);
};
constexpr auto multiply = [](auto policy, auto &&...args) {
    return md::multiply(policy, std::forward<decltype(args)>(args)...);
};
constexpr auto less = [](auto policy, auto &&...args) {
    return md::less(policy, std::forward<decltype(args)>(args)...);
};
constexpr auto mixed_less = [](int x, unsigned y) {
    return x < 0 || static_cast<unsigned>(x) < y;
};

using Contracts = ::testing::Types<
    md_test::binary_contract<int, int, int, add, std::plus<>{}>,
    md_test::binary_contract<double, float, double, add, std::plus<>{}>,
    md_test::binary_contract<float, float, float, multiply,
                             std::multiplies<>{}>,
    md_test::binary_contract<int, unsigned, bool, less, mixed_less>>;

template <class Op> class BinaryContract : public ::testing::Test {};
TYPED_TEST_SUITE(BinaryContract, Contracts);

TYPED_TEST(BinaryContract, PreservesStaticShapeAndType) {
    static_assert(md_test::static_binary_contract<TypeParam>());
}

TYPED_TEST(BinaryContract, MasksOutputsAndOverlap) {
    const auto check = [] {
        md_test::for_each_policy([]<auto Exec>() {
            for (std::size_t n : {0, 1, 31, 32, 33, 65})
                for (bool broadcast : {false, true})
                    md_test::check_binary_contract<TypeParam, Exec>(n,
                                                                    broadcast);
        });
    };
    if constexpr (std::floating_point<typename TypeParam::left> ||
                  std::floating_point<typename TypeParam::right>)
        md_test::for_each_denormal_mode(check);
    else
        check();
}

TYPED_TEST(BinaryContract, InvalidMaskPrecedesWrites) {
    using X = typename TypeParam::left;
    using Y = typename TypeParam::right;
    using R = typename TypeParam::result;
    X a[]{1, 2, 3};
    Y b[]{3, 2, 1};
    bool excluded[]{false, false};
    R dst[3]{};
    const md::mdspan<const X, md::dims<1>> x(a, 3);
    const md::mdspan<const Y, md::dims<1>> y(b, 3);
    const md::mdspan<const bool, md::dims<1>> mask(excluded, 2);
    md::mdspan<R, md::dims<1>> out(dst, 3);
    md_test::for_each_output(out, [&](auto &&...dest) {
        dst[0] = dst[2] = R{1};
        dst[1] = R{};
        EXPECT_THROW((void)TypeParam::template masked<md::exec::accurate>(
                         x, y, mask, std::forward<decltype(dest)>(dest)...),
                     std::invalid_argument);
        EXPECT_EQ(dst[0], R{1});
        EXPECT_EQ(dst[1], R{});
        EXPECT_EQ(dst[2], R{1});
    });
}
} // namespace
