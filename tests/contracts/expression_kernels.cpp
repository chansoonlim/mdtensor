// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/expression_kernels.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace kernels = md::lazy::detail;
using md::Backend;
using md::lazy::add;
using kernels::Input;
using kernels::Output;

void each_backend(auto test) {
    test(Backend::NATIVE, 1u);
    test(Backend::SIMD, 1u);
#ifdef MDTENSOR_USE_OPENMP
    if (omp_get_thread_limit() < 2 || !omp_get_max_active_levels())
        return;
    const int before = omp_get_max_threads();
    const int dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
    test(Backend::OPENMP, 2u);
    EXPECT_EQ(omp_get_max_threads(), before);
    EXPECT_EQ(omp_get_dynamic(), 0);
    omp_set_dynamic(dynamic);
#endif
}

void check_tree(const auto &expr, const std::vector<float> &expected) {
    const auto size = expected.size();
    const auto slots = expr.operations - 1;
    constexpr float marker = -321.f;
    std::vector<float> buffer(size * slots + 2, marker);
    std::vector<float> result(size + 2, marker);
    Output out{result.data() + 1, size};
    auto *scratch = slots ? buffer.data() + 1 : nullptr;
    each_backend([&](Backend backend, unsigned team) {
        SCOPED_TRACE(static_cast<int>(backend));
        auto check = [&](unsigned observed) {
            EXPECT_EQ(observed, team);
            EXPECT_EQ(result.front(), marker);
            EXPECT_EQ(result.back(), marker);
            EXPECT_EQ(buffer.front(), marker);
            EXPECT_EQ(buffer.back(), marker);
            for (std::size_t i = 0; i < size; ++i)
                ASSERT_EQ(std::bit_cast<std::uint32_t>(out(i)),
                          std::bit_cast<std::uint32_t>(expected[i]))
                    << i;
            std::fill(result.begin(), result.end(), marker);
            std::fill(buffer.begin(), buffer.end(), marker);
        };
        check(kernels::run_direct(expr, out, scratch, backend, team));
        check(kernels::run_prepared(expr, out, scratch, backend, team));
        check(kernels::run_fused(expr, out, backend, team));
    });
}

TEST(ExpressionKernels, SinglePassAndMaterializedTreesPreserveGrouping) {
    for (std::size_t n : {1, 3, 31, 32, 33, 259}) {
        SCOPED_TRACE(n);
        std::vector<float> x(n, 0x1p30f), y(n, -0x1p30f), z(n), t(n);
        Input a{x.data(), n}, b{y.data(), n}, c{z.data(), n}, d{t.data(), n};
        std::vector<float> zero(n), tail(n);
        for (std::size_t i = 0; i < n; ++i) {
            z[i] = static_cast<float>(i % 7) + 1.f;
            t[i] = static_cast<float>(i) / 4.f;
            tail[i] = z[i] + t[i];
        }
        check_tree(add(a, b), zero);
        check_tree(add(add(a, b), c), z);
        check_tree(add(a, add(b, c)), zero);
        check_tree(add(add(a, b), add(c, d)), tail);
    }
}

TEST(ExpressionKernels, BindsCurrentViewsAtExecution) {
    std::array<float, 2> x{1, 2}, y{3, 4}, z{5, 6}, replacement{7, 8};
    Input a{x.data(), 2}, b{y.data(), 2}, c{z.data(), 2};
    const auto expr = add(add(a, b), c);
    check_tree(expr, {9, 12});
    a = Input{replacement.data(), 2};
    check_tree(expr, {15, 18});
}

TEST(ExpressionKernels, ProtectsSubnormalInputsAndIntermediateCancellation) {
    md_test::for_each_denormal_mode([] {
        volatile float next = 0x1.000002p-126f, base = 0x1p-126f, q = 0x1p-149f;
        constexpr std::size_t n = 99;
        std::vector<float> x(n, float(next)), y(n, -base), z(n, float(q));
        Input a{x.data(), n}, b{y.data(), n}, c{z.data(), n};
        check_tree(add(add(a, b), c), std::vector<float>(n, 0x1p-148f));
    });
}

#ifdef MDTENSOR_USE_OPENMP
TEST(ExpressionKernels, ReducedTeamStillWritesEveryElement) {
    const auto levels = omp_get_max_active_levels();
    omp_set_max_active_levels(0);
    std::array<float, 3> x{1, 2, 3}, y{4, 5, 6}, z{7, 8, 9}, result{}, tmp{};
    Input a{x.data(), 3}, b{y.data(), 3}, c{z.data(), 3};
    Output out{result.data(), 3};
    const auto expr = add(add(a, b), c);
    auto check = [&](unsigned count) {
        EXPECT_EQ(count, 0u);
        EXPECT_EQ(result, (std::array<float, 3>{12, 15, 18}));
        result.fill(-1);
    };
    check(kernels::run_direct(expr, out, tmp.data(), Backend::OPENMP, 2));
    check(kernels::run_prepared(expr, out, tmp.data(), Backend::OPENMP, 2));
    check(kernels::run_fused(expr, out, Backend::OPENMP, 2));
    omp_set_max_active_levels(levels);
}
#endif
} // namespace
