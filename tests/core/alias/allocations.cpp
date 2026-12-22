/**
 * @file
 * @brief Count C++ array and scalar allocations separately from timing.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <cstdint>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/cholesky.hpp"
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/matmul.hpp"
#include "mdtensor/linalg/norm.hpp"
#include "mdtensor/linalg/solve.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/concatenate.hpp"
#include "mdtensor/manipulation/flatten.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/tuning.hpp"
#include "mdtensor/optimized_add.hpp"
#endif

namespace md = mdtensor;

namespace {
struct Count {
    std::size_t calls = 0;
    std::size_t bytes = 0;
};

thread_local Count *active = nullptr;

Count measure(auto op) {
    Count cost;
    struct Reset {
        ~Reset() { active = nullptr; }
    } reset;
    active = &cost;
    op();
    return cost;
}

void record(std::size_t n) {
    if (active) {
        ++active->calls;
        active->bytes += n;
    }
}
} // namespace

// Only this Linux x86-64 test uses GNU ld's wrappers for operator new/new[].
// The library and measured benchmarks have no instrumentation.
extern "C" void *__real__Znwm(std::size_t);
extern "C" void *__real__Znam(std::size_t);
extern "C" void *__wrap__Znwm(std::size_t n) {
    record(n);
    return __real__Znwm(n);
}
extern "C" void *__wrap__Znam(std::size_t n) {
    record(n);
    return __real__Znam(n);
}

TEST(AliasCost, LazyAddReusesScratchAndDefersWork) {
    using W = md::tuning::AddWorkload;
    md::tensor<float, md::dims<1>> a(127), b(127), out(127);
    const auto expr = md::lazy::add(md::lazy::add(a, b), a);
    auto plan = md::lazy::prepare({}, W::steady(), expr, out);
    a(0) = 3;
    b(0) = 7;
    const auto cost = measure([&] {
        plan.execute();
        b(0) = out(0);
        plan.execute();
    });
    EXPECT_EQ(out(0), 19);
    EXPECT_EQ(cost.calls, 0u);
}

TEST(AliasCost, SmallFixedExpressionsUseNoHeapEvenWithOverlap) {
    using Vector = md::tensor<float, md::extents<std::size_t, 7>>;
    Vector a{}, b{}, c{};
    for (std::size_t i = 0; i < 7; ++i) {
        a(i) = float(i);
        b(i) = 2;
        c(i) = 3;
    }
    const auto cost = measure([&] {
        md::lazy::eval(md::lazy::add(md::lazy::multiply(a, b), c), a);
    });
    EXPECT_EQ(cost.calls, 0u);
    EXPECT_EQ(a(6), 15.f);
}

TEST(AliasCost, ExpressionExecutesWithoutAdditionalStorage) {
    using Route = md::tuning::ExpressionRoute;
    md::tensor<float, md::dims<1>> a(127), b(127), c(127), out(127);
    a(0) = 3;
    b(0) = 5;
    c(0) = 7;
    const auto expr = md::lazy::add(md::lazy::add(a, b), c);
    constexpr md::tuning::Environment env{123, 1};
#ifdef MDTENSOR_USE_OPENMP
    if (omp_get_max_threads() != 1 || omp_get_dynamic())
        GTEST_SKIP() << "One-worker allocation check";
#endif
    for (auto route : {Route::direct, Route::prepared, Route::fused}) {
        const md::tuning::ExpressionChoice choice{route, md::Backend::SIMD, 1};
        auto plan = md::lazy::detail::trial_plan(env, choice, expr, out);
        ASSERT_EQ(plan.choice(), choice);
        EXPECT_EQ(plan.scratch_size(), route == Route::fused ? 0u : 127u);
        auto actual = 0u;
        const auto cost = measure([&] {
            actual += plan.execute();
            actual += plan.execute();
        });
        EXPECT_EQ(cost.calls, 0u);
        EXPECT_EQ(actual, 2u);
        EXPECT_EQ(out(0), 15);
    }
}

TEST(AliasCost, TunedAndPreparedAddUsePreallocatedOutput) {
    // Both validated scopes choose SIMD for 4096 elements on one worker.
    constexpr md::tuning::Environment env{123, 1};
    constexpr unsigned char bytes[]{
        77, 68, 84, 65, 68, 68, 48, 49, 123, 0, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 2, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0,
        1, 0, 0, 0, 2, 0, 0, 0, 0, 16, 0, 0, 0, 0, 0, 0,
        2, 0, 0, 0, 2, 0, 0, 0, 12, 0, 119, 48};
#ifdef MDTENSOR_USE_OPENMP
    if (omp_get_max_threads() != 1 || omp_get_dynamic())
        GTEST_SKIP() << "One-worker profile";
#endif
    const auto ctx = md::tuning::make_context(
        md::tuning::Profile::decode(bytes, env), env);
    md::tensor<float, md::dims<1>> a(4096), b(4096), out(4096);
    for (std::size_t i = 0; i < 4096; ++i) {
        a(i) = static_cast<float>(i);
        b(i) = 1.f;
    }
    bool hit = false;
    const auto lookup = measure([&] {
        hit = ctx.add(md::exec::balanced, a, b, out).hit;
    });
    EXPECT_TRUE(hit);
    EXPECT_EQ(lookup.calls, 0u);
    EXPECT_EQ(out(4095), 4096.f);
    const auto plan = ctx.prepare_add(md::exec::balanced, a, b, out);
    b(4095) = 2.f;
    const auto reuse = measure([&] { hit = plan.try_execute(a, b, out); });
    EXPECT_TRUE(hit);
    EXPECT_EQ(reuse.calls, 0u);
    EXPECT_EQ(out(4095), 4097.f);
}

TEST(AliasCost, DirectTaggedConversionNeedsNoScratch) {
    md::tensor<double, md::dims<1>> source(4096);
    md::tensor<std::int8_t, md::dims<1>> out(4096);
    for (std::size_t i = 0; i < source.size(); ++i)
        source(i) = i + 0.75;

    const auto direct = measure([&] { md::noalias(out) = source; });
    EXPECT_EQ(out(4095), -1);
    EXPECT_EQ(direct.calls, 0u);
    const auto automatic = measure(
        [&] { md::with_alias_mode<md::AliasMode::AUTO>(out) = source; });
    EXPECT_EQ(out(4095), -1);
    EXPECT_EQ(automatic.calls, 0u);

    const auto forced = measure([&] { md::always_copy(out) = source; });
    EXPECT_EQ(out(4095), -1);
    EXPECT_GE(forced.bytes, source.size() * sizeof(double));
}

TEST(AliasCost, DirectProductsNeedNoScratch) {
    md::tensor<double, md::dims<1>> x(2048), y(2048);
    md::tensor<double, md::dims<2>> row(1, 2048), col(2048, 1);
    for (std::size_t i = 0; i < x.size(); ++i) {
        row(0, i) = x(i) = i % 2 ? 1. : -1.;
        col(i, 0) = y(i) = 1.;
    }
    md::tensor<double, md::dims<1>> out(1);
    md::tensor<double, md::dims<2>> matrix(1, 1);
    double dot = 42., norm = 0.;
    const auto direct = measure([&] {
        dot = md::linalg::dot(x, y);
        (void)md::linalg::matvec(row, y, out);
        (void)md::linalg::vecmat(x, col, md::noalias(out));
        (void)md::linalg::matmul(row, col, matrix);
        norm = md::linalg::norm(x);
    });
    EXPECT_EQ(direct.calls, 0u);
    EXPECT_EQ(dot, 0.);
    EXPECT_EQ(out(0), 0.);
    EXPECT_EQ(matrix(0, 0), 0.);
    EXPECT_GT(norm, 0.);
}

TEST(AliasCost, DirectFactorizationsNeedNoInputSnapshot) {
    using Matrix = md::tensor<double, md::extents<std::size_t, 2, 2>>;
    using Vector = md::tensor<double, md::extents<std::size_t, 2>>;
    const Matrix a{{4., 0., 0., 4.}};
    const Vector b{{8., 4.}};
    Matrix inverse{}, lower{};
    Vector x{};
    bool ok = false;
    const auto direct = measure([&] {
        ok = md::linalg::solve(a, b, x).second &&
             md::linalg::inv(a, inverse).second &&
             md::linalg::cholesky(a, false, lower).second;
    });
    EXPECT_EQ(direct.calls, 0u);
    EXPECT_TRUE(ok);
    EXPECT_EQ(x(0), 2.);
    EXPECT_EQ(inverse(1, 1), 0.25);
    EXPECT_EQ(lower(0, 0), 2.);

    // Dynamic storage large enough that a hidden snapshot would allocate.
    md::tensor<double, md::dims<2>> input(32, 32), output(32, 32);
    for (std::size_t i = 0; i < 32; ++i)
        for (std::size_t j = 0; j < 32; ++j)
            input(i, j) = i == j ? 4. : 0.;
    const auto large =
        measure([&] { ok = md::linalg::cholesky(input, true, output).second; });
    EXPECT_EQ(large.calls, 0u);
    EXPECT_TRUE(ok);
    EXPECT_EQ(output(31, 31), 2.);
}

TEST(AliasCost, RepeatedScalarUsesOneLocalValue) {
    md::tensor<int, md::dims<2>> out(2048, 1024);
    out(0, 0) = 1;
    const auto repeated = md::broadcast_to(out(0, 0), out.extents());
    const auto automatic =
        measure([&] { static_cast<void>(md::add(repeated, 1, out)); });
    EXPECT_EQ(out(2047, 1023), 2);
    EXPECT_EQ(automatic.calls, 0u);
    RecordProperty("scalar_snapshot_bytes", static_cast<int>(automatic.bytes));

    // Check that we really instrumented a dynamic snapshot and that
    // explicitly requesting a full copy still copies the whole input.
    const auto forced = measure(
        [&] { static_cast<void>(md::add(repeated, 1, md::always_copy(out))); });
    EXPECT_EQ(out(2047, 1023), 3);
    EXPECT_GE(forced.bytes, out.size() * sizeof(int));
}

namespace {
struct Reader {
    using element_type = const int;
    using data_handle_type = const int *;
    using reference = int;
    using offset_policy = Reader;
    int access(const int *p, std::size_t i) const { return p[i]; }
    auto offset(const int *p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(AliasCost, FreshResultsAllocateOnlyTheirOwnStorage) {
    using E = md::dims<1>;
    using V = md::mdspan<const int, E, md::core::stdex::layout_right, Reader>;
    md::tensor<int, E> source(4096);
    source(0) = 7;
    const V v(source.data(), V::mapping_type(source.extents()), Reader{});
    int first = 0;
    const auto flat = measure([&] { first = md::flatten(v)(0); });
    EXPECT_EQ(first, 7);
    EXPECT_EQ(flat.calls, 1u);
    EXPECT_EQ(flat.bytes, source.size() * sizeof(int));

    const auto joined = measure([&] { first = md::concatenate(v, v)(4096); });
    EXPECT_EQ(first, 7);
    EXPECT_EQ(joined.calls, 1u);
    EXPECT_EQ(joined.bytes, 2 * source.size() * sizeof(int));
}
