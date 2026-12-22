// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/optimized_add.hpp"
#endif

namespace {
namespace md = mdtensor;
using Model = md::tuning::ExpressionModel;
using Route = md::tuning::ExpressionRoute;
using View = md::mdspan<float, md::dims<1>>;
using Bytes = std::vector<unsigned char>;
using md::lazy::add;
using md::lazy::optimize;
constexpr md::tuning::Environment env{0x1122334455667788ULL, 1};

// Independent writer. Recompute the checksum even for invalid records.
struct Row {
    std::uint64_t key = 56, n = 8;
    unsigned route = 3, backend = 2, workers = 1, reserved = 0;
    std::uint64_t score = 90, baseline = 100;
};

void put(Bytes &bytes, std::uint64_t value, unsigned width = 4) {
    for (unsigned i = 0; i < width; ++i)
        bytes.push_back(static_cast<unsigned char>(value >> (8 * i)));
}

void checksum(Bytes &bytes) {
    std::uint32_t crc = 0xffffffffu;
    for (auto byte : bytes) {
        crc ^= byte;
        for (int i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    put(bytes, ~crc);
}

Bytes pack(std::initializer_list<Row> rows, unsigned cap = 1,
           bool ranges = false) {
    Bytes bytes{'M', 'D', 'T', 'E', 'X', 'P', '0', '1'};
    if (ranges)
        bytes[7] = '2';
    put(bytes, env.fingerprint, 8);
    put(bytes, cap);
    put(bytes, rows.size());
    for (const auto &row : rows) {
        put(bytes, row.key, 8);
        put(bytes, row.n, 8);
        put(bytes, row.route);
        put(bytes, row.backend);
        put(bytes, row.workers);
        put(bytes, row.reserved);
        put(bytes, row.score, 8);
        put(bytes, row.baseline, 8);
    }
    checksum(bytes);
    return bytes;
}

TEST(ExpressionModel, RejectsWrongMachineDamagedAndTruncatedTables) {
    auto bytes = pack({{}});
    ASSERT_TRUE(Model::decode(bytes, env).valid());
    EXPECT_TRUE(Model::decode(pack({}), env).valid());
    // Sentinel, 31 additions, 32 leaves. The key consumes all 64 bits.
    EXPECT_TRUE(Model::decode(pack({{0xffffffff00000000ULL}}), env).valid());
    EXPECT_FALSE(Model::decode(bytes, {}).valid());
    EXPECT_FALSE(Model::decode(bytes, {env.fingerprint + 1, 1}).valid());
    EXPECT_FALSE(Model::decode(bytes, {env.fingerprint, 2}).valid());
    EXPECT_FALSE(Model::load("", env).valid());
    for (std::size_t i = 0; i < bytes.size(); ++i)
        EXPECT_FALSE(Model::decode(std::span(bytes).first(i), env).valid());
    for (auto offset : {0, 20, 23}) {
        auto bad = bytes;
        bad.resize(bad.size() - 4);
        bad[offset] ^= 1;
        checksum(bad);
        EXPECT_FALSE(Model::decode(bad, env).valid());
    }
    bytes.back() ^= 1;
    EXPECT_FALSE(Model::decode(bytes, env).valid());
}

TEST(ExpressionModel, RejectsMalformedKeysSchedulesAndCostsAtomically) {
    // Keys encode ordered binary trees. 44 starts with a leaf and 60
    // ends with an unfinished subtree. 12 is a single add.
    for (auto bad :
         {Row{0}, Row{12}, Row{44}, Row{60}, Row{56, 0}, Row{.route = 0},
          Row{.route = 4}, Row{.backend = 0}, Row{.backend = 4},
          Row{.workers = 0}, Row{.workers = 2}, Row{.backend = 3},
          Row{.backend = 3, .workers = 2}, Row{.reserved = 1}, Row{.score = 0},
          Row{.score = 100}, Row{.baseline = 89}})
        EXPECT_FALSE(Model::decode(pack({bad}), env).valid());
    const Row direct{.route = 1}, prepared{.route = 2}, fused{};
    for (auto bad :
         {pack({direct, prepared}), pack({direct, direct}),
          pack({fused, direct}), pack({fused, fused}), pack({fused, {52}}),
          pack({fused, {56, 7}}), pack({fused, {228, 8, 9}})})
        EXPECT_FALSE(Model::decode(bad, env).valid());
}

TEST(ExpressionModel, GapsRequireMatchingAdjacentAnchorsAndExplicitOptIn) {
    const Row start{56, 1024, 3, 2, 1, 1031};
    const Row end{56, 1032};
    EXPECT_FALSE(Model::decode(pack({start, end}), env).valid());
    auto ranges = [](std::initializer_list<Row> rows) {
        return Model::decode(pack(rows, 1, true), env);
    };
    for (auto bad : {ranges({start}), ranges({start, {56, 1031}}),
                     ranges({start, {56, 1033}}), ranges({start, {228, 1032}}),
                     ranges({start, {56, 1032, 3, 1}}),
                     ranges({start, {56, 1032, 1, 2}, end}),
                     ranges({{56, 1024, 1, 2}, start, end}),
                     ranges({{56, 8, 3, 2, 1, 9}, {56, 10}}),
                     ranges({{56, 1024, 3, 2, 1, 2048}, {56, 2049}})})
        EXPECT_FALSE(bad.valid());

    const auto table = ranges({start, end});
    ASSERT_TRUE(table.valid());
    EXPECT_EQ(table.costs(56, 1025).fused_ps, 0u);
    EXPECT_EQ(table.costs(56, 1024).fused_ps, 90u);
    EXPECT_EQ(table.costs(56, 1032).fused_ps, 90u);
}

TEST(ExpressionModel, GapsCannotCrossAnyOperationTransition) {
    const auto valid = [](unsigned key, unsigned n, unsigned workers) {
        const md::tuning::Environment machine{env.fingerprint, workers};
        return Model::decode(pack({{key, n - 2, 3, 2, 1, n - 1}, {key, n}},
                                  workers, true),
                             machine)
            .valid();
    };
    for (auto key : {56u, 76801u, 6359041u}) {
        EXPECT_TRUE(valid(key, 4096, 2));
        EXPECT_FALSE(valid(key, 49152, 2));
        EXPECT_TRUE(valid(key, 49152, 8));
        EXPECT_FALSE(valid(key, 65536, 8));
    }
    for (auto key : {13441u, 631169u}) {
        EXPECT_TRUE(valid(key, 4096, 1));
        EXPECT_FALSE(valid(key, 4096, 2));
        EXPECT_FALSE(valid(key, 8192, 8));
        EXPECT_FALSE(valid(key, 65536, 8));
        EXPECT_TRUE(valid(key, 65538, 8));
    }
}

struct OptimizedAdd : testing::Test {
#ifdef MDTENSOR_USE_OPENMP
    const int original = omp_get_max_threads();
    const int dynamic = omp_get_dynamic();
    void SetUp() override {
        omp_set_dynamic(0);
        omp_set_num_threads(1);
    }
    void TearDown() override {
        omp_set_num_threads(original);
        omp_set_dynamic(dynamic);
    }
#endif
    float x[9]{1}, y[9]{2}, z[9]{3}, w[9]{4}, dst[9]{-1};
    View a{x, 8}, b{y, 8}, c{z, 8}, d{w, 8}, out{dst, 8};
};

TEST_F(OptimizedAdd, ReusesOnlyAnAuditedDecisionInsideTheGap) {
    const auto model = Model::decode(
        pack({{76801, 1024, 3, 2, 1, 1031}, {76801, 1032}}, 1, true), env);
    ASSERT_TRUE(model.valid());
    std::vector<float> p(1033, 5), q(1033, 3), r(1033, 2), result(1033);
    for (unsigned n : {1023, 1024, 1025, 1030, 1031, 1032, 1033}) {
        View lhs{p.data(), n}, rhs{q.data(), n}, tail{r.data(), n};
        View dest{result.data(), n};
        auto expr = add(md::lazy::multiply(lhs, rhs), tail);
        auto plan = optimize(model, expr, dest);
        EXPECT_EQ(plan.execute(), n >= 1024 && n <= 1032 ? 1u : 0u);
        EXPECT_EQ(result[n - 1], 17.f);
        EXPECT_EQ(optimize(model, add(add(lhs, rhs), tail), dest).execute(),
                  0u);
        EXPECT_EQ(result[n - 1], 10.f);
    }
}

TEST_F(OptimizedAdd, ExtractsLowestCostForExactLengthAndGrouping) {
    const auto model = Model::decode(pack({{52, 8, 1, 1},
                                           {52},
                                           {56, 8, 2},
                                           {.score = 80},
                                           {228, 8, 2, 2, 1, 0, 70},
                                           {228}}),
                                     env);
    ASSERT_TRUE(model.valid());
    auto left = optimize(model, add(add(a, b), c), out);
    auto right = optimize(model, add(a, add(b, c)), out);
    auto balanced = optimize(model, add(add(a, b), add(c, d)), out);
    EXPECT_EQ(left.choice().route, Route::fused);
    EXPECT_EQ(left.choice().backend, md::Backend::SIMD);
    EXPECT_EQ(left.scratch_size(), 0u);
    EXPECT_EQ(right.choice().route, Route::direct);
    EXPECT_EQ(right.choice().backend, md::Backend::NATIVE);
    EXPECT_EQ(balanced.choice().route, Route::prepared);
    EXPECT_EQ(dst[0], -1.f);
    x[0] = 0x1p30f;
    y[0] = -0x1p30f;
    ASSERT_EQ(left.execute(), 1u);
    EXPECT_EQ(dst[0], 3.f);
    ASSERT_EQ(right.execute(), 1u);
    EXPECT_EQ(dst[0], 0.f);
    ASSERT_EQ(balanced.execute(), 1u);
    EXPECT_EQ(dst[0], 7.f);

    View lhs{x, 9}, rhs{y, 9}, tail{z, 9}, result{dst, 9};
    x[8] = 7.f;
    auto miss = optimize(model, add(add(lhs, rhs), tail), result);
    EXPECT_EQ(miss.choice().route, Route::automatic);
    EXPECT_EQ(miss.execute(), 0u);
    EXPECT_EQ(dst[8], 7.f);
    auto other = optimize(model, add(add(add(a, b), c), d), out);
    EXPECT_EQ(other.choice().route, Route::automatic);
    EXPECT_EQ(other.execute(), 0u);
    EXPECT_EQ(dst[0], 7.f);
}

TEST_F(OptimizedAdd, ChecksEveryBindingBeforeWritesAndAcceptsEmptyVectors) {
    const auto model = Model::decode(pack({{228}}), env);
    auto expr = add(add(a, b), add(c, d));
    auto plan = optimize(model, expr, out);
    d = View{w, 7};
    EXPECT_THROW(static_cast<void>(optimize(model, expr, out)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(plan.execute()), std::invalid_argument);
    EXPECT_EQ(dst[0], -1.f);
    d = View{w, 8};
    out = View{dst, 9};
    EXPECT_THROW(static_cast<void>(plan.execute()), std::invalid_argument);
    EXPECT_EQ(dst[0], -1.f);
    View empty{x, 0};
    auto zero = optimize(model, add(add(empty, empty), empty), empty);
    EXPECT_EQ(zero.execute(), 0u);
    EXPECT_EQ(x[0], 1.f);
}

TEST_F(OptimizedAdd, MovedPlanRetainsScratchAndBorrowsCurrentOwnerStorage) {
    using Owner = md::tensor<float, md::dims<1>>;
    Owner input(8), result(8);
    auto build = [&] {
        auto local = Model::decode(pack({{.route = 2}}), env);
        auto branch = add(a, b);
        return optimize(local, add(branch, input), result);
    };
    auto initial = build();
    auto moved = std::move(initial);
    ASSERT_EQ(moved.scratch_size(), 8u);
    input(0) = 11.f;
    ASSERT_EQ(moved.execute(), 1u);
    EXPECT_EQ(result(0), 14.f);
    input = Owner(8);
    result = Owner(8);
    input(0) = 23.f;
    ASSERT_EQ(moved.execute(), 1u);
    EXPECT_EQ(result(0), 26.f);
}

TEST_F(OptimizedAdd, RechecksOriginalLeavesAndOutputForEveryRoute) {
    for (unsigned route : {1u, 2u, 3u}) {
        for (unsigned i = 0; i < 9; ++i)
            x[i] = static_cast<float>(i);
        auto plan = optimize(Model::decode(pack({{56, 8, route}}), env),
                             add(add(a, b), c), out);
        ASSERT_EQ(plan.execute(), 1u);
        // Even non-sibling leaves can become aliases after planning.
        c = View{x + 1, 8};
        EXPECT_EQ(plan.execute(), 0u);
        for (unsigned i = 0; i < 8; ++i)
            EXPECT_EQ(dst[i], x[i] + y[i] + x[i + 1]);
        c = View{z, 8};
        out = View{x + 1, 8};
        EXPECT_EQ(plan.execute(), 0u);
        for (unsigned i = 0; i < 8; ++i)
            EXPECT_EQ(x[i + 1], static_cast<float>(i) + y[i] + z[i]);
        out = View{dst, 8};
        c = View{w, 8};
        EXPECT_EQ(plan.execute(), 1u);
        EXPECT_EQ(dst[0], 6.f);
        c = View{z, 8};
    }
    auto repeated =
        optimize(Model::decode(pack({{}}), env), add(add(a, b), a), out);
    EXPECT_EQ(repeated.execute(), 0u);
    EXPECT_EQ(dst[0], 2.f);
}

TEST_F(OptimizedAdd, ChecksFpModeAndPreservesSubnormalIntermediates) {
    const auto original_mode = md::tuning::detail::fp_mode();
    volatile float base = 0x1p-126f, next = 0x1.000002p-126f;
    for (unsigned route : {1u, 2u, 3u}) {
        const auto bytes = pack({{56, 8, route}});
        const auto expr = add(add(a, b), c);
        auto plan = optimize(Model::decode(bytes, env), expr, out);
        md_test::for_each_denormal_mode([&] {
            auto local = optimize(Model::decode(bytes, env), expr, out);
            x[0] = next;
            y[0] = -base;
            z[0] = base;
            const auto expected = std::bit_cast<std::uint32_t>(x[0]);
            const auto current = md::tuning::detail::fp_mode();
            EXPECT_EQ(plan.execute(), current == original_mode ? 1u : 0u);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(dst[0]), expected);
            dst[0] = 0;
            EXPECT_EQ(local.execute(), 1u);
            EXPECT_EQ(std::bit_cast<std::uint32_t>(dst[0]), expected);
        });
    }
}

#ifdef MDTENSOR_USE_OPENMP
TEST_F(OptimizedAdd, NestedOrChangedTeamFallsBackWithoutChangingSettings) {
    auto plan =
        optimize(Model::decode(pack({{}}), env), add(add(a, b), c), out);
    ASSERT_EQ(plan.execute(), 1u);
    unsigned observed = 99;
    dst[0] = -1.f;
#pragma omp parallel num_threads(1)
    {
        observed = plan.execute();
    }
    EXPECT_EQ(observed, 0u);
    EXPECT_EQ(dst[0], 6.f);
    omp_set_num_threads(2);
    x[0] = 9;
    EXPECT_EQ(plan.execute(), 0u);
    EXPECT_EQ(dst[0], 14.f);
    EXPECT_EQ(omp_get_max_threads(), 2);
}

TEST_F(OptimizedAdd, UsesSelectedSubteamWithoutChangingCallerCap) {
    if (omp_get_thread_limit() < 4 || omp_get_max_active_levels() == 0)
        GTEST_SKIP();
    omp_set_num_threads(4);
    const md::tuning::Environment machine{env.fingerprint, 4};
    for (unsigned route : {1u, 2u, 3u}) {
        const auto model =
            Model::decode(pack({{56, 8, route, 3, 2}}, 4), machine);
        ASSERT_TRUE(model.valid());
        auto plan = optimize(model, add(add(a, b), c), out);
        EXPECT_EQ(plan.choice().backend, md::Backend::OPENMP);
        EXPECT_EQ(plan.choice().workers, 2u);
        EXPECT_EQ(plan.execute(), 2u);
        EXPECT_EQ(dst[0], 6.f);
        EXPECT_EQ(omp_get_max_threads(), 4);
        EXPECT_FALSE(omp_get_dynamic());
    }
}
#endif
} // namespace
