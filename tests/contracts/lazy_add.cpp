// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/lazy_add.hpp"
#endif

namespace {
namespace md = mdtensor;
using Planner = md::tuning::AddPlanner;
using Route = md::tuning::AddRoute;
using W = md::tuning::AddWorkload;
using View = md::mdspan<float, md::dims<1>>;
using Read = md::mdspan<const float, md::dims<1>>;
using Owner = md::tensor<float, md::dims<1>>;
constexpr md::tuning::Environment env{0x1122334455667788ULL, 1};

template <class L, class R>
concept CanAdd = requires(L &&l, R &&r) {
    md::lazy::add(std::forward<L>(l), std::forward<R>(r));
};
template <class O>
concept CanWrite = requires(Planner &p, View &v, O &&out) {
    md::lazy::prepare(p, W::steady(), md::lazy::add(v, v),
                      std::forward<O>(out));
};

static_assert(CanAdd<const Owner &, Read &> && CanAdd<View &, Owner &>);
static_assert(!CanAdd<Owner, View &> && !CanAdd<Owner &, View>);
static_assert(!CanAdd<const Owner, View &>);
static_assert(!CanAdd<View &, double &> && !CanAdd<View &, const View>);
static_assert(!CanAdd<md::mdspan<double, md::dims<1>> &, View &>);
static_assert(!CanAdd<md::mdspan<float, md::dims<2>> &, View &>);
static_assert(CanWrite<Owner &> && CanWrite<View &>);
static_assert(!CanWrite<Read &> && !CanWrite<const Owner &>);
static_assert(!CanWrite<Owner> && !CanWrite<View>);
static_assert(W::after_idle(1, 512).kernels(2) == W::after_idle(1, 1024));
static_assert(!W::first(513).kernels(2).valid());
static_assert(!W::steady().kernels(0).valid());
static_assert(!W::first(0).kernels(1).valid());

// Encode the three nested formats independently of the production readers.
using Bytes = std::vector<unsigned char>;

void put(Bytes &b, std::uint64_t x, int width = 4) {
    for (int i = 0; i < width; ++i)
        b.push_back(static_cast<unsigned char>(x >> (8 * i)));
}

void checksum(Bytes &b) {
    std::uint32_t crc = 0xffffffffu;
    for (const auto byte : b) {
        crc ^= byte;
        for (int i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    put(b, ~crc);
}

Bytes header(std::string_view magic, unsigned count) {
    Bytes b(magic.begin(), magic.end());
    put(b, env.fingerprint, 8);
    put(b, env.workers);
    put(b, count);
    return b;
}

struct Cost {
    unsigned idle, calls;
    std::uint64_t n, direct, prepared;
};

Bytes pack(std::initializer_list<Cost> costs) {
    // Both scopes are approved at n=8, except the idle case (prepared
    // only). The steady interval includes n=9 but has no cost there.
    auto schedule = header("MDTSEQ01", 4);
    for (const unsigned k : {0u, 1u, 2u, 4u}) {
        const bool idle = k == 4;
        auto profile = header("MDTADD02", idle ? 1 : 2);
        for (unsigned scope = idle ? 2 : 1; scope <= 2; ++scope) {
            put(profile, 8, 8);
            put(profile, k ? 8 : 9, 8);
            put(profile, scope);
            put(profile, 2); // SIMD
        }
        checksum(profile);
        put(schedule, k);
        put(schedule, idle ? 1000 : 0);
        put(schedule, profile.size());
        schedule.insert(schedule.end(), profile.begin(), profile.end());
    }
    checksum(schedule);
    constexpr std::string_view magic = "MDTPLN01";
    Bytes b(magic.begin(), magic.end());
    put(b, schedule.size());
    put(b, costs.size());
    b.insert(b.end(), schedule.begin(), schedule.end());
    for (const auto &row : costs) {
        put(b, row.idle);
        put(b, row.calls);
        put(b, row.n, 8);
        put(b, row.direct, 8);
        put(b, row.prepared, 8);
    }
    checksum(b);
    return b;
}

struct LazyAdd : testing::Test {
#ifdef MDTENSOR_USE_OPENMP
    const int workers = omp_get_max_threads();
    const int dynamic = omp_get_dynamic();

    void SetUp() override {
        omp_set_dynamic(0);
        omp_set_num_threads(1);
    }
    void TearDown() override {
        omp_set_num_threads(workers);
        omp_set_dynamic(dynamic);
    }
#endif

    Planner planner = Planner::decode(
        pack({{0, 0, 8, 8, 8}, {0, 1, 8, 100, 99}, {0, 2, 8, 101, 102},
              {1000, 4, 8, 0, 88}}),
        env);
    float x[9]{1}, y[9]{2}, z[9]{3}, v[9]{4}, dst[9]{-1};
    View a{x, 8}, b{y, 8}, c{z, 8}, d{v, 8}, out{dst, 8};
};

TEST_F(LazyAdd, ExactCostsChooseTheScopeForTheWholeGroup) {
    ASSERT_TRUE(planner.valid());
    auto expr = md::lazy::add(a, md::lazy::add(b, c));
    static_assert(decltype(expr)::operations == 2);
    auto first = md::lazy::prepare(planner, W::first(), expr, out);
    EXPECT_EQ(first.workload(), W::first(2));
    EXPECT_EQ(first.route(), Route::direct);
    auto idle = md::lazy::prepare(planner, W::after_idle(1000, 2), expr, out);
    EXPECT_EQ(idle.workload(), W::after_idle(1000, 4));
    EXPECT_EQ(idle.route(), Route::prepared);
    EXPECT_EQ(dst[0], -1.f);
    z[0] = 8;
    first.execute();
    EXPECT_EQ(dst[0], 11.f);
    x[0] = 7;
    idle.execute();
    EXPECT_EQ(dst[0], 17.f);
    y[0] = 9;
    idle.execute();
    EXPECT_EQ(dst[0], 24.f);
    for (auto w : {W::first(0), W::first(513), W::first(2),
                   W::after_idle(999, 2), W::after_idle(0)}) {
        auto missed = md::lazy::prepare(planner, w, expr, out);
        EXPECT_EQ(missed.route(), Route::automatic);
        dst[0] = -1;
        missed.execute();
        EXPECT_EQ(dst[0], 24.f);
    }
    View lhs{x, 9}, rhs{y, 9}, result{dst, 9};
    const auto sum = md::lazy::add(lhs, rhs);
    auto missing = md::lazy::prepare(planner, W::steady(), sum, result);
    EXPECT_EQ(missing.route(), Route::automatic);
    missing.execute();
    EXPECT_EQ(dst[0], 16.f);
}

TEST_F(LazyAdd, PreservesGroupingAndBorrowsOwnersUntilExecution) {
    const Owner lhs(8);
    Owner rhs(8), result(8);
    rhs(0) = 17;
    md::lazy::eval(md::lazy::add(lhs, rhs), result);
    EXPECT_EQ(result(0), 17.f);

    // (2^30 + 1) + (-2^30 + 4) rounds to zero in float.
    x[0] = 0x1p30f;
    y[0] = 1;
    z[0] = -0x1p30f;
    auto p = md::lazy::prepare(
        planner, W::steady(),
        md::lazy::add(md::lazy::add(a, b), md::lazy::add(c, d)), result);
    EXPECT_EQ(p.workload(), W::steady());
    EXPECT_EQ(p.route(), Route::direct);
    EXPECT_EQ(result(0), 17.f);
    p.execute();
    EXPECT_EQ(result(0), 0.f);
    y[0] = 256;
    p.execute();
    EXPECT_EQ(result(0), 256.f);
}

TEST_F(LazyAdd, RechecksReboundInputsAndPartialOverlap) {
    for (auto w : {W::first(), W::steady(), W::first(99)}) {
        for (unsigned i = 0; i < 9; ++i)
            x[i] = static_cast<float>(i);
        out = View{dst, 8};
        auto p = md::lazy::prepare(planner, w, md::lazy::add(a, b), out);
        if (w == W::first()) {
            ASSERT_EQ(p.route(), Route::prepared);
        }
        out = View{x + 1, 8};
        p.execute();
        for (unsigned i = 0; i < 8; ++i)
            EXPECT_EQ(x[i + 1], static_cast<float>(i) + y[i]);
        out = View{dst, 8};
        a = View{v, 8};
        p.execute();
        EXPECT_EQ(dst[0], 6.f);
        a = View{x, 8};
    }
}

TEST_F(LazyAdd, MovedPlanOwnsItsTreeAndPlannerAcrossNestedExecution) {
    auto build = [&] {
        auto local = Planner::decode(pack({{0, 2, 8, 0, 8}}), env);
        const auto lhs = md::lazy::add(a, b);
        return md::lazy::prepare(local, W::first(), md::lazy::add(lhs, c),
                                 out);
    };
    auto original = build();
    auto moved = std::move(original);
    ASSERT_EQ(moved.route(), Route::prepared);
    y[0] = 7;
#ifdef MDTENSOR_USE_OPENMP
#pragma omp parallel num_threads(1)
#endif
    { moved.execute(); }
    EXPECT_EQ(dst[0], 11.f);
    c = View{x, 8};
    moved.execute();
    EXPECT_EQ(dst[0], 9.f);
}

TEST_F(LazyAdd, ChecksAllLengthsBeforeWritingAndAcceptsEmptyVectors) {
    auto expr = md::lazy::add(md::lazy::add(a, b), c);
    auto plan = md::lazy::prepare(planner, W::first(), expr, out);
    c = View{z, 1};
    EXPECT_THROW(plan.execute(), std::invalid_argument);
    EXPECT_THROW(md::lazy::eval(expr, out), std::invalid_argument);
    EXPECT_EQ(dst[0], -1.f);
    c = View{z, 8};
    out = View{dst, 7};
    EXPECT_THROW(plan.execute(), std::invalid_argument);
    EXPECT_EQ(dst[0], -1.f);
    View empty{x, 0};
    auto e = md::lazy::add(empty, md::lazy::add(empty, empty));
    auto zero = md::lazy::prepare(planner, W::steady(), e, empty);
    EXPECT_EQ(zero.route(), Route::automatic);
    zero.execute();
    EXPECT_EQ(x[0], 1.f);
}

TEST_F(LazyAdd, RejectsInconsistentCostsAndFallsBackOnBadData) {
    constexpr Cost row{0, 0, 8, 5, 7};
    const auto bytes = pack({row});
    ASSERT_TRUE(Planner::decode(bytes, env).valid());
    const auto empty = Planner::decode(pack({}), env);
    ASSERT_TRUE(empty.valid());
    EXPECT_EQ(empty.costs(W::steady(), 8).route(), Route::automatic);
    EXPECT_EQ(planner.costs(W::first(), 8).prepared_ps, 99u);
    EXPECT_FALSE(Planner::decode(bytes, {env.fingerprint, 2}).valid());
    EXPECT_FALSE(Planner::decode(bytes, {42, 1}).valid());
    EXPECT_FALSE(Planner::load("", env).valid());
    for (auto bad : {pack({row, row}), pack({{0, 0, 8, 0, 0}}),
                     pack({{0, 0, 10, 0, 6}}), pack({{1000, 4, 8, 1, 1}}),
                     pack({{0, 1, 8, 5, 0}, row}), pack({{0, 3, 8, 5, 0}}),
                     pack({{0, 0, 0, 1, 0}}), pack({{1000, 0, 8, 1, 0}})})
        EXPECT_FALSE(Planner::decode(bad, env).valid());

    for (auto index : {0, 8, 12, 16}) {
        auto bad = bytes;
        bad.resize(bad.size() - 4);
        bad[index] ^= 0xff;
        checksum(bad);
        EXPECT_FALSE(Planner::decode(bad, env).valid());
    }
    for (std::size_t i = 0; i < bytes.size(); ++i)
        EXPECT_FALSE(Planner::decode(std::span(bytes).first(i), env).valid());

    auto damaged = bytes;
    damaged.back() ^= 1;
    const auto rejected = Planner::decode(damaged, env);
    EXPECT_FALSE(rejected.valid());
    auto p = md::lazy::prepare(rejected, W::steady(), md::lazy::add(a, b), out);
    EXPECT_EQ(p.route(), Route::automatic);
    p.execute();
    EXPECT_EQ(dst[0], 3.f);
}
} // namespace
