// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <cstdint>
#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/add_schedule.hpp"
#endif

namespace {
namespace md = mdtensor;
using md::tuning::AddSchedule;
using W = md::tuning::AddWorkload;
using B = md::Backend;
using View = md::mdspan<float, md::dims<1>>;
constexpr md::tuning::Environment env{0x1122334455667788ULL, 1};
constexpr auto policy = md::exec::balanced;

template <class S>
concept Borrow = requires(S &&schedule) {
    std::forward<S>(schedule).select(W::steady());
};
template <class T>
concept First = requires(T k) { W::first(k); };
template <class T>
concept Idle = requires(T gap) { W::after_idle(gap); };
template <class T>
concept IdleBurst = requires(T k) { W::after_idle(1000, k); };
static_assert(!First<bool> && !Idle<bool> && !IdleBurst<bool>);
static_assert(W::first(std::uint8_t{8}).valid());
static_assert(W::after_idle(std::uint16_t{2}).valid());
static_assert(Borrow<const AddSchedule &> && !Borrow<AddSchedule> &&
              !Borrow<const AddSchedule>);
static_assert(W::steady() < W::first() && W::first(1024) < W::after_idle(1));
static_assert(W::after_idle(1'000'000, 1024).valid());
static_assert(!W::first(0).valid() && !W::first(-1).valid());
static_assert(!W::after_idle(0).valid() && !W::after_idle(-1, 2).valid());
static_assert(!W::first(0x100000001ULL).valid());
static_assert(!W::after_idle(0x100000001ULL).valid());

// Independent little-endian encoder. Semantic errors below still have
// correct outer checksums.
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

Bytes header(std::string_view magic, std::size_t count,
             md::tuning::Environment machine = env) {
    Bytes b(magic.begin(), magic.end());
    put(b, machine.fingerprint, 8);
    put(b, machine.workers);
    put(b, count);
    return b;
}

Bytes profile(unsigned kernel, unsigned scope = 1, unsigned hi = 8,
              md::tuning::Environment machine = env) {
    auto b = header("MDTADD02", kernel ? 1 : 0, machine);
    if (kernel) {
        put(b, 8, 8);
        put(b, hi, 8);
        put(b, scope);
        put(b, kernel);
    }
    checksum(b);
    return b;
}

struct Block {
    unsigned calls, idle;
    Bytes data;
};

Bytes pack(std::initializer_list<Block> blocks) {
    auto b = header("MDTSEQ01", blocks.size());
    for (const auto &block : blocks) {
        put(b, block.calls);
        put(b, block.idle);
        put(b, block.data.size());
        b.insert(b.end(), block.data.begin(), block.data.end());
    }
    checksum(b);
    return b;
}

struct ScheduleTest : testing::Test {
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
    float x[16]{1}, y[16]{3}, z[16]{};
    View a{x, 8}, b{y, 8}, out{z, 8};
};

TEST_F(ScheduleTest, MatchesOnlyExactExecutionStatesAndScopes) {
    const auto table = AddSchedule::decode(
        pack({{0, 0, profile(2, 1, 16)}, {1, 0, profile(1)},
              {4, 0, profile(0)}, {1, 1000, profile(2)},
              {4, 1000, profile(2, 2)}}),
        env);
    ASSERT_TRUE(table.valid());
    auto run = [&](W w) { return table.select(w).add(policy, a, b, out); };
    EXPECT_TRUE(run(W::steady()).hit);
    EXPECT_TRUE(table.select(W::steady())
                    .add(policy, View{x, 16}, View{y, 16}, View{z, 16})
                    .hit);
    EXPECT_TRUE(run(W::first()).hit);
    EXPECT_EQ(run(W::first()).backend, B::NATIVE);
    EXPECT_TRUE(run(W::after_idle(1000)).hit);
    EXPECT_EQ(run(W::after_idle(1000)).backend, B::SIMD);
    EXPECT_EQ(z[0], 4.f);
    EXPECT_TRUE(table.contains(W::first(4)));
    EXPECT_FALSE(run(W::first(4)).hit);
    EXPECT_FALSE(run(W::after_idle(1000, 4)).hit);
    for (auto key : {W::first(2), W::after_idle(999), W::after_idle(1001),
                     W::after_idle(1000, 8), W::after_idle(0), W::first(0)}) {
        EXPECT_FALSE(table.contains(key));
        z[0] = -1;
        EXPECT_EQ(run(key).reason, md::tuning::Reason::profile_miss);
        EXPECT_EQ(z[0], 4.f);
    }
    EXPECT_FALSE(table.select(W::first())
                     .prepare_add(policy, a, b, out)
                     .has_selection());
}

TEST_F(ScheduleTest, PlanOutlivesScheduleAndRevalidatesOperands) {
    const auto plan = [&] {
        const auto table =
            AddSchedule::decode(pack({{4, 1000, profile(2, 2)}}), env);
        return table.select(W::after_idle(1000, 4))
            .prepare_add(policy, a, b, out);
    }();
    ASSERT_TRUE(plan.has_selection());
    EXPECT_TRUE(plan.execute(a, b, out).hit);
    EXPECT_EQ(z[0], 4.f);
    const View shifted{x + 1, 8};
    EXPECT_FALSE(plan.try_execute(a, b, shifted));
    EXPECT_EQ(shifted(0), 0.f);
    EXPECT_FALSE(plan.execute(a, b, shifted).hit);
    EXPECT_EQ(shifted(0), 4.f);
    EXPECT_EQ(shifted(1), 0.f);
}

#ifdef MDTENSOR_USE_OPENMP
TEST_F(ScheduleTest, GuardRejectsNestedCalls) {
    const auto table =
        AddSchedule::decode(pack({{1, 0, profile(2)}, {2, 0, profile(2, 2)}}),
                            env);
    const auto &direct = table.select(W::first());
    const auto plan = table.select(W::first(2)).prepare_add(policy, a, b, out);
    ASSERT_TRUE(direct.add(policy, a, b, out).hit && plan.has_selection());
    md::tuning::Decision api, prepared;
#pragma omp parallel num_threads(1)
    {
        api = direct.add(policy, a, b, out);
        prepared = plan.execute(a, b, out);
    }
    EXPECT_FALSE(api.hit || prepared.hit);
    EXPECT_EQ(api.reason, md::tuning::Reason::environment_changed);
    EXPECT_EQ(prepared.reason, md::tuning::Reason::environment_changed);
    EXPECT_EQ(z[0], 4.f);
}
#endif

TEST_F(ScheduleTest, InvalidScheduleRejectsAllTables) {
    const Block good{0, 0, profile(2)};
    const auto bytes = pack({good});
    ASSERT_TRUE(AddSchedule::decode(bytes, env).valid());
    EXPECT_FALSE(AddSchedule::decode(bytes, {}).valid());
    EXPECT_FALSE(AddSchedule::decode(bytes, {env.fingerprint, 2}).valid());
    EXPECT_FALSE(AddSchedule::decode(bytes, {8, 1}).valid());
    EXPECT_FALSE(AddSchedule::load("", env).valid());
    EXPECT_FALSE(AddSchedule::decode(pack({}), env).valid());
    EXPECT_FALSE(AddSchedule::decode(pack({good, good}), env).valid());
    EXPECT_FALSE(AddSchedule::decode(pack({{1, 0, profile(1)}, good}), env)
                     .valid());
    for (Block bad : {Block{0, 1000, profile(1)}, Block{1025, 0, profile(1)},
                      Block{4, 1000001, profile(1)}, Block{4, 0, {}},
                      Block{4, 0, profile(1, 3)}, Block{4, 0, profile(2, 1, 9)},
                      Block{4, 0, profile(1, 1, 8, {8, 1})}}) {
        const auto invalid = AddSchedule::decode(pack({good, bad}), env);
        EXPECT_FALSE(invalid.valid());
        EXPECT_FALSE(invalid.select(W::steady()).add(policy, a, b, out).hit);
    }
    auto inner = profile(2);
    inner.back() ^= 1;
    EXPECT_FALSE(AddSchedule::decode(pack({{1, 0, inner}}), env).valid());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        auto damaged = bytes;
        damaged[i] ^= 1;
        EXPECT_FALSE(AddSchedule::decode(damaged, env).valid());
        const auto part = std::span(bytes).first(i);
        EXPECT_FALSE(AddSchedule::decode(part, env).valid());
    }
    for (auto index : {0, 20, 32}) {
        auto damaged = bytes;
        damaged.resize(damaged.size() - 4);
        damaged[index] ^= 0xff;
        checksum(damaged);
        EXPECT_FALSE(AddSchedule::decode(damaged, env).valid());
    }
}
} // namespace
