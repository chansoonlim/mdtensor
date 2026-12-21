// SPDX-License-Identifier: Apache-2.0
#include "tests/common/gtest.hpp"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/tuning.hpp"
#endif

namespace {
using mdtensor::core::Backend;
using namespace mdtensor::tuning;
constexpr Environment env{0x0123456789abcdefULL, 1};

struct Row {
    std::uint64_t first;
    std::uint32_t scope, kernel;
};

struct Range {
    std::uint64_t first, last;
    std::uint32_t scope, kernel;
};

// Give invalid rows a valid checksum so they exercise semantic validation.
template <typename T>
auto table(std::initializer_list<T> rows, Environment machine,
           unsigned char version) {
    std::vector<unsigned char> data{'M', 'D', 'T', 'A', 'D', 'D', '0', version};
    const auto put = [&](std::uint64_t x, int width = 4) {
        for (int i = 0; i < width; ++i)
            data.push_back(static_cast<unsigned char>(x >> (8 * i)));
    };
    put(machine.fingerprint, 8);
    put(machine.workers);
    put(rows.size());
    for (const auto row : rows) {
        put(row.first, 8);
        if constexpr (requires { row.last; })
            put(row.last, 8);
        put(row.scope);
        put(row.kernel);
    }
    std::uint32_t crc = 0xffffffffu;
    for (const auto byte : data) {
        crc ^= byte;
        for (int i = 0; i < 8; ++i)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    put(~crc);
    return data;
}

auto encode(std::initializer_list<Row> rows, Environment machine = env) {
    return table(rows, machine, '1');
}

auto ranges(std::initializer_list<Range> rows, Environment machine = env) {
    return table(rows, machine, '2');
}

// Independent fixture from Python struct.pack and zlib.crc32, including an
// empty prepared scope and different choices for dynamic and static n=7.
constexpr unsigned char embedded[] = {
    'M', 'D', 'T', 'A', 'D', 'D', '0', '2',
    0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23, 1, 1, 0, 0, 0, 4, 0, 0, 0,
    7, 0, 0, 0, 0, 0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0,
    32, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    7, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0,
    33, 0, 0, 0, 0, 0, 0, 0, 33, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0,
    0xff, 0x53, 0x8f, 0x94,
};
constexpr auto damaged = [] {
    auto bytes = std::to_array(embedded);
    bytes[24] ^= 1;
    return bytes;
}();
// Set the last static record to [33, 34] and install the matching zlib CRC.
// Even an earlier, otherwise valid static hit must disappear.
constexpr auto bad_static_range = [] {
    auto bytes = std::to_array(embedded);
    bytes[24 + 3 * 24 + 8] = 34;
    bytes[120] = 0x0d;
    bytes[121] = 0xe7;
    bytes[122] = 0x47;
    bytes[123] = 0xbd;
    return bytes;
}();
static_assert(profile_environment<embedded>() == env);
static_assert(static_backend<embedded, 7>() == Backend::NATIVE);
static_assert(static_backend<embedded, 33>() == Backend::SIMD);
static_assert(static_backend<embedded, 8>() == Backend::AUTO);
static_assert(static_backend<embedded, 32>() == Backend::AUTO);
static_assert(!profile_environment<damaged>().valid());
static_assert(static_backend<damaged, 7>() == Backend::AUTO);
static_assert(!profile_environment<bad_static_range>().valid());
static_assert(static_backend<bad_static_range, 7>() == Backend::AUTO);

TEST(TuningProfile, EmbeddedAndLoadedTablesAgree) {
    const auto profile = Profile::decode(embedded, env);
    ASSERT_TRUE(profile.valid());
    EXPECT_EQ(profile.lookup(7, Scope::api_out), Backend::SIMD);
    EXPECT_FALSE(profile.lookup(7, Scope::prepared_execute));
    EXPECT_EQ(profile.lookup(7, Scope::static_add), Backend::NATIVE);
    EXPECT_EQ(profile.lookup(33, Scope::static_add), Backend::SIMD);
    EXPECT_FALSE(profile.lookup(8, Scope::static_add));
    EXPECT_FALSE(Profile::decode(damaged, env).valid());
}

TEST(TuningProfile, InclusiveRangesRespectGapsAndScope) {
    auto profile = Profile::decode(
        ranges({{2, 4, 1, 2}, {6, 7, 1, 1}, {8, 8, 1, 2}, {10, 11, 1, 1},
                {2, 4, 2, 1}, {11, 11, 3, 2}}),
        env);
    ASSERT_TRUE(profile.valid());
    for (const auto n : {2, 3, 4, 8})
        EXPECT_EQ(profile.lookup(n, Scope::api_out), Backend::SIMD);
    for (const auto n : {6, 7, 10, 11})
        EXPECT_EQ(profile.lookup(n, Scope::api_out), Backend::NATIVE);
    for (const auto n : {0, 1, 5, 9, 12})
        EXPECT_FALSE(profile.lookup(n, Scope::api_out));
    EXPECT_FALSE(profile.lookup(SIZE_MAX, Scope::api_out));
    EXPECT_FALSE(profile.lookup(2, static_cast<Scope>(0)));
    EXPECT_FALSE(profile.lookup(2, static_cast<Scope>(UINT32_MAX)));
    EXPECT_EQ(profile.lookup(3, Scope::prepared_execute), Backend::NATIVE);
    EXPECT_EQ(profile.lookup(11, Scope::static_add), Backend::SIMD);
    const auto moved = std::move(profile);
    EXPECT_FALSE(profile.lookup(3, Scope::api_out));
    EXPECT_EQ(moved.lookup(3, Scope::api_out), Backend::SIMD);
}

TEST(TuningProfile, RejectInvalidRangesAndOrdering) {
    for (const auto &bytes :
         {ranges({{0, 7, 1, 2}}), ranges({{8, 7, 1, 2}}),
          ranges({{32, UINT64_MAX, 1, 1}}), ranges({{1, 2, 3, 2}}),
          ranges({{1, 2, 4, 2}}), ranges({{1, 2, 1, 4}}),
          ranges({{1, 7, 1, 2}, {7, 9, 1, 2}}),
          ranges({{1, 7, 1, 2}, {3, 5, 1, 1}}),
          ranges({{3, 7, 1, 2}, {1, 2, 1, 1}}),
          ranges({{1, 7, 2, 2}, {8, 9, 1, 1}}),
          ranges({{1, 1, 3, 2}, {1, 1, 3, 1}})}) {
        const auto profile = Profile::decode(bytes, env);
        EXPECT_FALSE(profile.valid());
        EXPECT_FALSE(profile.lookup(3, Scope::api_out));
    }
}

TEST(TuningProfile, RangesMustStayWithinOneAutoRegime) {
    const auto valid = [](std::uint64_t first, std::uint64_t last,
                          std::uint32_t workers) {
        const Environment machine{env.fingerprint, workers};
        return Profile::decode(ranges({{first, last, 2, 2}}, machine), machine)
            .valid();
    };
    EXPECT_TRUE(valid(1, 31, 4));
    EXPECT_FALSE(valid(31, 32, 1));
    EXPECT_TRUE(valid(32, 131071, 4));
    EXPECT_FALSE(valid(131071, 131072, 2));
    EXPECT_FALSE(valid(131071, 131072, 4));
    EXPECT_TRUE(valid(131071, 131072, 1));
    EXPECT_TRUE(valid(131071, 131072, 8));
    EXPECT_FALSE(valid(262143, 262144, 8));
    EXPECT_TRUE(valid(262144, 262145, 8));
}

TEST(TuningProfile, ExactSizeAndScope) {
    const auto bytes = encode({{7, 1, 2}, {64, 1, 1}, {7, 2, 1}});
    // Python struct.pack("<8sQII", ...) + pack("<QII", ...), zlib.crc32.
    EXPECT_EQ(std::vector<unsigned char>(bytes.end() - 4, bytes.end()),
              (std::vector<unsigned char>{0xb3, 0xe2, 0xd4, 0x74}));
    const auto profile = Profile::decode(bytes, env);
    ASSERT_TRUE(profile.valid());
    EXPECT_EQ(profile.environment(), env);
    EXPECT_EQ(profile.lookup(7, Scope::api_out), Backend::SIMD);
    EXPECT_EQ(profile.lookup(64, Scope::api_out), Backend::NATIVE);
    EXPECT_EQ(profile.lookup(7, Scope::prepared_execute), Backend::NATIVE);
    EXPECT_FALSE(profile.lookup(8, Scope::api_out));
    EXPECT_FALSE(profile.lookup(64, Scope::prepared_execute));
    const auto empty = Profile::decode(encode({}), env);
    EXPECT_TRUE(empty.valid());
    EXPECT_FALSE(empty.lookup(7, Scope::api_out));
}

TEST(TuningProfile, RejectMismatchedOrDamagedData) {
    auto bytes = encode({{7, 1, 1}});
    EXPECT_FALSE(Profile{}.valid());
    EXPECT_FALSE(Profile::load("", env).valid());
    EXPECT_FALSE(Profile::decode(bytes, {}).valid());
    EXPECT_FALSE(Profile::decode(bytes, {env.fingerprint, 2}).valid());
    EXPECT_FALSE(Profile::decode(bytes, {env.fingerprint + 1, 1}).valid());
    for (std::size_t n = 0; n < bytes.size(); ++n)
        EXPECT_FALSE(Profile::decode(std::span(bytes).first(n), env).valid());
    for (const auto pos : {0, 7, 20, 24, 40}) {
        bytes[pos] ^= 1;
        EXPECT_FALSE(Profile::decode(bytes, env).valid());
        bytes[pos] ^= 1;
    }
    bytes.push_back(0);
    EXPECT_FALSE(Profile::decode(bytes, env).valid());
    bytes.resize(28 + 16 * 65537);
    bytes[22] = 1;
    EXPECT_FALSE(Profile::decode(bytes, env).valid());
}

TEST(TuningProfile, RejectWholeTableOnBadRecord) {
    for (const auto &bytes :
         {encode({{0, 1, 1}}), encode({{UINT64_MAX, 1, 1}}),
          encode({{8, 3, 1}}), encode({{8, 1, 0}}), encode({{8, 1, 4}}),
          encode({{8, 1, 2}, {8, 1, 1}}), encode({{8, 1, 2}, {4, 1, 2}}),
          encode({{8, 2, 2}, {9, 1, 2}})}) {
        const auto profile = Profile::decode(bytes, env);
        EXPECT_FALSE(profile.valid());
        EXPECT_FALSE(profile.lookup(8, Scope::api_out));
    }
}

TEST(TuningProfile, OpenMpNeedsSupportedBuildAndEnoughWork) {
    constexpr Environment team{env.fingerprint, 4};
    EXPECT_FALSE(Profile::decode(encode({{32, 1, 3}}), env).valid());
    EXPECT_FALSE(Profile::decode(encode({{3, 1, 3}}, team), team).valid());
    EXPECT_FALSE(Profile::decode(ranges({{3, 5, 1, 3}}, team), team).valid());
    const auto profile = Profile::decode(encode({{32, 1, 3}}, team), team);
#ifdef MDTENSOR_USE_OPENMP
    EXPECT_EQ(profile.lookup(32, Scope::api_out), Backend::OPENMP);
#else
    EXPECT_FALSE(profile.valid());
#endif
}

#ifdef MDTENSOR_USE_OPENMP
TEST(TuningProfile, MultiworkerPlanNeedsAnActiveTeam) {
    if (omp_get_thread_limit() < 2 || !omp_get_max_active_levels())
        GTEST_SKIP() << "Two workers unavailable";
    struct Restore {
        int count = omp_get_max_threads();
        int dynamic = omp_get_dynamic();
        int levels = omp_get_max_active_levels();
        ~Restore() {
            omp_set_max_active_levels(levels);
            omp_set_dynamic(dynamic);
            omp_set_num_threads(count);
        }
    } restore;
    omp_set_dynamic(0);
    omp_set_num_threads(2);
    constexpr Environment team{env.fingerprint, 2};
    const auto bytes = encode({{33, 1, 3}, {33, 2, 3}}, team);
    const auto ctx = make_context(Profile::decode(bytes, team), team);

    using Vec = mdtensor::tensor<float, mdtensor::dims<1>>;
    Vec a(33), b(33), out(33);
    for (std::size_t i = 0; i < 33; ++i) {
        a(i) = static_cast<float>(i);
        b(i) = 2.f;
    }
    const auto p = mdtensor::exec::balanced;
    const auto d = ctx.add(p, a, b, out);
    ASSERT_TRUE(d.hit);
    EXPECT_EQ(d.backend, Backend::OPENMP);
    const auto plan = ctx.prepare_add(p, a, b, out);
    ASSERT_TRUE(plan.try_execute(a, b, out));
    for (std::size_t i = 0; i < 33; ++i)
        EXPECT_EQ(out(i), static_cast<float>(i) + 2.f);

    omp_set_max_active_levels(0);
    out(0) = -1.f;
    EXPECT_FALSE(plan.try_execute(a, b, out));
    EXPECT_EQ(out(0), -1.f);
    EXPECT_FALSE(ctx.add(p, a, b, out).hit);
    EXPECT_EQ(out(0), 2.f);
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
TEST(TuningProfile, ReadFloatingControlsWithoutChangingThem) {
    md_test::for_each_denormal_mode([] {
        EXPECT_EQ(detail::fp_mode(), __builtin_ia32_stmxcsr() & 0xffc0u);
    });
}
#endif

TEST(TuningProfile, EnvironmentRequiresKnownBuildAndOuterTeam) {
    for (const auto *id : {"", "unknown", "  \t"})
        EXPECT_FALSE(probe_environment(id).valid());
#ifdef MDTENSOR_USE_OPENMP
    bool nested{};
#pragma omp parallel num_threads(1)
    { nested = probe_environment("nested").valid(); }
    EXPECT_FALSE(nested);
#endif
    const auto host = probe_environment("default");
    if (!host.valid())
        GTEST_SKIP() << "No supported host probe under these test conditions";
    EXPECT_EQ(host.caller_fp, detail::fp_mode());
    EXPECT_EQ(host, probe_environment("default"));
    EXPECT_NE(host, probe_environment("different-build"));
}
} // namespace
