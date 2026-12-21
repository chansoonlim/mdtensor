// SPDX-License-Identifier: Apache-2.0
// Synthetic fixtures override AUTO without timing thresholds.
#include "tests/common/gtest.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <concepts>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/mdtensor.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace tuning = md::tuning;
using B = md::Backend;
using View = md::mdspan<float, md::dims<1>>;
constexpr auto policy = md::exec::balanced;
constexpr tuning::Environment env{123, 1};

// MDTADD01 with two independent winners and a zlib CRC32. At length 8 only
// api_out chooses SIMD. At length 32 only prepared_execute chooses NATIVE.
constexpr unsigned char packed[]{
    'M', 'D', 'T', 'A', 'D', 'D', '0', '1', 123, 0, 0, 0, 0, 0, 0, 0,
    1,   0,   0,   0,   2,   0,   0,   0,
    8,   0,   0,   0,   0,   0,   0,   0,   1,   0, 0, 0, 2, 0, 0, 0,
    32,  0,   0,   0,   0,   0,   0,   0,   2,   0, 0, 0, 1, 0, 0, 0,
    148, 242, 245, 124};

struct AddTuning : testing::Test {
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

    static auto context() {
        return tuning::make_context(tuning::Profile::decode(packed, env), env);
    }
};

// Dynamic extents can be used in a constant expression. Never inspect
// machine state or order pointers into unrelated arrays on that path.
static_assert([] {
    float a[]{1, 2}, b[]{3, 4}, z[2]{};
    const View out(z, 2);
    const auto r = md::add(View(a, 2), View(b, 2), out);
    return r.data_handle() == z && z[0] == 4 && z[1] == 6;
}());

TEST_F(AddTuning, PublicPackedAddReturnsTheSuppliedViewAndSharesAuto) {
    for (std::size_t n : {1u, 7u, 31u, 32u, 33u, 64u, 129u}) {
        const auto a = md::ones<float>(n);
        const auto b = md::full<float>(n, 2.f);
        auto out = md::zeros<float>(n);
        auto result = md::add(a, b, out);
        static_assert(std::same_as<decltype(result), View>);
        EXPECT_EQ(result.data_handle(), out.data());
        EXPECT_MD_EQ(result, md::full<float>(n, 3.f));

        const View view = result;
        view(0) = -1.f;
        auto explicit_dtype = md::add<float>(policy, a, b, view);
        static_assert(std::same_as<decltype(explicit_dtype), View>);
        EXPECT_EQ(explicit_dtype.data_handle(), result.data_handle());
        EXPECT_EQ(view(0), 3.f);
        view(0) = -2.f;
        const auto baseline = tuning::baseline_add(policy, a, b, view);
        EXPECT_EQ(baseline.backend, n < 32 ? B::NATIVE : B::SIMD);
        EXPECT_EQ(baseline.reason, tuning::Reason::baseline);
        EXPECT_FALSE(baseline.hit);
        EXPECT_EQ(view(0), 3.f);
    }
}

TEST_F(AddTuning, PublicPackedAddFallsBackBeforeAnyUnsafeWrite) {
    float data[]{1, 2, 3, 4, 5}, b[]{1, 2, 3, 4};
    const View a(data, 4), rhs(b, 4), shifted(data + 1, 4);
    EXPECT_EQ(tuning::detail::length(a, rhs, shifted), 0u);
    static_cast<void>(md::add(a, rhs, shifted));
    for (std::size_t i = 0; i < 4; ++i)
        EXPECT_EQ(shifted(i), 2.f * (i + 1));
    const auto scalar = md::ones<float>(1);
    static_cast<void>(md::add(a, scalar, a));
    EXPECT_EQ(a(0), 2.f);
    EXPECT_EQ(a(3), 7.f);
    auto out = md::full<float>(4, -1.f);
    EXPECT_THROW((void)md::add(a, View(b, 3), out), std::invalid_argument);
    EXPECT_MD_EQ(out, md::full<float>(4, -1.f));
    static_cast<void>(md::add(policy, a, rhs, out, false));
    EXPECT_MD_EQ(out, md::full<float>(4, -1.f));
    auto empty = md::zeros<float>(0);
    EXPECT_THROW((void)md::add(a, rhs, empty), std::invalid_argument);
    EXPECT_EQ(md::add(empty, empty, empty).size(), 0u);
}

TEST_F(AddTuning, WiderStorageDoesNotChangeCalculationPrecision) {
    const auto a = md::full<float>(32, 16777216.f);
    const auto b = md::ones<float>(32);
    auto out = md::zeros<double>(32);
    static_cast<void>(md::add(a, b, out));
    EXPECT_EQ(out(0), 16777216.);
    static_cast<void>(md::add<double>(a, b, out));
    EXPECT_EQ(out(0), 16777217.);
}

TEST_F(AddTuning, ExactMatchIsScopedAndOptIn) {
    const auto ctx = context();
    const auto a = md::ones<float>(8);
    const auto b = md::full<float>(8, 2.f);
    auto out = md::zeros<float>(8);
    const auto baseline = tuning::baseline_add(policy, a, b, out);
    EXPECT_FALSE(baseline.hit);
    EXPECT_EQ(baseline.backend, B::NATIVE);
    const auto selected = ctx.add(policy, a, b, out);
    EXPECT_TRUE(selected.hit);
    EXPECT_EQ(selected.backend, B::SIMD);
    EXPECT_MD_EQ(out, md::full<float>(8, 3.f));
    const auto plan = ctx.prepare_add(policy, a, b, out);
    EXPECT_FALSE(plan.has_selection());
    out(0) = -12.f;
    EXPECT_FALSE(plan.try_execute(a, b, out));
    EXPECT_EQ(out(0), -12.f);
    EXPECT_FALSE(plan.execute(a, b, out).hit);
    EXPECT_EQ(out(0), 3.f);
    const auto native = ctx.add(md::exec::native, a, b, out);
    EXPECT_FALSE(native.hit);
    EXPECT_EQ(native.backend, B::NATIVE);
    EXPECT_FALSE(ctx.add(md::exec::simd, a, b, out).hit);
    EXPECT_FALSE(ctx.add(md::exec::fast, a, b, out).hit);
    EXPECT_FALSE(ctx.add(md::exec::accurate, a, b, out).hit);

    const tuning::Environment changed_fp{
        123, 1, tuning::detail::fp_mode() ^ 0x8000u};
    const auto stale = tuning::make_context(
        tuning::Profile::decode(packed, changed_fp), changed_fp);
    EXPECT_EQ(stale.add(policy, a, b, out).reason,
              tuning::Reason::environment_changed);

    const auto other = tuning::make_context(
        tuning::Profile::decode(packed, env), tuning::Environment{124, 1});
    EXPECT_FALSE(other.add(policy, a, b, out).hit);
    EXPECT_FALSE(tuning::Context{}.add(policy, a, b, out).hit);
}

TEST_F(AddTuning, RebindsSafelyWithoutKeepingInputsOrContextAlive) {
    const auto plan = [] {
        const auto a = md::ones<float>(32);
        const auto b = md::ones<float>(32);
        auto out = md::full<float>(32, -1.f);
        const auto ctx = context();
        auto prepared = ctx.prepare_add(policy, a, b, out);
        EXPECT_TRUE(prepared.has_selection());
        EXPECT_EQ(out(0), -1.f);
        EXPECT_FALSE(ctx.add(policy, a, b, out).hit);
        return prepared;
    }();

    float data[33]{}, values[32]{}, dst[32]{};
    View a(data, 32), b(values, 32), out(dst, 32);
    for (std::size_t i = 0; i < 32; ++i)
        a(i) = static_cast<float>(i);
    const auto decision = plan.execute(a, b, out);
    EXPECT_TRUE(decision.hit);
    EXPECT_EQ(decision.backend, B::NATIVE);
    EXPECT_MD_EQ(out, a);
    b(0) = 5.f;
    EXPECT_TRUE(plan.try_execute(a, b, out));
    EXPECT_EQ(out(0), 5.f);

    View short_a(data, 8), short_b(values, 8), short_out(dst, 8);
    short_out(0) = -8.f;
    EXPECT_FALSE(plan.try_execute(short_a, short_b, short_out));
    EXPECT_EQ(short_out(0), -8.f);
    const auto changed = plan.execute(short_a, short_b, short_out);
    EXPECT_FALSE(changed.hit);
    EXPECT_EQ(changed.backend, B::NATIVE);
    EXPECT_THROW((void)plan.execute(a, b, short_out), std::invalid_argument);
    View shifted(data + 1, 32);
    EXPECT_FALSE(plan.try_execute(a, b, shifted));
    EXPECT_EQ(shifted(0), 1.f);
    EXPECT_FALSE(plan.execute(a, b, shifted).hit);
    EXPECT_EQ(shifted(0), 5.f);
    for (std::size_t i = 1; i < 32; ++i)
        EXPECT_EQ(shifted(i), static_cast<float>(i));
}

TEST_F(AddTuning, RejectsDifferentShapesLayoutsTypesAndAccessContracts) {
    const auto ctx = context();
    auto a = md::ones<float>(8);
    const auto b = md::ones<float>(8);
    auto out = md::zeros<float>(8);
    EXPECT_FALSE(ctx.add(policy, a, b, out, false).hit);
    EXPECT_EQ(out(0), 0.f);
    EXPECT_FALSE(ctx.add(policy, a, b, out, true).hit);
    EXPECT_FALSE(ctx.add(policy, a, b, md::noalias(out)).hit);
    EXPECT_FALSE(ctx.add(policy, a, b, md::always_copy(out)).hit);
    EXPECT_FALSE(ctx.add(policy, a, b, a).hit);
    EXPECT_EQ(a(0), 2.f);
    EXPECT_FALSE(ctx.add(policy, a, a, out).hit);
    EXPECT_FALSE(ctx.add(policy, a, md::ones<float>(1), out).hit);
    auto wide = md::zeros<double>(8);
    EXPECT_FALSE(ctx.add(policy, a, md::ones<double>(8), wide).hit);
    md::tensor<float, md::extents<std::size_t, 8>> fixed{};
    EXPECT_FALSE(ctx.add(policy, a, b, fixed).hit);

    const auto row = md::ones<float>(md::dims<2>{1, 8});
    auto matrix = md::zeros<float>(md::dims<2>{1, 8});
    EXPECT_FALSE(ctx.add(policy, row, b, matrix).hit);
    auto empty = md::empty<float>(0);
    EXPECT_FALSE(ctx.add(policy, empty, empty, empty).hit);
    using L = md::core::stdex::layout_stride;
    using E = md::dims<1>;
    float data[16]{};
    md::mdspan<float, E, L> strided{
        data, L::mapping<E>{E{8}, std::array<std::size_t, 1>{2}}};
    EXPECT_FALSE(ctx.add(policy, a, b, strided).hit);
    for (std::size_t i = 0; i < 16; ++i)
        EXPECT_EQ(data[i], i % 2 ? 0.f : 3.f);
}

TEST_F(AddTuning, MissUsesAutoAndRevalidatesReboundOperands) {
    const auto ctx = context();
    const auto a = md::ones<float>(33);
    const auto b = md::full<float>(33, 3.f);
    auto out = md::zeros<float>(33);
    const auto plan = ctx.prepare_add(policy, a, b, out);
    EXPECT_FALSE(plan.has_selection());
    for (const auto d : {ctx.add(policy, a, b, out), plan.execute(a, b, out)}) {
        EXPECT_FALSE(d.hit);
        EXPECT_EQ(d.reason, tuning::Reason::profile_miss);
        EXPECT_EQ(d.backend, B::SIMD);
    }
    EXPECT_MD_EQ(out, md::full<float>(33, 4.f));
    auto x = md::ones<float>(5);
    const auto scalar = md::full<float>(1, 2.f);
    auto y = md::zeros<float>(5);
    EXPECT_EQ(plan.execute(x, x, y).backend, B::NATIVE);
    EXPECT_MD_EQ(y, md::full<float>(5, 2.f));
    EXPECT_FALSE(plan.execute(x, scalar, x).hit);
    EXPECT_MD_EQ(x, md::full<float>(5, 3.f));
    EXPECT_THROW((void)plan.execute(a, b, y), std::invalid_argument);
    EXPECT_THROW((void)ctx.add(policy, a, b, y), std::invalid_argument);
}

TEST_F(AddTuning, MissDoesNotAcquireAMeasuredChoiceOnRebind) {
    const auto a = md::ones<float>(8);
    const auto b = md::ones<float>(8);
    auto out = md::zeros<float>(8);
    const auto miss = context().prepare_add(policy, a, b, out);
    ASSERT_FALSE(miss.has_selection());

    // There is a measured prepared record at 32, but an existing miss
    // must follow current AUTO without searching or touching a new record.
    auto x = md::ones<float>(32);
    const auto y = md::full<float>(32, 2.f);
    auto z = md::full<float>(32, -1.f);
    EXPECT_FALSE(miss.try_execute(x, y, z));
    EXPECT_EQ(z(0), -1.f);
    const auto d = miss.execute(x, y, z);
    EXPECT_FALSE(d.hit);
    EXPECT_EQ(d.reason, tuning::Reason::profile_miss);
    EXPECT_EQ(d.backend, B::SIMD);
    EXPECT_MD_EQ(z, md::full<float>(32, 3.f));

    // An unselected plan still has to stage overlapping input storage.
    float data[33]{};
    View src(data, 32), shifted(data + 1, 32);
    for (std::size_t i = 0; i < 32; ++i)
        src(i) = static_cast<float>(i);
    EXPECT_FALSE(miss.execute(src, y, shifted).hit);
    for (std::size_t i = 0; i < 32; ++i)
        EXPECT_EQ(shifted(i), static_cast<float>(i) + 2.f);
}

TEST_F(AddTuning, PackedMissReportsTheCurrentLoopAcrossBothCrossovers) {
    const auto ctx = context();
    const auto seed = md::ones<float>(7);
    const auto rhs = md::ones<float>(7);
    auto dst = md::zeros<float>(7);
    const auto plan = ctx.prepare_add(policy, seed, rhs, dst);
    ASSERT_FALSE(plan.has_selection());
#ifdef MDTENSOR_USE_OPENMP
    omp_set_num_threads(2);
#endif
    // Rebind one unselected plan. The table contains other lengths and
    // neither the original size nor the preparation team selects the loop.
    for (const auto n : {0u, 1u, 31u, 33u, 131071u, 131072u}) {
        const auto a = md::ones<float>(n);
        const auto b = md::full<float>(n, 2.f);
        auto out = md::zeros<float>(n);
        const auto baseline = tuning::baseline_add(policy, a, b, out);
        if (!n) {
            EXPECT_EQ(baseline.backend, B::AUTO);
        }
        for (const bool prepared : {false, true}) {
            if (n)
                out(n - 1) = -1.f;
            const auto d = prepared ? plan.execute(a, b, out)
                                    : ctx.add(policy, a, b, out);
            EXPECT_EQ(d.backend, baseline.backend);
            EXPECT_EQ(d.reason, tuning::Reason::profile_miss);
            EXPECT_FALSE(d.hit);
            if (n) {
                EXPECT_EQ(out(n - 1), 3.f);
            }
        }
    }
}

TEST_F(AddTuning, LoopExecutorValidatesEachCallOnHitsMissesAndOtherPolicies) {
    float data[33]{}, values[32]{}, dst[32]{};
    const View a(data, 32), b(values, 32), out(dst, 32);
    const auto check = [&](const auto &plan, bool selected) {
        ASSERT_EQ(plan.has_selection(), selected);
        int calls = 0;
        plan.with_executor([&](auto execute) {
            ++calls;
            static_assert(std::same_as<decltype(execute(a, b, out)), void>);
            static_assert(!std::invocable<decltype(execute), View, View,
                                          std::nullopt_t>);
            for (std::size_t i = 0; i < 32; ++i) {
                a(i) = static_cast<float>(i);
                b(i) = 3.f;
                out(i) = -1.f;
            }
            for (int k = 0; k < 3; ++k) {
                b(0) = static_cast<float>(k);
                execute(a, b, out);
                EXPECT_EQ(out(0), b(0));
                EXPECT_EQ(out(31), 34.f);
            }
            execute(View(data, 8), View(values, 1), View(dst, 8));
            EXPECT_EQ(out(7), 9.f);
            EXPECT_THROW(execute(a, b, View(dst, 8)), std::invalid_argument);
            EXPECT_EQ(out(7), 9.f);
            execute(a, b, View(data + 1, 32));
            for (std::size_t i = 0; i < 32; ++i)
                EXPECT_EQ(data[i + 1], static_cast<float>(i) + b(i));
        });
        EXPECT_EQ(calls, 1);
    };
    check(context().prepare_add(policy, a, b, out), true);
    check(tuning::Context{}.prepare_add(policy, a, b, out), false);
    check(context().prepare_add(md::exec::native, a, b, out), false);
}

TEST_F(AddTuning, SelectedExecutorOwnsItsPlanAndSurvivesEnvironmentChanges) {
    float data[32]{}, values[32]{}, dst[32]{};
    const View a(data, 32), b(values, 32), out(dst, 32);
    std::function<void(View, View, View)> execute;
    context().prepare_add(policy, a, b, out).with_executor(
        [&](auto call) { execute = call; });
    a(31) = 4.f;
    b(31) = 3.f;
    execute(a, b, out);
    EXPECT_EQ(out(31), 7.f);
#ifdef MDTENSOR_USE_OPENMP
    omp_set_num_threads(2);
#endif
    b(31) = 1.f;
    execute(a, b, out);
    EXPECT_EQ(out(31), 5.f);
}

TEST_F(AddTuning, VolatileOwnerStaysOnTheOrdinaryPath) {
    // value_type removes cv qualifiers, but element_type retains them.
    using V = md::core::mdarray<volatile float, md::dims<1>,
                                md::core::stdex::layout_right,
                                std::vector<float>>;
    static_assert(!tuning::detail::packed_vector<V>);
    V a(8);
    a(0) = 5;
    const auto b = md::ones<float>(8);
    auto out = md::zeros<float>(8);
    EXPECT_FALSE(context().add(policy, a, b, out).hit);
    EXPECT_EQ(out(0), 6.f);
}

struct Reader : md::core::stdex::default_accessor<const float> {
    using offset_policy = Reader;
    int *reads;
    reference access(data_handle_type ptr, std::size_t i) const {
        ++*reads;
        return ptr[i];
    }
};

TEST_F(AddTuning, CustomReadsSurviveStagingWithoutBecomingProfileHits) {
    const auto ctx = context();
    using E = md::dims<1>;
    using L = md::core::stdex::layout_right;
    float data[8]{};
    int reads = 0;
    const md::mdspan<const float, E, L, Reader> a{
        data, L::mapping<E>{E{8}}, Reader{{}, &reads}};
    const auto b = md::ones<float>(8);
    auto out = md::zeros<float>(8);
    EXPECT_FALSE(ctx.add(policy, a, b, out, false).hit);
    EXPECT_EQ(reads, 0);
    EXPECT_FALSE(ctx.add(policy, a, b, out).hit);
    EXPECT_EQ(reads, 8);
    EXPECT_MD_EQ(out, b);
    reads = 0;
    static_cast<void>(md::add(a, b, out));
    EXPECT_EQ(reads, 8);
    EXPECT_MD_EQ(out, b);
}

TEST_F(AddTuning, PreservesGradualUnderflowAcrossModes) {
    volatile float tiny = std::bit_cast<float>(std::uint32_t{1});
    auto a = md::ones<float>(32);
    auto b = md::ones<float>(32);
    auto out = md::zeros<float>(32);
    const auto plan = context().prepare_add(policy, a, b, out);
    const auto miss = tuning::Context{}.prepare_add(policy, a, b, out);
    const auto initial = tuning::detail::fp_mode();
    md_test::for_each_denormal_mode([&] {
        a(0) = tiny;
        b(0) = tiny;
        static_cast<void>(md::add(a, b, out));
        EXPECT_EQ(std::bit_cast<std::uint32_t>(out(0)), 2u);
        out(0) = -1.f;
        const auto d = plan.execute(a, b, out);
        const bool same = tuning::detail::fp_mode() == initial;
        EXPECT_EQ(d.hit, same);
        EXPECT_EQ(d.reason, same ? tuning::Reason::measured
                                 : tuning::Reason::environment_changed);
        EXPECT_EQ(d.backend, same ? B::NATIVE : B::SIMD);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(out(0)), 2u);
        for (const auto &p : {plan, miss}) {
            p.with_executor([&](auto execute) {
                out(0) = -1.f;
                execute(a, b, out);
                EXPECT_EQ(std::bit_cast<std::uint32_t>(out(0)), 2u);
            });
        }
    });
}

#ifdef MDTENSOR_USE_OPENMP
TEST_F(AddTuning, PublicAutoAndObserverRespectOpenMpCrossover) {
    omp_set_num_threads(2);
    for (std::size_t n : {131071u, 131072u, 131073u}) {
        const auto a = md::ones<float>(n);
        const auto b = md::full<float>(n, 2.f);
        auto out = md::zeros<float>(n);
        static_cast<void>(md::add(a, b, out));
        EXPECT_EQ(out(n - 1), 3.f);
        out(n - 1) = -1.f;
        const auto baseline = tuning::baseline_add(policy, a, b, out);
        EXPECT_EQ(baseline.backend, n < 131072 ? B::SIMD : B::OPENMP);
        EXPECT_EQ(out(n - 1), 3.f);
    }
}

TEST_F(AddTuning, ActiveTeamUsesAutoWithoutLosingTheFallbackReason) {
    if (omp_get_thread_limit() < 2 || omp_get_max_active_levels() == 0)
        GTEST_SKIP() << "Requires an active OpenMP team";
    const auto ctx = context();
    float data[33]{}, values[32]{}, dst[32]{};
    const View a(data, 32), b(values, 32), out(dst, 32);
    for (std::size_t i = 0; i < 32; ++i) {
        a(i) = static_cast<float>(i);
        b(i) = 3.f;
    }
    const auto plan = ctx.prepare_add(policy, a, b, out);
    ASSERT_TRUE(plan.has_selection());
    tuning::Decision direct, prepared, alias;
    bool active = false, tried = true;
    float untouched{}, direct_value{}, prepared_value{};
#pragma omp parallel num_threads(2)
    {
#pragma omp master
        {
            active = omp_in_parallel();
            direct = ctx.add(policy, View(data, 8), View(values, 8),
                             View(dst, 8));
            direct_value = out(7);
            out(7) = -1.f;
            tried = plan.try_execute(a, b, out);
            untouched = out(7);
            prepared = plan.execute(a, b, out);
            prepared_value = out(31);
            alias = plan.execute(a, b, View(data + 1, 32));
        }
    }
    ASSERT_TRUE(active);
    for (const auto d : {direct, prepared, alias}) {
        EXPECT_FALSE(d.hit);
        EXPECT_EQ(d.reason, tuning::Reason::environment_changed);
    }
    EXPECT_EQ(direct.backend, B::NATIVE);
    EXPECT_EQ(prepared.backend, B::SIMD);
    EXPECT_EQ(direct_value, 10.f);
    EXPECT_FALSE(tried);
    EXPECT_EQ(untouched, -1.f);
    EXPECT_EQ(prepared_value, 34.f);
    for (std::size_t i = 0; i < 32; ++i)
        EXPECT_EQ(data[i + 1], static_cast<float>(i) + 3.f);
}

TEST_F(AddTuning, ChangedWorkersAndNestedTeamsInvalidatePreparedChoices) {
    const auto a = md::ones<float>(32);
    const auto b = md::ones<float>(32);
    auto out = md::zeros<float>(32);
    const auto plan = context().prepare_add(policy, a, b, out);
    ASSERT_TRUE(plan.execute(a, b, out).hit);
    omp_set_num_threads(2);
    EXPECT_FALSE(plan.execute(a, b, out).hit);
    omp_set_num_threads(1);
    bool hit = true;
#pragma omp parallel num_threads(1)
    { hit = plan.execute(a, b, out).hit; }
    EXPECT_FALSE(hit);
    EXPECT_MD_EQ(out, md::full<float>(32, 2.f));
}
#endif
} // namespace
