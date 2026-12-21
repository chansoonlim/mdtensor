// SPDX-License-Identifier: Apache-2.0
// Synthetic fixtures override AUTO without timing thresholds.
#include "tests/common/gtest.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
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
}

TEST_F(AddTuning, PreservesGradualUnderflowAcrossModes) {
    volatile float tiny = std::bit_cast<float>(std::uint32_t{1});
    auto a = md::ones<float>(32);
    auto b = md::ones<float>(32);
    auto out = md::zeros<float>(32);
    const auto plan = context().prepare_add(policy, a, b, out);
    const auto initial = tuning::detail::fp_mode();
    md_test::for_each_denormal_mode([&] {
        a(0) = tiny;
        b(0) = tiny;
        const auto d = plan.execute(a, b, out);
        EXPECT_EQ(d.hit, tuning::detail::fp_mode() == initial);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(out(0)), 2u);
    });
}

#ifdef MDTENSOR_USE_OPENMP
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
