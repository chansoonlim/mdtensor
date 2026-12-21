// SPDX-License-Identifier: Apache-2.0
// Fixed-size choices are opt-in and independent of dynamic measurements.
#include "tests/common/gtest.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/static_tuning.hpp"
#endif

namespace {
namespace md = mdtensor;
namespace tuning = md::tuning;
using B = md::Backend;
template <std::size_t N> using Shape = md::extents<std::size_t, N>;
template <std::size_t N> using Vector = md::tensor<float, Shape<N>>;
using Volatile = md::core::mdarray<volatile float, Shape<3>,
                                   md::core::stdex::layout_right,
                                   std::array<float, 3>>;
static_assert(!tuning::detail::static_vector<Volatile>);
constexpr auto policy = md::exec::balanced;
constexpr tuning::Environment env{123, 1};

// Independent little-endian wire data with a zlib CRC32. The dynamic
// measurement at six elements must not leak into the static context.
constexpr unsigned char bytes[]{
    'M', 'D', 'T', 'A', 'D', 'D', '0', '2', 123, 0, 0, 0, 0, 0, 0, 0,
    1,   0,   0,   0,   3,   0,   0,   0,
    6,  0, 0, 0, 0, 0, 0, 0, 6,  0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0,
    3,  0, 0, 0, 0, 0, 0, 0, 3,  0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0,
    32, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0,
    1, 61, 60, 115};

static_assert(tuning::static_backend<bytes, 3>() == B::SIMD);
static_assert(tuning::static_backend<bytes, 6>() == B::AUTO);
static_assert(tuning::static_backend<bytes, 32>() == B::NATIVE);
static_assert([] {
    const auto ctx = tuning::make_static_context<bytes>(env);
    const Vector<3> a{{1, 2, 3}}, b{{5, 3, 1}};
    Vector<3> out{};
    const auto d = ctx.add(policy, a, b, out);
    return !d.hit && d.backend == B::NATIVE && out(0) == 6 && out(2) == 4;
}());

struct StaticAdd : testing::Test {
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
};

TEST_F(StaticAdd, ExactSizesWithMatchingEnvironmentOnly) {
    const auto ctx = tuning::make_static_context<bytes>(env);
    const Vector<3> a{{1, 2, 3}}, b{{5, 3, 1}};
    Vector<3> out{};
    const auto d = ctx.add(policy, a, b, out);
    EXPECT_TRUE(d.hit);
    EXPECT_EQ(d.reason, tuning::Reason::measured);
    EXPECT_EQ(d.backend, B::SIMD);
    EXPECT_MD_EQ(out, md::add(a, b));
    EXPECT_EQ(tuning::baseline_add(policy, a, b, out).backend, B::NATIVE);
    Vector<6> x{}, y{}, z{};
    EXPECT_EQ(ctx.add(policy, x, y, z).reason, tuning::Reason::profile_miss);
    Vector<32> p{}, q{}, r{};
    p(31) = 3;
    q(31) = 8;
    const auto serial = ctx.add(policy, p, q, r);
    EXPECT_TRUE(serial.hit);
    EXPECT_EQ(serial.backend, B::NATIVE);
    EXPECT_EQ(r(31), 11);

    for (const auto other : {tuning::Environment{124, 1},
                             tuning::Environment{123, 2},
                             tuning::Environment{}}) {
        const auto wrong = tuning::make_static_context<bytes>(other);
        EXPECT_FALSE(wrong.add(policy, a, b, out).hit);
        EXPECT_MD_EQ(out, md::add(a, b));
    }
}

TEST_F(StaticAdd, FallsBackForUnmeasuredCallsAndPreservesPolicies) {
    const auto ctx = tuning::make_static_context<bytes>(env);
    Vector<3> a{{1, 2, 3}}, b{{5, 3, 1}}, out{};
    const auto forced = ctx.add(md::exec::native, a, b, out);
    EXPECT_FALSE(forced.hit);
    EXPECT_EQ(forced.backend, B::NATIVE);
    EXPECT_FALSE(ctx.add(md::exec::accurate, a, b, out).hit);
    EXPECT_FALSE(ctx.add(md::exec::fast, a, b, out).hit);
    EXPECT_FALSE(ctx.add(policy, a, b, md::noalias(out)).hit);
    EXPECT_FALSE(ctx.add(policy, a, b, md::always_copy(out)).hit);
    out(0) = -1;
    EXPECT_FALSE(ctx.add(policy, a, b, out, false).hit);
    EXPECT_EQ(out(0), -1);
    EXPECT_FALSE(ctx.add(policy, a, b, out, true).hit);
    EXPECT_FALSE(ctx.add(policy, a, a, out).hit);
    EXPECT_FALSE(ctx.add(policy, a, Vector<1>{{4}}, out).hit);
    EXPECT_EQ(out(2), 7);
    md::tensor<double, Shape<3>> wide{};
    EXPECT_FALSE(ctx.add(policy, a, wide, wide).hit);
    md::tensor<float, md::dims<1>> dynamic(3);
    EXPECT_FALSE(ctx.add(policy, a, b, dynamic).hit);
    EXPECT_MD_EQ(dynamic, md::add(a, b));
    using L = md::core::stdex::layout_stride;
    float data[6]{};
    md::mdspan<float, Shape<3>, L> strided{
        data, L::mapping<Shape<3>>{Shape<3>{}, std::array<std::size_t, 1>{2}}};
    EXPECT_FALSE(ctx.add(policy, a, b, strided).hit);
    EXPECT_EQ(data[4], 4);
    EXPECT_EQ(data[3], 0);
}

TEST_F(StaticAdd, RechecksViewsBeforeWritesAndSnapshotsShiftedAliases) {
    const auto ctx = tuning::make_static_context<bytes>(env);
    float data[]{1, 2, 3, 4}, offset[]{4, 5, 6}, result[3]{};
    using View = md::mdspan<float, Shape<3>>;
    const md::mdspan<const float, Shape<3>> a(data);
    const View b(offset);
    EXPECT_TRUE(ctx.add(policy, a, b, View(result)).hit);
    EXPECT_EQ(result[2], 9);
    EXPECT_FALSE(ctx.add(policy, a, b, View(data + 1)).hit);
    EXPECT_EQ(data[0], 1);
    EXPECT_EQ(data[1], 5);
    EXPECT_EQ(data[2], 7);
    EXPECT_EQ(data[3], 9);
}

TEST_F(StaticAdd, PreservesSubnormalsAndRejectsStaleModes) {
    volatile float tiny = std::bit_cast<float>(std::uint32_t{1});
    Vector<3> a{}, b{}, out{};
    const auto ctx = tuning::make_static_context<bytes>(env);
    const auto initial = tuning::detail::fp_mode();
    md_test::for_each_denormal_mode([&] {
        a(2) = tiny;
        b(2) = tiny;
        const auto d = ctx.add(policy, a, b, out);
        EXPECT_EQ(d.hit, tuning::detail::fp_mode() == initial);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(out(2)), 2u);
        const auto current = tuning::make_static_context<bytes>(env);
        EXPECT_TRUE(current.add(policy, a, b, out).hit);
        EXPECT_EQ(std::bit_cast<std::uint32_t>(out(2)), 2u);
    });
}

#ifdef MDTENSOR_USE_OPENMP
TEST_F(StaticAdd, RejectsChangedWorkersAndNestedTeams) {
    const auto ctx = tuning::make_static_context<bytes>(env);
    Vector<3> a{}, b{}, out{};
    omp_set_num_threads(2);
    EXPECT_FALSE(ctx.add(policy, a, b, out).hit);
    omp_set_num_threads(1);
    bool hit = true;
#pragma omp parallel num_threads(1)
    { hit = ctx.add(policy, a, b, out).hit; }
    EXPECT_FALSE(hit);
}
#endif
} // namespace
