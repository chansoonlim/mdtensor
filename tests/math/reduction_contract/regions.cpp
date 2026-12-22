/**
 * @file
 * @brief Count OpenMP entries for elementwise operations and reductions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <optional>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/linalg/norm.hpp"
#include "mdtensor/logic/less.hpp"
#include "mdtensor/math/add.hpp"
#include "mdtensor/math/divide.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/multiply.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sin.hpp"
#include "mdtensor/math/subtract.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;

namespace {
std::atomic<unsigned> regions{0};
constexpr auto policy = md::exec::openmp;
constexpr auto first = md::axes<0>{};
} // namespace

#if defined(__x86_64__)
namespace {
constexpr unsigned daz = 1u << 6, ftz = 1u << 15;
constexpr std::array modes{0u, daz, ftz, daz | ftz};
struct MixedTeam {
    int size = 0;
    std::array<unsigned, 4> before{}, after{};
};
MixedTeam *observe = nullptr;
} // namespace
#endif

extern "C" void __real_GOMP_parallel(void (*)(void *), void *, unsigned,
                                     unsigned);
extern "C" void __wrap_GOMP_parallel(void (*fn)(void *), void *arg,
                                     unsigned workers, unsigned flags) {
    ++regions;
#if defined(__x86_64__)
    if (observe) {
        // Configure and restore the very threads that execute the kernel.
        // A separate warmup team need not contain the same workers.
        struct Call {
            void (*body)(void *);
            void *data;
        } call{fn, arg};
        const auto mixed = [](void *ptr) {
            auto &c = *static_cast<Call *>(ptr);
            const unsigned id = omp_get_thread_num();
            if (id == 0)
                observe->size = omp_get_num_threads();
            const unsigned saved = __builtin_ia32_stmxcsr();
            if (id < modes.size()) {
                __builtin_ia32_ldmxcsr((saved & ~(daz | ftz)) | modes[id]);
                observe->before[id] = __builtin_ia32_stmxcsr() & (daz | ftz);
            }
            c.body(c.data);
            if (id < modes.size())
                observe->after[id] = __builtin_ia32_stmxcsr() & (daz | ftz);
            __builtin_ia32_ldmxcsr(saved);
        };
        return __real_GOMP_parallel(mixed, &call, workers, flags);
    }
#endif
    __real_GOMP_parallel(fn, arg, workers, flags);
}

namespace {
struct ElementwiseDispatch : testing::Test {
    int count = omp_get_max_threads();
    int dynamic = omp_get_dynamic();
    void SetUp() override { omp_set_dynamic(0); }
    void TearDown() override {
        omp_set_num_threads(count);
        omp_set_dynamic(dynamic);
    }
};
} // namespace

TEST_F(ElementwiseDispatch, PackedFloatAutoBoundaries) {
    // Count region entries independently of the team granted by the runtime.
    for (int workers : {4, 8}) {
        SCOPED_TRACE(workers);
        omp_set_num_threads(workers);
        const std::size_t arithmetic = workers == 4 ? 49152 : 65536;
        const std::size_t sine = workers == 4 ? 4096 : 8192;
        for (auto n : {sine - 1, sine, arithmetic - 1, arithmetic}) {
            SCOPED_TRACE(n);
            const auto a = md::ones<float>(md::dims<1>{n});
            const auto b = md::ones<float>(md::dims<1>{n});
            auto out = md::ones<float>(md::dims<1>{n});
            const unsigned expected = n >= arithmetic;
            regions = 0;
            static_cast<void>(md::add(a, b, out));
            EXPECT_EQ(regions.exchange(0), expected);
            EXPECT_EQ(out(n - 1), 2.f);
            static_cast<void>(md::subtract(a, b, out));
            EXPECT_EQ(regions.exchange(0), expected);
            EXPECT_EQ(out(n - 1), 0.f);
            static_cast<void>(md::multiply(a, b, out));
            EXPECT_EQ(regions.exchange(0), expected);
            EXPECT_EQ(out(n - 1), 1.f);
            static_cast<void>(md::divide(a, b, out));
            EXPECT_EQ(regions.exchange(0), expected);
            EXPECT_EQ(out(n - 1), 1.f);
            static_cast<void>(md::sin(a, out));
            EXPECT_EQ(regions.load(), n >= sine ? 1u : 0u);
            EXPECT_FLOAT_EQ(out(n - 1), std::sin(1.f));
        }
    }
}

TEST_F(ElementwiseDispatch, GeneralAndExplicitBackends) {
    omp_set_num_threads(4);
    constexpr std::size_t n = 65536;
    const auto a = md::ones<float>(md::dims<1>{n});
    const auto b = md::ones<float>(md::dims<1>{n});
    const auto mask = md::ones<bool>(md::dims<1>{n});
    const auto wide = md::ones<double>(md::dims<1>{n});
    const auto short_input = md::ones<float>(md::dims<1>{7});
    auto out = md::ones<float>(md::dims<1>{n});
    regions = 0;
    static_cast<void>(md::add(a, b, out, mask));
    static_cast<void>(md::multiply(a, 2.f, out));
    static_cast<void>(md::sin(wide));
    static_cast<void>(md::add(md::exec::simd, a, b, out));
    static_cast<void>(md::sin(md::exec::native, a, out));
    EXPECT_EQ(regions.load(), 0u);
    static_cast<void>(md::sin(policy, short_input));
    EXPECT_EQ(regions.load(), 1u);

    omp_set_num_threads(1);
    regions = 0;
    static_cast<void>(md::add(a, b, out));
    static_cast<void>(md::sin(a, out));
    EXPECT_EQ(regions.load(), 0u);
}

TEST_F(ElementwiseDispatch, AutoAvoidsNestedRegions) {
    omp_set_num_threads(4);
    const auto a = md::ones<float>(md::dims<1>{65536});
    const auto b = md::ones<float>(md::dims<1>{65536});
    auto out = md::ones<float>(md::dims<1>{65536});
    bool active = false;
    regions = 0;
#pragma omp parallel
    {
#pragma omp single
        {
            active = omp_in_parallel();
            static_cast<void>(md::add(a, b, out));
            static_cast<void>(md::sin(a, out));
        }
    }
    if (!active)
        GTEST_SKIP() << "Runtime did not grant an active outer team";
    EXPECT_EQ(regions.load(), 1u);
    EXPECT_FLOAT_EQ(out(0), std::sin(1.f));
}

#if defined(__x86_64__)
TEST(ComparisonDispatch, MixedWorkerModesAtAutoThreshold) {
    struct Restore {
        int count = omp_get_max_threads();
        int dynamic = omp_get_dynamic();
        ~Restore() {
            observe = nullptr;
            omp_set_num_threads(count);
            omp_set_dynamic(dynamic);
        }
    } restore;
    omp_set_dynamic(0);
    omp_set_num_threads(4);
    for (const unsigned n : {131071u, 131072u}) {
        SCOPED_TRACE(n);
        md::tensor<float, md::dims<1>> a(n), b(n);
        for (unsigned i = 0; i < n; ++i) {
            a(i) = std::bit_cast<float>(i % 2 ? 0x80000001u : 1u);
            b(i) = 0.f;
        }
        MixedTeam team;
        regions = 0;
        observe = &team;
        const auto out = md::less(md::exec::accurate, a, b);
        observe = nullptr;
        EXPECT_EQ(regions.load(), n == 131072 ? 1u : 0u);
        EXPECT_EQ(team.size, n == 131072 ? 4 : 0);
        if (team.size) {
            EXPECT_EQ(team.before, modes);
            EXPECT_EQ(team.after, modes);
        }
        for (unsigned i = 0; i < n; ++i)
            ASSERT_EQ(out(i), i % 2 != 0) << "index " << i;
    }
}
#endif

TEST(NumericReduction, OneRegionPerPass) {
    for (int cols : {0, 37, 512}) {
        SCOPED_TRACE(cols);
        constexpr int rows = 512;
        auto x = md::ones<int>(md::dims<2>{rows, cols});
        auto mask = md::ones<bool>(md::dims<2>{rows, 1});
        for (int i = 0; i < rows; ++i) {
            mask(i, 0) = i % 2;
            for (int j = 0; j < cols; ++j)
                x(i, j) = i + j;
        }
        auto out = md::ones<int>(md::dims<1>{cols});
        const unsigned passes = cols == 0 ? 0 : 1;

        regions = 0;
        static_cast<void>(md::sum<int>(policy, x, first, out, 7, mask));
        EXPECT_EQ(regions.load(), passes);
        // Sum of the first 256 odd numbers plus one offset per selected row.
        for (int j = 0; j < cols; ++j) {
            EXPECT_EQ(out(j), 7 + (rows / 2) * (rows / 2 + j));
        }

        regions = 0;
        const auto hi = md::max<int>(policy, x, first);
        EXPECT_EQ(regions.load(), passes);
        for (int j = 0; j < cols; ++j)
            EXPECT_EQ(hi(j), rows - 1 + j);

        // A supplied output requires checking all selections before writing.
        regions = 0;
        static_cast<void>(
            md::min<int>(policy, x, first, out, std::nullopt, mask));
        EXPECT_GE(regions.load(), passes);
        EXPECT_LE(regions.load(), 2 * passes);
        for (int j = 0; j < cols; ++j)
            EXPECT_EQ(out(j), 1 + j);
    }
}

TEST(NumericReduction, PreserveNaNsAndZeroTies) {
    using Row = md::tensor<float, md::extents<std::size_t, 3>>;
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const md::tensor<float, md::dims<2>> x{
        {nan, 0.f, nan, nan, -0.f, 2.f, nan, -0.f, 3.f}, 3, 3};
    // nanmin/nanmax keep the first equal zero. max keeps the last.
    regions = 0;
    const auto lo = md::nanmin(policy, x, first);
    EXPECT_EQ(regions.load(), 1u);
    EXPECT_MD_EQ_NAN(lo, (Row{{nan, 0.f, 2.f}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(lo(1)), 0u);

    regions = 0;
    const auto hi = md::nanmax(policy, x, first);
    EXPECT_EQ(regions.load(), 1u);
    EXPECT_MD_EQ_NAN(hi, (Row{{nan, 0.f, 3.f}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(hi(1)), 0u);

    const auto plain = md::max(policy, x, first);
    EXPECT_MD_EQ_NAN(plain, (Row{{nan, -0.f, nan}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(plain(1)), 0x80000000u);
}

TEST(NumericReduction, EmptyOutputStillValidatesInputs) {
    const auto empty = md::ones<int>(md::dims<2>{3, 0});
    const auto wrong = md::ones<int>(md::dims<1>{2});
    EXPECT_THROW(static_cast<void>(
                     md::sum<int>(policy, empty, first, std::nullopt, wrong)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(
                     md::max<int>(policy, empty, first, std::nullopt, wrong)),
                 std::invalid_argument);
    const auto both = md::ones<int>(md::dims<2>{0, 0});
    EXPECT_THROW(static_cast<void>(md::min<int>(policy, both, first)),
                 std::runtime_error);
}

TEST(NumericReduction, FloatingSumSharesShortBatchPrefixes) {
    // Count workers with assigned rows, not just those entering the team.
    // Use the floating sum dispatcher with one owner slot per output.
    constexpr int rows = 128;
    auto x = md::ones<float>(md::dims<3>{1, rows, 128});
    auto owner = md::ones<int>(md::dims<2>{1, rows});
    md_test::for_each_denormal_mode([&] {
        int team = 1;
        md::detail::sum_batch<float, policy.backend, 2, false>(
            [&]<bool protect>(const auto &, auto &out) {
                // Workers may retain their own mode from an earlier team.
                out = protect == md::core::detail::protect_subnormals()
                          ? omp_get_thread_num()
                          : -1;
                if (out == 0)
                    team = omp_get_num_threads();
            },
            md::core::to_const_mdspan(x), md::core::to_mdspan(owner));
        // A contiguous block of outputs belongs to each active worker.
        EXPECT_EQ(owner(0, 0), 0);
        for (int i = 1; i < rows; ++i) {
            const int step = owner(0, i) - owner(0, i - 1);
            EXPECT_TRUE(step == 0 || step == 1);
        }
        EXPECT_EQ(owner(0, rows - 1), std::min(team, rows) - 1);
    });

    regions = 0;
    const auto sums = md::sum<float>(policy, x, md::axes<2>{});
    const bool parallel =
        omp_get_max_threads() > 1 && omp_get_thread_limit() > 1;
    EXPECT_EQ(regions.load(), parallel ? 1u : 0u);
    for (int i = 0; i < rows; ++i)
        EXPECT_EQ(sums(0, i), 128.f);
}

TEST(NumericReduction, FloatingSumSkipsUnneededTeams) {
    // One independent output, even though two axes are reduced.
    auto x = md::ones<float>(md::dims<3>{1, 8, 16});
    regions = 0;
    const auto sum = md::sum<float>(policy, x, md::axes<1, 2>{});
    EXPECT_EQ(regions.load(), 0u);
    EXPECT_EQ(sum(0), 128.f);

    const auto empty = md::ones<float>(md::dims<3>{1, 8, 0});
    regions = 0;
    const auto seeded =
        md::sum<float>(policy, empty, md::axes<2>{}, std::nullopt, 7.f);
    EXPECT_EQ(regions.load(), 0u);
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(seeded(0, i), 7.f);

    // A caller may already be distributing work across an OpenMP team.
    auto out = md::ones<float>(md::dims<2>{1, 8});
#pragma omp parallel
    {
#pragma omp single
        {
            regions = 0;
            static_cast<void>(md::sum<float>(policy, x, md::axes<2>{}, out));
        }
    }
    EXPECT_EQ(regions.load(), 0u);
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(out(0, i), 16.f);
}

namespace {
// A read or write can have observable effects. Never invoke it inside a team,
// even when a caller explicitly requests OpenMP or promises disjoint storage.
template <class T> struct OrderedAccess {
    using element_type = T;
    using data_handle_type = T *;
    using reference =
        std::conditional_t<std::is_const_v<T>, std::remove_const_t<T>, T &>;
    using offset_policy = OrderedAccess;

    bool fail = false;

    reference access(T *p, std::size_t i) const {
        if (fail && i == 0)
            throw std::runtime_error("reader");
        return p[i];
    }
    T *offset(T *p, std::size_t i) const { return p + i; }
};

template <class T, class E> auto ordered(T *p, E shape, bool fail = false) {
    using V = md::mdspan<T, E, md::core::stdex::layout_right, OrderedAccess<T>>;
    return V(p, typename V::mapping_type(shape), OrderedAccess<T>{fail});
}
} // namespace

TEST(NumericReduction, CustomFloatingOperandsStayOrdered) {
    constexpr md::extents<std::size_t, 8, 2> shape;
    constexpr md::extents<std::size_t, 8> rows;
    constexpr auto last = md::axes<1>{};
    const auto x = md::ones<float>(shape);
    const auto mask = md::ones<bool>(shape);
    const auto seed = md::ones<float>(rows);
    auto out = md::ones<float>(rows);
    const auto input = ordered(x.data(), shape);
    const auto dst = ordered(out.data(), rows);

    regions = 0;
    const auto y = md::sum(policy, input, last);
    EXPECT_EQ(y(7), 2.f);
    static_cast<void>(
        md::sum(policy, x, last, md::noalias(out), ordered(seed.data(), rows)));
    EXPECT_EQ(out(7), 3.f);
    static_cast<void>(md::sum(policy, x, last, md::noalias(out), 2.f,
                              ordered(mask.data(), shape)));
    EXPECT_EQ(out(7), 4.f);
    static_cast<void>(md::sum(policy, x, last, dst));
    EXPECT_EQ(out(7), 2.f);
    static_cast<void>(md::sum(policy, x, last, dst, 7.f, false));
    EXPECT_EQ(out(7), 7.f);
    ASSERT_EQ(regions.load(), 0u);
    EXPECT_THROW(
        static_cast<void>(md::sum(policy, ordered(x.data(), shape, true), last,
                                  md::noalias(out))),
        std::runtime_error);
    EXPECT_EQ(regions.load(), 0u);
}

TEST(NumericReduction, VectorBatchesKeepUserAccessOnCaller) {
    constexpr md::extents<std::size_t, 8, 1> shape;
    constexpr md::extents<std::size_t, 8> rows;
    const auto x = md::ones<float>(shape);
    auto out = md::ones<float>(rows);

    regions = 0;
    const auto direct = md::linalg::norm(policy, x);
    EXPECT_EQ(direct(7), 1.f);
    EXPECT_EQ(regions.load(), 1u);

    regions = 0;
    const auto y = md::linalg::norm(policy, ordered(x.data(), shape));
    EXPECT_EQ(y(7), 1.f);
    static_cast<void>(md::linalg::norm(policy, x, ordered(out.data(), rows)));
    EXPECT_EQ(out(7), 1.f);
    ASSERT_EQ(regions.load(), 0u);
    EXPECT_THROW(static_cast<void>(md::linalg::norm(
                     policy, ordered(x.data(), shape, true), md::noalias(out))),
                 std::runtime_error);
    EXPECT_EQ(regions.load(), 0u);
}
