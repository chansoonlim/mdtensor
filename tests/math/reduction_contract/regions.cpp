/**
 * @file
 * @brief Count OpenMP entries per numeric reduction, including empty batches.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/nanmax.hpp"
#include "mdtensor/math/nanmin.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;

namespace {
std::atomic<unsigned> regions{0};
constexpr auto backend = md::Backend::OPENMP;
constexpr auto first = md::axes<0>{};
} // namespace

extern "C" void __real_GOMP_parallel(void (*)(void *), void *, unsigned,
                                     unsigned);
extern "C" void __wrap_GOMP_parallel(void (*fn)(void *), void *arg,
                                     unsigned workers, unsigned flags) {
    ++regions;
    __real_GOMP_parallel(fn, arg, workers, flags);
}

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
        static_cast<void>(md::sum<int, false, backend>(x, first, out, 7, mask));
        EXPECT_EQ(regions.load(), passes);
        // Sum of the first 256 odd numbers plus one offset per selected row.
        for (int j = 0; j < cols; ++j) {
            EXPECT_EQ(out(j), 7 + (rows / 2) * (rows / 2 + j));
        }

        regions = 0;
        const auto hi = md::max<int, false, backend>(x, first);
        EXPECT_EQ(regions.load(), passes);
        for (int j = 0; j < cols; ++j)
            EXPECT_EQ(hi(j), rows - 1 + j);

        // A supplied output requires checking all selections before writing.
        regions = 0;
        static_cast<void>(
            md::min<int, false, backend>(x, first, out, std::nullopt, mask));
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
    const auto lo = md::nanmin<void, false, backend>(x, first);
    EXPECT_EQ(regions.load(), 1u);
    EXPECT_MD_EQ_NAN(lo, (Row{{nan, 0.f, 2.f}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(lo(1)), 0u);

    regions = 0;
    const auto hi = md::nanmax<void, false, backend>(x, first);
    EXPECT_EQ(regions.load(), 1u);
    EXPECT_MD_EQ_NAN(hi, (Row{{nan, 0.f, 3.f}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(hi(1)), 0u);

    const auto plain = md::max<void, false, backend>(x, first);
    EXPECT_MD_EQ_NAN(plain, (Row{{nan, -0.f, nan}}));
    EXPECT_EQ(std::bit_cast<std::uint32_t>(plain(1)), 0x80000000u);
}

TEST(NumericReduction, EmptyOutputStillValidatesInputs) {
    const auto empty = md::ones<int>(md::dims<2>{3, 0});
    const auto wrong = md::ones<int>(md::dims<1>{2});
    EXPECT_THROW(static_cast<void>(md::sum<int, false, backend>(
                     empty, first, std::nullopt, wrong)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(md::max<int, false, backend>(
                     empty, first, std::nullopt, wrong)),
                 std::invalid_argument);
    const auto both = md::ones<int>(md::dims<2>{0, 0});
    EXPECT_THROW(static_cast<void>(md::min<int, false, backend>(both, first)),
                 std::runtime_error);
}

TEST(NumericReduction, FloatingSumSharesShortBatchPrefixes) {
    // Count workers with assigned rows, not just those entering the team.
    // Use the floating sum dispatcher with one owner slot per output.
    constexpr int rows = 128;
    auto x = md::ones<float>(md::dims<3>{1, rows, 128});
    auto owner = md::ones<int>(md::dims<2>{1, rows});
    int team = 1;
    md::detail::sum_batch<backend, 2, false>(
        [&](const auto &, auto &out) {
            out = omp_get_thread_num();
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

    regions = 0;
    const auto sums = md::sum<float, false, backend>(x, md::axes<2>{});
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
    const auto sum = md::sum<float, false, backend>(x, md::axes<1, 2>{});
    EXPECT_EQ(regions.load(), 0u);
    EXPECT_EQ(sum(0), 128.f);

    const auto empty = md::ones<float>(md::dims<3>{1, 8, 0});
    regions = 0;
    const auto seeded =
        md::sum<float, false, backend>(empty, md::axes<2>{}, std::nullopt, 7.f);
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
            static_cast<void>(
                md::sum<float, false, backend>(x, md::axes<2>{}, out));
        }
    }
    EXPECT_EQ(regions.load(), 0u);
    for (int i = 0; i < 8; ++i)
        EXPECT_EQ(out(0, i), 16.f);
}
