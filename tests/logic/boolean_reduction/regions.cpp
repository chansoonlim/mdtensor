/**
 * @file
 * @brief Count libgomp region entries independently of timing or team size.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "tests/common/gtest.hpp"

#include <atomic>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/ones.hpp"
#include "mdtensor/logic/all.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/util/fill.hpp"
#endif

namespace md = mdtensor;

namespace {
std::atomic<unsigned> regions{0};
} // namespace

extern "C" void __real_GOMP_parallel(void (*)(void *), void *, unsigned,
                                     unsigned);
extern "C" void __wrap_GOMP_parallel(void (*fn)(void *), void *arg,
                                     unsigned workers, unsigned flags) {
    ++regions;
    __real_GOMP_parallel(fn, arg, workers, flags);
}

TEST(BooleanReduction, OneRegionPerOutputBatch) {
    constexpr auto backend = md::Backend::OPENMP;
    for (int n : {0, 1, 37, 512}) {
        SCOPED_TRACE(n);
        auto x = md::ones<bool>(md::dims<2>{n, n});
        if (n > 0)
            x(n - 1, n - 1) = false;
        auto out = md::ones<bool>(md::dims<1>{n});
        const auto expected = n == 0 ? 0u : 1u;
        regions = 0;
        static_cast<void>(md::all<false, backend>(x, md::axes<0>{}, out));
        EXPECT_EQ(regions.load(), expected);
        for (int j = 0; j < n; ++j)
            EXPECT_EQ(out(j), j != n - 1);

        // Require every output to change from the preceding all() result.
        md::fill(x, false);
        if (n > 0)
            x(n / 2, n - 1) = true;
        regions = 0;
        static_cast<void>(md::any<false, backend>(x, md::axes<0>{}, out));
        EXPECT_EQ(regions.load(), expected);
        for (int j = 0; j < n; ++j)
            EXPECT_EQ(out(j), j == n - 1);

        // A broadcast mask uses the general slice path, which must also
        // form just one team. Excluding every value leaves the identity.
        regions = 0;
        static_cast<void>(
            md::any<false, backend>(x, md::axes<1>{}, out, false));
        EXPECT_EQ(regions.load(), expected);
        for (int j = 0; j < n; ++j)
            EXPECT_FALSE(out(j));
    }
}
