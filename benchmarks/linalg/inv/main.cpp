/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_INTEGER_TYPES

#include <cmath>

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    template <auto policy> static constexpr auto kernel(std::size_t n) {
        return n == 1 && policy.accuracy != md::Accuracy::FAST
                   ? "kernel=diagonal"
                   : "kernel=lu";
    }

    template <typename dtype, auto policy>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        // Dense and strictly diagonally dominant for every measured order.
        auto in = benchmarking::input<dtype>(md::dims<2>{len, len});
        for (std::size_t i = 0; i < len; ++i) {
            in(i, i) = static_cast<dtype>(len) + dtype{1};
        }
        auto out = md::empty<dtype>(md::dims<2>{len, len});

        if (!md::linalg::inv(policy, in, out).second) {
            throw std::runtime_error("inverse rejected a nonsingular matrix");
        }

        // Verify both products independently of the contraction kernels.
        long double worst = 0;
        const auto tolerance =
            16.L * len * std::numeric_limits<dtype>::epsilon();
        for (std::size_t i = 0; i < len; ++i) {
            for (std::size_t j = 0; j < len; ++j) {
                long double left = i == j, right = i == j;
                for (std::size_t k = 0; k < len; ++k) {
                    left -= static_cast<long double>(in(i, k)) * out(k, j);
                    right -= static_cast<long double>(out(i, k)) * in(k, j);
                }
                if (!(std::abs(left) <= tolerance &&
                      std::abs(right) <= tolerance))
                    throw std::runtime_error("inverse residual too large");
                worst = std::max({worst, std::abs(left), std::abs(right)});
            }
        }
        state.counters["max_identity_error"] = static_cast<double>(worst);
        benchmark::ClobberMemory();

        bool valid = true;
        for (auto _ : state) {
            valid &= md::linalg::inv(policy, in, out).second;
            benchmark::ClobberMemory();
        }
        if (!valid)
            throw std::runtime_error("inv rejected a timed input");
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn";

    settings.benchmark_name = "inv";
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "ps";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 1;
    settings.defaults.range_end = 10;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
