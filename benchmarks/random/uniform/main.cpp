/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_INTEGER_TYPES

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::fixed;
    static constexpr auto kernel(std::size_t) {
        return "kernel=prng";
    }

    template <typename dtype>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        auto out = md::empty<dtype>(len);
        constexpr md::random::seed_t seed{1};

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(
                md::random::uniform<dtype>(out.extents(), 0, 1, out, seed));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "uniform";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
