/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::fixed;
    static constexpr auto kernel(std::size_t) {
        return "kernel=view";
    }

    template <typename dtype>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            auto out = md::expand_dims(in, md::axes<-1>{});
            benchmark::DoNotOptimize(out);
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "expand_dims";
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 100'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
