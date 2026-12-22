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
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;
    static constexpr auto threshold = md::core::detail::sine_threshold;

    template <typename dtype, auto policy>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in = benchmarking::input<dtype>(len);

        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::sin(policy, in, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "sin";
    settings.defaults.dtype = "ps";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
