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
        return "kernel=short_circuit";
    }

    template <typename dtype>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 = benchmarking::input<dtype>(len);

        // Independent storage with equal values exercises the complete scan.
        const auto in2 = in1;

        benchmark::ClobberMemory();

        for (auto _ : state) {
            auto out = md::array_equal(in1, in2);
            benchmark::DoNotOptimize(out);
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "array_equal";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
