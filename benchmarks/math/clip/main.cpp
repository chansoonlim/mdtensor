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
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in = benchmarking::input<dtype>(len);

        const auto min = benchmarking::input<dtype>(len, 2);

        const auto max = benchmarking::input<dtype>(len, 3);

        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::clip<void, backend>(in, min, max, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "clip";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
