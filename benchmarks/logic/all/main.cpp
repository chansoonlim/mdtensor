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
    static constexpr auto dispatch = benchmarking::Dispatch::batch;

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in = benchmarking::input<dtype>(md::dims<2>{len, len});

        auto out = md::empty<bool>(md::dims<1>{len});

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::all<false, backend>(in, md::axes<0>{}, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn";

    settings.benchmark_name = "all";
    settings.complexity = benchmark::oNSquared;
    settings.defaults.dtype = "b";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
