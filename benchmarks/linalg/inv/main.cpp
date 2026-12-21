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
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto kernel(std::size_t n) {
        return n == 1 ? "kernel=diagonal" : "kernel=lu";
    }

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        // Dense and strictly diagonally dominant for every measured order.
        auto in = benchmarking::input<dtype>(md::dims<2>{len, len});
        for (std::size_t i = 0; i < len; ++i) {
            in(i, i) = static_cast<dtype>(len) + dtype{1};
        }
        auto out = md::empty<dtype>(md::dims<2>{len, len});

        if (!md::linalg::inv<void, backend>(in, out).second) {
            state.SkipWithError("Invalid inverse benchmark input");
            return;
        }
        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linalg::inv<void, backend>(in, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn";

    settings.benchmark_name = "inv";
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 1;
    settings.defaults.range_end = 10;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
