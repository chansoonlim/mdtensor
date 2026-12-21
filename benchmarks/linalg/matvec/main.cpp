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
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto kernel(std::size_t) { return "kernel=contraction"; }

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 = md::ones<dtype>(md::dims<2>{len, len});
        const auto in2 = md::ones<dtype>(md::dims<1>{len});
        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linalg::matvec<void, backend>(in1, in2, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn, n";

    settings.benchmark_name = "matvec";
    settings.complexity = benchmark::oNSquared;
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 1;
    settings.defaults.range_end = 10;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
