/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/contraction.hpp"

struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto kernel(std::size_t) { return "kernel=contraction"; }

    template <typename dtype, auto policy>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 =
            benchmarking::contraction_input<dtype>(md::dims<1>{len}, 1);
        const auto in2 =
            benchmarking::contraction_input<dtype>(md::dims<2>{len, len}, 2);
        auto out = md::empty<dtype>(len);

        static_cast<void>(md::linalg::vecmat(policy, in1, in2, out));
        benchmarking::check_contraction(state, 1, len, len, in1.data(),
                                        in2.data(), out.data());
        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linalg::vecmat(policy, in1, in2, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "n, nxn";

    settings.shape += ", signed random floats or integer ones";
    settings.benchmark_name = "vecmat";
    settings.complexity = benchmark::oNSquared;
    settings.defaults.dtype = "ps";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 1;
    settings.defaults.range_end = 10;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
