// SPDX-License-Identifier: Apache-2.0
#include "benchmarks/common/contraction.hpp"

struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto kernel(std::size_t) { return "kernel=contraction"; }

    template <typename T, auto policy>
    static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto x = benchmarking::contraction_input<T>(md::dims<1>{n}, 1);
        const auto y = benchmarking::contraction_input<T>(md::dims<1>{n}, 2);
        const auto result = md::linalg::dot(policy, x, y);
        benchmarking::check_contraction(state, 1, n, 1, x.data(), y.data(),
                                        &result);

        benchmark::ClobberMemory();
        for (auto _ : state) {
            auto value = md::linalg::dot(policy, x, y);
            benchmark::DoNotOptimize(value);
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "n, n";
    settings.benchmark_name = "dot";
    settings.complexity = benchmark::oNone;
    static constexpr std::int64_t sizes[]{6, 7, 31, 32, 33, 127, 128, 129};
    settings.defaults.extra_sizes = sizes;
    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
