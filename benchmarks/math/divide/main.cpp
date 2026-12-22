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
    static constexpr auto threshold = md::core::detail::arithmetic_threshold;

    template <typename dtype, auto policy>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 = benchmarking::input<dtype>(len);

        auto in2 = benchmarking::input<dtype>(len, 2);
        for (std::size_t i = 0; i < len; ++i) {
            if (in2(i) == 0)
                in2(i) = dtype{1};
        }

        using result_t = decltype(md::divide(policy, in1, in2));
        auto out = md::empty<typename result_t::value_type>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::divide(policy, in1, in2, out));
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "divide";
    settings.defaults.dtype = "ps";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
