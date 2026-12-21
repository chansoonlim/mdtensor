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

        const auto in1 = benchmarking::input<dtype>(len);

        const auto in2 = benchmarking::input<dtype>(len, 2);

        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::add<void, backend>(in1, in2, out));
            benchmark::ClobberMemory();
        }

        // Check the measured dispatch against scalar addition outside the
        // timer, including bool and full-range modular integer inputs.
        for (std::size_t i = 0; i < len; ++i) {
            if (out(i) != md::add(in1(i), in2(i)))
                throw std::runtime_error("add mismatch at index " +
                                         std::to_string(i));
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "add";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
