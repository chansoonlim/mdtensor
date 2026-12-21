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
    static constexpr auto kernel(std::size_t) { return "kernel=arange"; }

    template <typename dtype> static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::arange<dtype>(out.extents(), 0, 1, out));
            benchmark::ClobberMemory();
        }

        // The reference for this unit stride also checks modular integer
        // conversion and the last partial vector. Keep it outside the timer.
        for (std::size_t i = 0; i < len; ++i) {
            if (out(i) != static_cast<dtype>(i))
                throw std::runtime_error("arange mismatch at index " +
                                         std::to_string(i));
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "arange";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
