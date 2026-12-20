/**
 * @file
 * @brief add benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <memory>
#include <vector>

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::fixed;
    static constexpr auto suffix = "/raw_cpump";
    static constexpr auto kernel(std::size_t) {
#ifdef _OPENMP
        return "kernel=raw_openmp";
#else
        return "kernel=raw_serial";
#endif
    }

    template <typename dtype> static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 = std::vector<dtype>(len, 1);
        const auto in2 = std::vector<dtype>(len, 2);
        // Keep independent destinations even for bool (vector<bool> packs
        // bits).
        auto out = std::make_unique<dtype[]>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
            for (std::size_t i = 0; i < len; i++) {
                out[i] = in1[i] + in2[i];
            }
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "add";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
