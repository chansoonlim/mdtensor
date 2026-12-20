/**
 * @file
 * @brief add benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/math/add/raw/add.hpp"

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
        raw_add::measure<dtype>(
            state, [](const dtype *a, const dtype *b, dtype *out, std::size_t n) {
#ifdef _OPENMP
#pragma omp parallel for
#endif
                for (std::size_t i = 0; i < n; ++i) {
                    out[i] = raw_add::sum(a[i], b[i]);
                }
            });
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
