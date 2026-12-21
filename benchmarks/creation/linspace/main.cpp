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
    static constexpr auto kernel(std::size_t) { return "kernel=linspace"; }

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        auto out = md::empty<dtype>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linspace<0, dtype, backend>(
                out.extents(), dtype{0}, dtype{1}, true, out));
            benchmark::ClobberMemory();
        }

        // Round the step once in the input dtype. The final endpoint is
        // exact for len > 1. Check every lane outside the timed loop.
        const volatile dtype intervals = static_cast<dtype>(len > 1 ? len - 1 : 1);
        const volatile dtype step = dtype{1} / intervals;
        for (std::size_t i = 0; i < len; ++i) {
            const dtype expected = i && i + 1 == len ? dtype{1}
                                                     : static_cast<dtype>(i) * step;
            if (out(i) != expected)
                throw std::runtime_error("linspace mismatch at index " +
                                         std::to_string(i));
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "linspace";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "auto";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
