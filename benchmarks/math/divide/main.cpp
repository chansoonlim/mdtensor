/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

struct Target {
    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in1 = [&]() {
            if constexpr (std::is_floating_point_v<dtype>) {
                return md::random::rand<dtype>(len);

            } else {
                return md::random::randint<dtype>(len);
            }
        }();

        const auto in2 = [&]() {
            if constexpr (std::is_floating_point_v<dtype>) {
                return md::random::rand<dtype>(len);

            } else {
                return md::random::randint<dtype>(len);
            }
        }();

        using result_t = decltype(md::divide<void, backend>(in1, in2));
        auto out = md::empty<typename result_t::value_type>(len);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::divide<void, backend>(in1, in2, out));
            benchmark::ClobberMemory();
        }

        state.SetComplexityN(state.range(0));
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "divide";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
