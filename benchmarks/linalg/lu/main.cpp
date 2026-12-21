/**
 * @file
 * @brief Factor independent, well-conditioned pairs at two binary scales.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#define BENCHMARK_SKIP_INTEGER_TYPES

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>

#include "benchmarks/common/benchmarking.hpp"

template <bool tiny> struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto suffix = tiny ? "/tiny" : "";
    static constexpr auto kernel(std::size_t) { return "kernel=lu"; }

    template <typename T, auto policy>
    static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        const T t = tiny ? std::numeric_limits<T>::min() : T{1};
        auto a = md::zeros<T>(md::dims<2>{n, n});
        auto pl = md::empty_like(a);
        auto u = md::empty_like(a);
        for (std::size_t i = 0; i < n; ++i) {
            a(i, i) = 2 * t;
            if ((i ^ 1u) < n)
                a(i, i ^ 1u) = t;
        }
        const auto factor = [&] {
            return md::linalg::lu<true, false, T>(policy, a, std::tie(pl, u));
        };
        static_cast<void>(factor());
        // No pivoting required. The second Schur diagonal is 2t - t/2.
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                const T lower = i == j ? 1 : i % 2 && j + 1 == i ? T{0.5} : 0;
                const T upper = i == j ? (i % 2 ? T{1.5} : T{2}) * t
                                : i % 2 == 0 && i + 1 == j ? t
                                                           : 0;
                if (pl(i, j) != lower || u(i, j) != upper)
                    throw std::runtime_error("LU factor mismatch");
            }
        }
        benchmark::ClobberMemory();
        for (auto _ : state) {
            static_cast<void>(factor());
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn";
    settings.benchmark_name = "lu";
    settings.complexity = benchmark::oNone;
    settings.defaults.range_start = 8;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 64;
    return benchmarking::run<Target<false>, Target<true>>(argc, argv,
                                                          std::move(settings));
}
