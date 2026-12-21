/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_INTEGER_TYPES

#include <cmath>
#include <limits>
#include <stdexcept>

#include "benchmarks/common/benchmarking.hpp"

template <bool tiny> struct Target {
    static constexpr auto suffix = tiny ? "/tiny" : "";
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr bool accepts_simd = true;
    template <typename T>
    static constexpr int power =
        tiny ? (std::numeric_limits<T>::min_exponent - 1) / 2 - 7 : 0;

    template <typename T, auto policy> static auto kernel(std::size_t n) {
        if constexpr (md::core::detail::binary_float<T>) {
            const bool direct =
                md::linalg::detail::use_direct_norm<policy.accuracy>(n);
            // All inputs are the same power of two. Reproduce the retry
            // decision outside timing without squaring a tiny value.
            const auto sum = std::ldexp(T(n), 2 * power<T>);
            if (md::linalg::detail::retry_norm(sum, n))
                return direct ? "kernel=direct+protected"
                              : "kernel=pairwise+protected";
            return direct ? "kernel=direct" : "kernel=pairwise";
        }
        return "kernel=pairwise";
    }

    template <typename dtype, auto policy>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        // Normal inputs and results with a subnormal, exactly representable
        // square. Avoid squaring in the reference calculation.
        const dtype scale = std::ldexp(dtype{1}, power<dtype>);
        const auto in = md::full(md::dims<1>{len}, scale);
        const auto actual = md::linalg::norm(policy, in);
        const auto expected = std::sqrt(static_cast<long double>(len)) * scale;
        if (!(std::abs(actual - expected) <=
              8 * std::numeric_limits<dtype>::epsilon() * expected))
            throw std::runtime_error("norm result mismatch");
        state.counters["relative_error"] =
            expected
                ? static_cast<double>(std::abs(actual - expected) / expected)
                : 0.;

        benchmark::ClobberMemory();

        for (auto _ : state) {
            auto result = md::linalg::norm(policy, in);
            benchmark::DoNotOptimize(result);
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    // The caller's DAZ/FTZ mode can differ from the compiler defaults.
    benchmark::AddCustomContext(
        "mdtensor.protect_subnormals",
        md::core::detail::protect_subnormals() ? "true" : "false");
    settings.benchmark_name = "norm";
    // FAST can cross from direct to pairwise within this range. Aggregate
    // fits inherit the first kernel label even across different algorithms.
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "ps";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 10;
    settings.defaults.range_end = 100;

    return benchmarking::run<Target<false>, Target<true>>(argc, argv,
                                                          std::move(settings));
}
