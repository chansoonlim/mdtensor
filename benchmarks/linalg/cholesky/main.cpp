// SPDX-License-Identifier: Apache-2.0
#define BENCHMARK_SKIP_INTEGER_TYPES

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto kernel(std::size_t) { return "kernel=cholesky"; }

    template <typename T, auto policy>
    static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        // Symmetry and strict diagonal dominance ensure positive definiteness.
        auto a = benchmarking::input<T>(md::dims<2>{n, n});
        for (std::size_t i = 0; i < n; ++i) {
            a(i, i) = static_cast<T>(n) + 1;
            for (std::size_t j = 0; j < i; ++j)
                a(j, i) = a(i, j) = 2 * a(i, j) - 1;
        }
        auto l = md::empty_like(a);
        const auto factor = [&] {
            return md::linalg::cholesky(policy, a, false, l).second;
        };
        if (!factor())
            throw std::runtime_error(
                "cholesky rejected a positive definite matrix");

        // Check the full reconstruction without relying on matmul.
        long double worst = 0;
        const auto tolerance = 16.L * n * std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < n; ++i) {
            if (!(l(i, i) > 0))
                throw std::runtime_error("cholesky diagonal must be positive");
            for (std::size_t j = 0; j < n; ++j) {
                if (i < j && l(i, j) != 0)
                    throw std::runtime_error(
                        "cholesky upper triangle mismatch");
                long double residual = a(i, j);
                for (std::size_t k = 0; k <= std::min(i, j); ++k)
                    residual -= static_cast<long double>(l(i, k)) * l(j, k);
                const auto error = std::abs(residual) / a(i, i);
                if (!(error <= tolerance))
                    throw std::runtime_error(
                        "cholesky reconstruction mismatch");
                worst = std::max(worst, error);
            }
        }
        state.counters["relative_max_error"] = static_cast<double>(worst);

        bool valid = true;
        benchmark::ClobberMemory();
        for (auto _ : state) {
            valid &= factor();
            benchmark::ClobberMemory();
        }
        if (!valid)
            throw std::runtime_error("cholesky rejected a timed input");
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "nxn, lower";
    settings.benchmark_name = "cholesky";
    settings.complexity = benchmark::oNone;
    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 1;
    settings.defaults.range_end = 10;
    static constexpr std::int64_t sizes[]{16, 32, 64};
    settings.defaults.extra_sizes = sizes;
    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
