/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/comparison.hpp"

struct Operation {
    static constexpr std::equal_to<> reference{};

    template <md::Backend backend>
    static void apply(const auto &a, const auto &b, auto &out) {
        static_cast<void>(md::equal<backend>(a, b, out));
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "equal";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<benchmarking::Comparison<Operation, false>,
                             benchmarking::Comparison<Operation, true>>(
        argc, argv, std::move(settings));
}
