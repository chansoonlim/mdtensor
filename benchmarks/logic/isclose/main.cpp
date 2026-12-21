/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <cmath>

#include "benchmarks/common/comparison.hpp"

template <bool Tiny> struct Operation {
    // At ordinary tolerances every pair of subnormals would be close.
    static constexpr double relative = Tiny ? 0. : 1e-5;
    static constexpr double absolute = Tiny ? 0. : 1e-8;

    template <md::Backend backend>
    static void apply(const auto &a, const auto &b, auto &out) {
        static_cast<void>(md::isclose<backend>(a, b, relative, absolute, out));
    }

    template <typename T> static bool reference(T a, T b) {
        if constexpr (Tiny) {
            return a == b; // Integer ordering keys supplied by Comparison.
        } else {
            // Keep the difference in the input dtype for floating arrays.
            // Force a separate product rounding even when FMA is available.
            using F = std::conditional_t<std::integral<T>, double, T>;
            const auto x = static_cast<F>(a);
            const auto y = static_cast<F>(b);
            const volatile auto scale = relative * std::abs(y);
            return std::abs(x - y) <= absolute + scale;
        }
    }
};

template <bool tiny>
using Target = benchmarking::Comparison<Operation<tiny>, tiny>;

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "isclose";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target<false>, Target<true>>(
        argc, argv, std::move(settings));
}
