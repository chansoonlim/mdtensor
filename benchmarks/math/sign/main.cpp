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
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto in = benchmarking::input<dtype>(len);

        using result_t = typename decltype(md::sign(in))::value_type;
        auto out = md::empty<result_t>(len);
        static_assert(std::same_as<typename decltype(out)::value_type,
                                   decltype(md::sign(dtype{}))>);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(
                md::sign<md::detail::default_sign_dtype, backend>(in, out));
            benchmark::ClobberMemory();
        }

        // Validate the measured backend once, outside the timer. The scalar
        // default compares the original input even when its result is int8.
        const auto check = [&](std::size_t begin, std::size_t end) {
            for (auto i = begin; i < end; ++i) {
                if (out(i) != md::sign(in(i))) {
                    throw std::runtime_error(
                        "sign disagrees with the default result at index " +
                        std::to_string(i));
                }
            }
        };

        // Cover both sides of a 64-lane boundary and the final partial
        // vector. Check every element if the three windows would overlap.
        constexpr std::size_t window = 65;
        if (len <= 3 * window) {
            check(0, len);
        } else {
            const auto middle = (len - window) / 2;
            check(0, window);
            check(middle, middle + window);
            check(len - window, len);
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "sign";
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
