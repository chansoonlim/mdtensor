/**
 * @file
 * @brief Benchmark a sum across the last axis.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <cmath>
#include <cstdint>
#include <type_traits>

#include "benchmarks/common/benchmarking.hpp"

template <std::size_t Rank> struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::rows;

    static constexpr auto suffix = Rank == 4   ? "/batch_2x4"
                                   : Rank == 3 ? "/singleton"
                                               : "";

    template <typename dtype, md::Backend> static consteval bool supports() {
        return std::is_same_v<dtype, std::int32_t> ||
               std::is_same_v<dtype, float> || std::is_same_v<dtype, double>;
    }

    template <typename dtype, auto policy>
    static inline md::Backend run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto shape = [&] {
            if constexpr (Rank == 4) {
                return md::dims<4>{2, 4, len, len};
            } else if constexpr (Rank == 3) {
                return md::dims<3>{1, len, len};
            } else {
                return md::dims<2>{len, len};
            }
        }();
        constexpr auto brank = decltype(shape)::rank() - 1;
        constexpr auto value = std::floating_point<dtype> ? dtype(0.1) : dtype{1};
        const auto in = md::full<dtype>(shape, value);
        using acc_t = md::detail::sum_accumulator_t<void, decltype(in)>;
        auto out =
            md::empty<acc_t>(md::core::slice_extents_from_left<brank>(shape));

        const auto reduce = [&] {
            static_cast<void>(md::sum(policy, in, md::axes<-1>{}, out));
        };
        reduce();
        const auto expected = static_cast<long double>(value) * len;
        long double worst = 0;
        for (const auto x : out.container()) {
            const auto error = std::abs(x - expected);
            if (!(error <= 32 * std::numeric_limits<acc_t>::epsilon() * expected))
                throw std::runtime_error("row sum mismatch");
            worst = std::max(worst, error);
        }
        if constexpr (std::floating_point<dtype>)
            state.counters["relative_error"] =
                expected ? static_cast<double>(worst / expected) : 0.;

        benchmark::ClobberMemory();
        for (auto _ : state) {
            reduce();
            benchmark::ClobberMemory();
        }

        auto selected = md::Backend::NATIVE;
#ifdef MDTENSOR_USE_OPENMP
        constexpr auto backend = policy.backend;
        if constexpr (std::floating_point<dtype>) {
            if constexpr (backend == md::Backend::OPENMP)
                if (md::detail::parallel_floating_sum_rows(
                        md::core::to_mdspan(out)))
                    selected = md::Backend::OPENMP;
        } else if constexpr (backend == md::Backend::AUTO ||
                             backend == md::Backend::OPENMP) {
            if (md::detail::parallel_sum_rows<backend, brank>(
                    md::core::to_mdspan(in))) {
                selected = md::Backend::OPENMP;
            }
        }
#endif
        return selected;
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "[batch]xnxn (singleton=1, batch_2x4=2x4)";

    settings.benchmark_name = "sum_rows";
    settings.defaults.dtype = "i32";
    settings.defaults.backend = "all";

    settings.defaults.range_start = 128;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 2048;

    return benchmarking::run<Target<2>, Target<3>, Target<4>>(
        argc, argv, std::move(settings));
}
