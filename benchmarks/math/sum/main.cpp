/**
 * @file
 * @brief Benchmark an integer sum across the last axis.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_FLOATING_POINT_TYPES
#ifndef BENCHMARK_MPMODE_OPENMP
#define BENCHMARK_MPMODE_OPENMP
#endif

#include <cstdint>
#include <type_traits>

#include "benchmarks/common/benchmarking.hpp"

#include "mdtensor/mdtensor.hpp"

namespace md = mdtensor;

template <bool Singleton> struct Target {
    static constexpr auto suffix = Singleton ? "/singleton" : "";

    template <typename dtype, md::Backend>
    static consteval bool supports() {
        return std::is_same_v<dtype, std::int32_t>;
    }

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto shape = [&] {
            if constexpr (Singleton) return md::dims<3>{1, len, len};
            else return md::dims<2>{len, len};
        }();
        constexpr auto brank = decltype(shape)::rank() - 1;
        const auto in = md::ones<dtype>(shape);
        using acc_t = md::detail::sum_accumulator_t<void, decltype(in)>;
        auto out =
            md::empty<acc_t>(md::core::slice_extents_from_left<brank>(shape));

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(
                md::sum<void, false, backend>(in, md::axes<-1>{}, out));
            benchmark::ClobberMemory();
        }

        auto selected = md::Backend::NATIVE;
#ifdef MDTENSOR_USE_OPENMP
        if constexpr (backend == md::Backend::AUTO ||
                      backend == md::Backend::OPENMP) {
            if (md::detail::parallel_sum_rows<backend, brank>(
                    md::core::to_mdspan(in))) {
                selected = md::Backend::OPENMP;
            }
        }
#endif
        benchmarking::label_backend(state, selected);
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "sum_rows";
    // A fit across different kernels would inherit the first size's label.
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "i32";
    settings.defaults.backend = "all";

    settings.defaults.range_start = 128;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 2048;

    return benchmarking::run<Target<false>, Target<true>>(
        argc, argv, std::move(settings));
}
