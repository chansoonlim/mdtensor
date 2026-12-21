/**
 * @file
 * @brief Benchmark an integer sum across the last axis.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_FLOATING_POINT_TYPES

#include <cstdint>
#include <type_traits>

#include "benchmarks/common/benchmarking.hpp"

template <std::size_t Rank> struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::rows;

    static constexpr auto suffix = Rank == 4   ? "/batch_2x4"
                                   : Rank == 3 ? "/singleton"
                                               : "";

    template <typename dtype, md::Backend> static consteval bool supports() {
        return std::is_same_v<dtype, std::int32_t>;
    }

    template <typename dtype, md::Backend backend>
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
