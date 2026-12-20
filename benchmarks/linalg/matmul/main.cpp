/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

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

    // Keep all matrix dtypes. Instantiate the extra batch shape for float32.
    template <typename dtype, md::Backend>
    static consteval bool supports() {
        return !Singleton || std::is_same_v<dtype, float>;
    }

    template <typename dtype, md::Backend backend>
    static inline void run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));

        const auto shape = [&] {
            if constexpr (Singleton) return md::dims<3>{1, len, len};
            else return md::dims<2>{len, len};
        }();
        const auto in1 = md::ones<dtype>(shape);
        const auto in2 = md::ones<dtype>(md::dims<2>{len, len});
        auto out = md::empty<dtype>(shape);

        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linalg::matmul<void, backend>(in1, in2, out));
            benchmark::ClobberMemory();
        }

        auto selected = md::Backend::NATIVE;
#ifdef MDTENSOR_USE_OPENMP
        if constexpr (backend == md::Backend::AUTO ||
                      backend == md::Backend::OPENMP) {
            if (md::linalg::detail::parallel_matmul<backend>(
                    len, md::core::to_mdspan(out))) {
                selected = md::Backend::OPENMP;
            }
        }
#endif
        benchmarking::label_backend(state, selected);
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "matmul";
    // A fit across different kernels would inherit the first size's label.
    settings.complexity = benchmark::oNone;
    settings.defaults.dtype = "ps";
    settings.defaults.backend = "all";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 20;

    // Explicit OpenMP crosses 32^3 products, AUTO crosses 2^20 at n=102.
    static constexpr std::int64_t sizes[]{31, 32, 33, 101, 102, 128, 256, 512};
    settings.defaults.extra_sizes = sizes;
    return benchmarking::run<Target<false>, Target<true>>(
        argc, argv, std::move(settings));
}
