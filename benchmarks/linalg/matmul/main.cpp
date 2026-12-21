/**
 * @file
 * @brief benchmark executable.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <cstdint>
#include <type_traits>

#include "benchmarks/common/contraction.hpp"

template <std::size_t Rank> struct Target {
    static constexpr bool compare_accuracy = true;
    static constexpr auto dispatch = benchmarking::Dispatch::rows;

    static constexpr auto suffix = Rank == 4   ? "/batch_2x4"
                                   : Rank == 3 ? "/singleton"
                                               : "";

    // Keep all matrix dtypes. Instantiate extra batch shapes for float32.
    template <typename dtype, md::Backend> static consteval bool supports() {
        return Rank == 2 || std::is_same_v<dtype, float>;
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
        const auto in1 = benchmarking::contraction_input<dtype>(shape, 1);
        const auto in2 =
            benchmarking::contraction_input<dtype>(md::dims<2>{len, len}, 2);
        auto out = md::empty<dtype>(shape);

        static_cast<void>(md::linalg::matmul(policy, in1, in2, out));
        benchmarking::check_contraction(state, len ? out.size() / len : 0, len,
                                        len, in1.data(), in2.data(),
                                        out.data());
        benchmark::ClobberMemory();

        for (auto _ : state) {
            static_cast<void>(md::linalg::matmul(policy, in1, in2, out));
            benchmark::ClobberMemory();
        }

        auto selected = md::Backend::NATIVE;
#ifdef MDTENSOR_USE_OPENMP
        constexpr auto backend = policy.backend;
        if constexpr (backend == md::Backend::AUTO ||
                      backend == md::Backend::OPENMP) {
            if (md::linalg::detail::parallel_matmul<backend>(
                    len, md::core::to_mdspan(out))) {
                selected = md::Backend::OPENMP;
            }
        }
#endif
        return selected;
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.shape = "[batch]xnxn, nxn (singleton=1, batch_2x4=2x4)";

    settings.shape += ", signed random floats or integer ones";
    settings.benchmark_name = "matmul";
    settings.defaults.dtype = "ps";

    settings.defaults.range_multiplier = false;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 20;

    // Explicit OpenMP crosses 32^3 products, AUTO crosses 2^20 at n=102.
    static constexpr std::int64_t sizes[]{31, 32, 33, 101, 102, 128, 256, 512};
    settings.defaults.extra_sizes = sizes;
    return benchmarking::run<Target<2>, Target<3>, Target<4>>(
        argc, argv, std::move(settings));
}
