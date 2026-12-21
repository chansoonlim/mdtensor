/**
 * @file
 * @brief Calibrate compile-time add choices against ordinary static AUTO.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

struct FixedAdd {
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;
    using Sizes = std::index_sequence<3, 6, 7, 16, 24, 28, 31, 32, 36, 49, 64>;

    static inline std::uint64_t seed{};
    static inline md::tuning::detail::Guard guard{};

    template <class T, md::Backend> static consteval bool supports() {
        return std::same_as<T, float>;
    }

    static void configure(const benchmarking::Options &options) {
        const auto *mode = std::getenv("MDTENSOR_TUNING_SCOPE");
        const auto *start = std::getenv("MDTENSOR_TUNING_SEED");
        const auto *expect = std::getenv("MDTENSOR_TUNING_EXPECT");
        const auto valid_size =
            [&]<std::size_t... Ns>(std::index_sequence<Ns...>) {
                return ((options.range_start == Ns) || ...);
            };
        if (options.dtype != "ps" || options.accuracy != "balanced" ||
            !options.probe_team || options.range_start != options.range_end ||
            !valid_size(Sizes{}) || std::getenv("MDTENSOR_TUNING_PROFILE") ||
            (expect && std::string_view{expect} != "none") ||
            (mode && std::string_view{mode} != "static_add"))
            throw std::invalid_argument(
                "Static calibration requires one supported size, ps, balanced, "
                "--probe-team and no profile");

        seed = benchmarking::detail::parse_integer(
            start ? start : "", "MDTENSOR_TUNING_SEED");
        if (!seed || !std::in_range<std::uint32_t>(seed))
            throw std::invalid_argument("Expected a positive uint32 seed");

        const auto *flags = std::getenv("MDTENSOR_BENCHMARK_FLAGS");
        const auto env = md::tuning::probe_environment(flags ? flags : "");
        if (!env.valid())
            throw std::runtime_error(
                "Missing build flags or invalid host probe");
        guard = {env.workers, env.caller_fp.value()};
        benchmark::AddCustomContext("mdtensor.tuning_fingerprint",
                                    std::to_string(env.fingerprint));
        benchmark::AddCustomContext("mdtensor.tuning_workers",
                                    std::to_string(env.workers));
#ifdef MDTENSOR_USE_OPENMP
        benchmark::AddCustomContext("mdtensor.tuning_openmp", "yes");
#else
        benchmark::AddCustomContext("mdtensor.tuning_openmp", "no");
#endif
        benchmark::AddCustomContext("mdtensor.tuning_seed",
                                    std::to_string(seed));
        benchmark::AddCustomContext("mdtensor.tuning_expect", "none");
        benchmark::AddCustomContext("mdtensor.tuning_scope", "static_add");
        benchmark::AddCustomContext("mdtensor.tuning_loaded", "no");
    }

    template <std::size_t N, md::Backend Choice>
    static md::Backend measure(benchmark::State &state) {
        using Shape = md::extents<std::size_t, N>;
        constexpr auto policy = md::exec::balanced;
        const auto a = benchmarking::input<float>(Shape{}, seed);
        const auto b = benchmarking::input<float>(Shape{}, seed + 1);
        md::tensor<float, Shape> out{};
        static_assert(md::tuning::detail::static_triplet<
                      std::remove_const_t<decltype(a)>,
                      std::remove_const_t<decltype(b)>, decltype(out)>);

        // Escape stack storage so ClobberMemory keeps each write observable.
        benchmark::DoNotOptimize(&a);
        benchmark::DoNotOptimize(&b);
        benchmark::DoNotOptimize(&out);
        auto selected = Choice;
        if constexpr (Choice == md::Backend::AUTO) {
            selected = md::tuning::baseline_add(policy, a, b, out).backend;
            benchmark::ClobberMemory();
            for (auto _ : state) {
                static_cast<void>(md::add(policy, a, b, out));
                benchmark::ClobberMemory();
            }
        } else {
            const auto checked = guard;
            bool hit = true;
            benchmark::ClobberMemory();
            for (auto _ : state) {
                const auto d =
                    md::tuning::detail::run_static<Choice>(checked, a, b, out);
                hit &= d.hit;
                benchmark::ClobberMemory();
            }
            if (!hit)
                throw std::runtime_error("Static add missed the measured call");
        }
        for (std::size_t i = 0; i < N; ++i)
            if (out(i) != md::add(a(i), b(i)))
                throw std::runtime_error("static add mismatch at index " +
                                         std::to_string(i));
        return selected;
    }

    template <class T, auto Policy>
    static md::Backend run(benchmark::State &state) {
        if constexpr (Policy.accuracy == md::Accuracy::BALANCED) {
            const auto n = static_cast<std::size_t>(state.range(0));
            auto selected = md::Backend::AUTO;
            [&]<std::size_t... Ns>(std::index_sequence<Ns...>) {
                ((n == Ns ? void(selected = measure<Ns, Policy.backend>(state))
                          : void()), ...);
            }(Sizes{});
            return selected;
        }
        throw std::invalid_argument("Static calibration requires balanced");
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.benchmark_name = "add_static";
    settings.defaults.range_start = settings.defaults.range_end = 31;
    return benchmarking::run<FixedAdd>(argc, argv, std::move(settings));
}
