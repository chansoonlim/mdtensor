/**
 * @file
 * @brief Compare add loops when no prepared choice is available.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

enum class Path { plain, direct, prepared, executor };

template <Path Mode> struct Miss {
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;
    static constexpr auto suffix = Mode == Path::plain      ? "/plain"
                                   : Mode == Path::direct   ? "/direct"
                                   : Mode == Path::prepared ? "/prepared"
                                                            : "/executor";

    template <class T, md::Backend B> static consteval bool supports() {
        return std::same_as<T, float> && B == md::Backend::AUTO;
    }

    static void configure(const benchmarking::Options &options) {
        if (options.accuracy != "balanced" || !options.range_start)
            throw std::invalid_argument("Use balanced and nonempty vectors");
    }

    template <class T, auto Policy>
    static md::Backend run(benchmark::State &state) {
        if constexpr (Policy.accuracy != md::Accuracy::BALANCED) {
            throw std::invalid_argument("Expected balanced add");
        } else {
            const auto n = static_cast<std::size_t>(state.range(0));
            const auto a = benchmarking::input<T>(n, 1);
            const auto b = benchmarking::input<T>(n, 2);
            auto out = md::zeros<T>(n);
            // Keep the actual lookup and plan opaque to the compiler. Check
            // the miss once, then discard decisions in all four timed loops.
            md::tuning::Context ctx;
            benchmark::DoNotOptimize(ctx);
            auto plan = ctx.prepare_add(Policy, a, b, out);
            benchmark::DoNotOptimize(plan);
            const auto direct = ctx.add(Policy, a, b, out);
            const auto prepared = plan.execute(a, b, out);
            if (plan.has_selection() || direct.hit || prepared.hit ||
                direct.reason != md::tuning::Reason::profile_miss ||
                prepared.reason != md::tuning::Reason::profile_miss ||
                direct.backend != prepared.backend)
                throw std::runtime_error("Expected the same add miss");
            for (std::size_t i = 0; i < n; ++i)
                out(i) = -1;

            auto loop = [&](auto execute) {
                benchmark::ClobberMemory();
                for (auto _ : state) {
                    execute(a, b, out);
                    benchmark::ClobberMemory();
                }
            };
            if constexpr (Mode == Path::executor)
                plan.with_executor(loop);
            else
                loop([&](const auto &x, const auto &y, auto &z) {
                    if constexpr (Mode == Path::plain)
                        static_cast<void>(md::add(Policy, x, y, z));
                    else if constexpr (Mode == Path::direct)
                        static_cast<void>(ctx.add(Policy, x, y, z));
                    else
                        static_cast<void>(plan.execute(x, y, z));
                });

            for (std::size_t i = 0; i < n; ++i)
                if (out(i) != md::add(a(i), b(i)))
                    throw std::runtime_error("Unexpected add result");
            return direct.backend;
        }
    }
};

int main(int argc, char **argv) {
    static constexpr std::int64_t extra[] = {7, 12, 16, 24, 31, 32, 64, 96};
    benchmarking::Settings settings;
    settings.benchmark_name = "add_miss";
    settings.defaults.range_end = 128;
    settings.defaults.range_step = 128;
    settings.defaults.extra_sizes = extra;
    settings.unit = benchmark::kNanosecond;
    return benchmarking::run<Miss<Path::plain>, Miss<Path::direct>,
                             Miss<Path::prepared>, Miss<Path::executor>>(
        argc, argv, std::move(settings));
}
