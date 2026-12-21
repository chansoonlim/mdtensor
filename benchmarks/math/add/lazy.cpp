/**
 * @file
 * @brief Compare two explicit adds with a reusable, ordered lazy add tree.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

namespace {
using md::tuning::AddRoute;
constexpr auto steady = md::tuning::AddWorkload::steady();
md::tuning::AddPlanner planner;

void load_plan(const benchmarking::Options &options) {
    if (options.dtype != "ps" || options.backend != "auto" ||
        options.accuracy != "balanced" || !options.range_start)
        throw std::invalid_argument("Use balanced AUTO on nonempty ps vectors");

    if (const auto *path = std::getenv("MDTENSOR_TUNING_PLAN")) {
        if (!options.probe_team)
            throw std::invalid_argument("Use --probe-team with a tuning plan");
        const auto *flags = std::getenv("MDTENSOR_BENCHMARK_FLAGS");
        const auto env = md::tuning::probe_environment(flags ? flags : "");
        planner = md::tuning::AddPlanner::load(path, env);
        if (!planner.valid())
            throw std::runtime_error("Invalid or mismatched tuning plan");
        benchmark::AddCustomContext("mdtensor.tuning_fingerprint",
                                    std::to_string(env.fingerprint));
        benchmark::AddCustomContext("mdtensor.tuning_workers",
                                    std::to_string(env.workers));
    }
    benchmark::AddCustomContext("mdtensor.tuning_loaded",
                                planner.valid() ? "yes" : "no");
}

// Resolve both labels outside the timed loop using the same route, lengths
// and disjoint buffers. A single selected= label requires identical kernels.
md::Backend probe(AddRoute route, const auto &a, const auto &b, const auto &c,
                  auto &tmp, auto &out) {
    const auto observe = [route](const auto &x, const auto &y, auto &z) {
        constexpr auto policy = md::exec::balanced;
        if (route == AddRoute::automatic)
            return md::tuning::baseline_add(policy, x, y, z);
        const auto &ctx = planner.schedule().select(steady);
        if (route == AddRoute::direct)
            return ctx.add(policy, x, y, z);
        return ctx.prepare_add(policy, x, y, z).execute(x, y, z);
    };
    const auto first = observe(a, b, tmp);
    const auto last = observe(tmp, c, out);
    if (first.hit != (route != AddRoute::automatic) || first.hit != last.hit ||
        first.backend != last.backend)
        throw std::runtime_error("Inconsistent lazy add dispatch");
    return first.backend;
}

template <bool Planned> struct Chain {
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;
    static constexpr auto suffix = Planned ? "/planned" : "/plain";

    template <class T, md::Backend B> static consteval bool supports() {
        return std::same_as<T, float> && B == md::Backend::AUTO;
    }

    static void configure(const benchmarking::Options &options) {
        if constexpr (!Planned)
            load_plan(options);
    }

    template <class T, auto Policy>
    static md::Backend run(benchmark::State &state) {
        if constexpr (Policy.accuracy != md::Accuracy::BALANCED) {
            throw std::invalid_argument("Expected balanced add");
        } else {
            const auto n = static_cast<std::size_t>(state.range(0));
            const auto a = benchmarking::input<T>(n, 1);
            const auto b = benchmarking::input<T>(n, 2);
            const auto c = benchmarking::input<T>(n, 3);
            auto tmp = md::zeros<T>(n);
            auto out = md::zeros<T>(n);

            auto measure = [&](AddRoute route, auto execute) {
                const auto backend = probe(route, a, b, c, tmp, out);
                const auto reset = [&] {
                    for (std::size_t i = 0; i < n; ++i)
                        tmp(i) = out(i) = -1;
                };
                const auto check = [&] {
                    for (std::size_t i = 0; i < n; ++i)
                        if (out(i) != md::add(md::add(a(i), b(i)), c(i)))
                            throw std::runtime_error("Incorrect add chain");
                };
                reset();
                execute();
                check();
                reset();
                benchmark::ClobberMemory();
                for (auto _ : state) {
                    execute();
                    benchmark::ClobberMemory();
                }
                check();
                state.counters["add_calls"] = 2;
                state.counters["route"] = route == AddRoute::automatic ? 0
                                        : route == AddRoute::direct    ? 1
                                                                       : 2;
                return backend;
            };

            if constexpr (Planned) {
                const auto expr = md::lazy::add(md::lazy::add(a, b), c);
                auto plan = md::lazy::prepare(planner, steady, expr, out);
                benchmark::DoNotOptimize(plan);
                if (plan.route() != planner.costs(steady, n).route())
                    throw std::runtime_error("Unexpected lazy add route");
                return measure(plan.route(), [&] { plan.execute(); });
            } else {
                return measure(AddRoute::automatic, [&] {
                    static_cast<void>(md::add(Policy, a, b, tmp));
                    static_cast<void>(md::add(Policy, tmp, c, out));
                });
            }
        }
    }
};
} // namespace

int main(int argc, char **argv) {
    static constexpr std::int64_t extra[] = {12288, 131071, 131072};
    benchmarking::Settings settings;
    settings.benchmark_name = "add_lazy";
    settings.shape = "(a + b) + c, length n";
    settings.defaults.range_start = settings.defaults.range_end = 7;
    settings.defaults.extra_sizes = extra;
    settings.unit = benchmark::kNanosecond;
    return benchmarking::run<Chain<false>, Chain<true>>(argc, argv,
                                                       std::move(settings));
}
