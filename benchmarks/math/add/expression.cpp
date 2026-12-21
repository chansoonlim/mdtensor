/**
 * @file
 * @brief Compare complete, ordered lazy add expressions at a fixed team cap.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "benchmarks/common/benchmarking.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using md::Backend;
using md::tuning::Environment;
using Choice = md::tuning::ExpressionChoice;
using Model = md::tuning::ExpressionModel;
using Route = md::tuning::ExpressionRoute;

std::string_view setting(const char *name, std::string_view fallback) {
    const char *value = std::getenv(name);
    return value ? std::string_view{value} : fallback;
}

std::vector<unsigned> numbers(const char *name, const char *fallback,
                              unsigned limit) {
    auto text = setting(name, fallback);
    std::vector<unsigned> values;
    while (true) {
        const auto comma = text.find(',');
        const auto n = benchmarking::detail::parse_integer(
            text.substr(0, comma), name);
        if (!n || n > limit)
            throw std::invalid_argument(std::string(name) + " out of range");
        values.push_back(static_cast<unsigned>(n));
        if (comma == text.npos)
            break;
        text.remove_prefix(comma + 1);
    }
    std::sort(values.begin(), values.end());
    if (std::adjacent_find(values.begin(), values.end()) != values.end())
        throw std::invalid_argument(std::string(name) + " contains duplicates");
    return values;
}

struct Trial {
    Environment env;
    std::uint64_t seed;
    std::size_t n;
    Choice force;
    const Model *deployed;
};

// Keep the independent scalar reference grouped even with fast-math enabled.
// This rounding barrier is only used outside the timed loop.
float ordered_sum(float x, float y) {
    const volatile float result = x + y;
    return result;
}

// A cancellation lane makes changes in grouping visible.
template <unsigned Key>
void measure(benchmark::State &state, Trial trial) {
    constexpr bool balanced = Key == 228;
    const auto n = trial.n;
    const auto seed = trial.seed * 4;
    auto a = benchmarking::input<float>(n, seed + 1);
    auto b = benchmarking::input<float>(n, seed + 2);
    auto c = benchmarking::input<float>(n, seed + 3);
    const auto d = benchmarking::input<float>(balanced ? n : 1, seed + 4);
    a(0) = 0x1p24f;
    b(0) = 1.0f;
    c(0) = -0x1p24f;
    auto out = md::zeros<float>(n);
    const auto check = [&] {
        for (std::size_t i = 0; i < n; ++i) {
            const auto expected = [&] {
                if constexpr (balanced)
                    return ordered_sum(ordered_sum(a(i), b(i)),
                                       ordered_sum(c(i), d(i)));
                else if constexpr (Key == 56)
                    return ordered_sum(ordered_sum(a(i), b(i)), c(i));
                else
                    return ordered_sum(a(i), ordered_sum(b(i), c(i)));
            }();
            if (out(i) != expected)
                throw std::runtime_error("Incorrect ordered add result");
        }
    };
    const auto timed = [&](Choice choice, auto &&execute) {
        // AUTO has no explicit team. Report its baseline kernel separately
        // from the selected plan, including a deployed lookup miss.
        const auto backend =
            choice.route == Route::automatic
                ? md::tuning::baseline_add(md::exec::balanced, a, b, out)
                      .backend
                : choice.backend;
        const auto reset = [&] {
            for (std::size_t i = 0; i < n; ++i)
                out(i) = -9.0f;
        };
        reset();
        if (execute() != choice.workers)
            throw std::runtime_error("Unexpected warmup team");
        check();
        reset();
        auto *data = &out(0);
        benchmark::DoNotOptimize(data);
        benchmark::ClobberMemory();
        bool matched = true;
        for (auto _ : state) {
            matched &= execute() == choice.workers;
            benchmark::ClobberMemory();
        }
        if (!matched)
            throw std::runtime_error("Expression team changed while timing");
        check();
        state.counters["actual_workers"] = choice.workers;
        state.counters["backend"] = static_cast<unsigned>(choice.backend);
        state.counters["route"] = static_cast<unsigned>(choice.route);
        state.counters["add_calls"] = balanced ? 3 : 2;
        benchmarking::label_backend(state, backend);
    };

    if (!trial.deployed && trial.force.route == Route::automatic) {
        auto tmp = md::zeros<float>(n);
        auto second = md::zeros<float>(balanced ? n : 1);
        timed({}, [&] {
            const auto invoke = [](const auto &x, const auto &y, auto &z) {
                static_cast<void>(md::add(md::exec::balanced, x, y, z));
            };
            if constexpr (Key == 52) {
                invoke(b, c, tmp);
                invoke(a, tmp, out);
            } else {
                invoke(a, b, tmp);
                if constexpr (balanced) {
                    invoke(c, d, second);
                    invoke(tmp, second, out);
                } else {
                    invoke(tmp, c, out);
                }
            }
            return 0u;
        });
        return;
    }

    const auto expr = [&] {
        using md::lazy::add;
        if constexpr (balanced)
            return add(add(a, b), add(c, d));
        else if constexpr (Key == 56)
            return add(add(a, b), c);
        else
            return add(a, add(b, c));
    }();
    static_assert(md::lazy::expression_ir<decltype(expr)>().key == Key);
    auto plan = trial.deployed
                    ? md::lazy::optimize(*trial.deployed, expr, out)
                    : md::lazy::detail::trial_plan(trial.env, trial.force, expr,
                                                   out);
    benchmark::DoNotOptimize(plan);
    const auto choice = plan.choice();
    if (!trial.deployed && (choice.route != trial.force.route ||
                            choice.backend != trial.force.backend ||
                            choice.workers != trial.force.workers))
        throw std::runtime_error("Forced expression choice was rejected");
    timed(choice, [&] { return plan.execute(); });
}

template <unsigned Key>
void register_tree(Environment env, std::uint64_t seed, std::size_t n,
                   const std::vector<unsigned> &teams, const Model *model) {
    const auto prefix = "expr/" + std::to_string(Key) + "/" +
                        std::to_string(n) + "/";
    const auto add = [&](const std::string &path, Choice force,
                         const Model *loaded = nullptr) {
        const Trial trial{env, seed, n, force, loaded};
        benchmark::RegisterBenchmark(prefix + path, [trial](benchmark::State &s) {
            measure<Key>(s, trial);
        })
            ->UseRealTime()
            ->Unit(benchmark::kNanosecond);
    };
    add("auto/auto/0", {});
    if (model)
        add("deployed/auto/0", {}, model);
    const auto family = [&](const std::string &name, Route route) {
        add(name + "/native/1", {route, Backend::NATIVE, 1});
        add(name + "/simd/1", {route, Backend::SIMD, 1});
#ifdef MDTENSOR_USE_OPENMP
        for (const auto w : teams)
            if (w > 1)
                add(name + "/openmp/" + std::to_string(w),
                    {route, Backend::OPENMP, w});
#else
        static_cast<void>(teams);
#endif
    };
    family("direct", Route::direct);
    family("prepared", Route::prepared);
    family("fused", Route::fused);
}

void configure(Model &model) {
    const auto env = md::tuning::probe_environment(
        setting("MDTENSOR_BENCHMARK_FLAGS", ""));
    if (!env.valid())
        throw std::runtime_error("Check build identity and OpenMP settings");
    const auto seed = benchmarking::detail::parse_integer(
        setting("MDTENSOR_EXPRESSION_SEED", "1"), "MDTENSOR_EXPRESSION_SEED");
    if (seed > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Expression seed out of range");
    const auto teams = numbers("MDTENSOR_EXPRESSION_TEAMS", "1", env.workers);
    if (teams.front() != 1)
        throw std::invalid_argument("Expression teams must include 1");
    const auto sizes = numbers("MDTENSOR_EXPRESSION_SIZES", "7",
                               std::numeric_limits<int>::max());
    const auto keys = numbers("MDTENSOR_EXPRESSION_KEYS", "56", 228);
    const auto *path = std::getenv("MDTENSOR_EXPRESSION_MODEL");
    if (path) {
        model = Model::load(path, env);
        if (!model.valid())
            throw std::runtime_error("Invalid or mismatched expression model");
    }

    benchmarking::Settings settings;
    settings.shape = "ordered add tree, length n";
    settings.defaults.probe_team = true;
    benchmarking::detail::add_context(settings.defaults, settings);
    benchmark::AddCustomContext("mdtensor.expression_seed",
                                std::to_string(seed));
    benchmark::AddCustomContext("mdtensor.tuning_fingerprint",
                                std::to_string(env.fingerprint));
    benchmark::AddCustomContext("mdtensor.tuning_workers",
                                std::to_string(env.workers));
    benchmark::AddCustomContext("mdtensor.tuning_loaded", path ? "yes" : "no");
#ifdef MDTENSOR_USE_OPENMP
    benchmark::AddCustomContext("mdtensor.tuning_openmp", "yes");
#else
    benchmark::AddCustomContext("mdtensor.tuning_openmp", "no");
#endif
    for (const auto key : keys) {
        const auto tree = key == 56    ? register_tree<56>
                          : key == 52  ? register_tree<52>
                          : key == 228 ? register_tree<228>
                                       : nullptr;
        if (!tree)
            throw std::invalid_argument("Unsupported expression tree key");
        for (const auto n : sizes)
            tree(env, seed, n, teams, path ? &model : nullptr);
    }
}
} // namespace

int main(int argc, char **argv) {
    // The specialized registration always probes the team and treats an
    // empty filter as an error. Accept the common runner's matching flags.
    argc = static_cast<int>(
        std::remove_if(argv + 1, argv + argc, [](std::string_view arg) {
            return arg == "--probe-team" || arg == "--strict";
        }) - argv);
    argv[argc] = nullptr;
    benchmark::Initialize(&argc, argv);
    int result = EXIT_FAILURE;
    Model model;
    try {
        if (!benchmark::ReportUnrecognizedArguments(argc, argv)) {
            configure(model);
            if (benchmark::RunSpecifiedBenchmarks())
                result = EXIT_SUCCESS;
        }
    } catch (const std::exception &error) {
        std::cerr << "Expression benchmark failed: " << error.what() << '\n';
    }
    benchmark::Shutdown();
    return result;
}
