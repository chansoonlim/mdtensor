/**
 * @file
 * @brief Compare complete, ordered float32 expressions at a fixed team cap.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "benchmarks/common/benchmarking.hpp"

#include <algorithm>
#include <cmath>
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
        const auto n =
            benchmarking::detail::parse_integer(text.substr(0, comma), name);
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

enum Tree : unsigned {
    left_sum = 56,
    right_sum = 52,
    balanced_sum = 228,
    product_sum = 76801,
    scaled_difference = 6359041,
    sine_sum = 13441,
    sine_product = 631169,
};

// Force float rounding between operations in the independent reference,
// even when contraction is enabled. Only used outside the timed loop.
float rounded(float x) {
    const volatile float result = x;
    return result;
}

template <Tree Key> void measure(benchmark::State &state, Trial trial) {
    constexpr bool four_inputs =
        Key == balanced_sum || Key == scaled_difference;
    constexpr bool has_sine = Key == sine_sum || Key == sine_product;
    const auto n = trial.n;
    const auto seed = trial.seed * 4;
    auto a = benchmarking::input<float>(n, seed + 1);
    auto b = benchmarking::input<float>(n, seed + 2);
    auto c = benchmarking::input<float>(Key == sine_sum ? 1 : n, seed + 3);
    auto d = benchmarking::input<float>(four_inputs ? n : 1, seed + 4);
    if constexpr (Key == product_sum) {
        // Rounded product minus one is zero, a contracted FMA is nonzero.
        a(0) = 0x1.000002p0f;
        b(0) = 0x1.fffffcp-1f;
        c(0) = -1.f;
    } else if constexpr (!has_sine) {
        // A cancellation lane makes changes in grouping visible.
        a(0) = 0x1p24f;
        b(0) = 1.0f;
        c(0) = Key == scaled_difference ? 0x1p24f : -0x1p24f;
        if constexpr (Key == scaled_difference) {
            for (std::size_t i = 0; i < n; ++i)
                d(i) += 1.f; // Divisors in [1, 2].
            d(0) = 2.f;
        }
    }

    const auto expr = [&] {
        namespace lazy = md::lazy;
        if constexpr (Key == left_sum)
            return lazy::add(lazy::add(a, b), c);
        else if constexpr (Key == right_sum)
            return lazy::add(a, lazy::add(b, c));
        else if constexpr (Key == balanced_sum)
            return lazy::add(lazy::add(a, b), lazy::add(c, d));
        else if constexpr (Key == product_sum)
            return lazy::add(lazy::multiply(a, b), c);
        else if constexpr (Key == scaled_difference)
            return lazy::divide(lazy::add(a, lazy::subtract(b, c)), d);
        else if constexpr (Key == sine_sum)
            return lazy::sin(lazy::add(a, b));
        else
            return lazy::add(lazy::sin(a), lazy::multiply(b, c));
    }();
    using Expr = decltype(expr);
    constexpr auto ir = md::lazy::expression_ir<Expr>();
    static_assert(ir.key == Key && ir.fusable);
    auto out = md::zeros<float>(n);
    const auto check = [&] {
        for (std::size_t i = 0; i < n; ++i) {
            const auto expected = [&] {
                if constexpr (Key == left_sum)
                    return rounded(rounded(a(i) + b(i)) + c(i));
                else if constexpr (Key == right_sum)
                    return rounded(a(i) + rounded(b(i) + c(i)));
                else if constexpr (Key == balanced_sum)
                    return rounded(rounded(a(i) + b(i)) + rounded(c(i) + d(i)));
                else if constexpr (Key == product_sum)
                    return rounded(rounded(a(i) * b(i)) + c(i));
                else if constexpr (Key == scaled_difference)
                    return rounded(rounded(a(i) + rounded(b(i) - c(i))) / d(i));
                else if constexpr (Key == sine_sum)
                    return std::sin(double(rounded(a(i) + b(i))));
                else
                    return std::sin(double(a(i))) + rounded(b(i) * c(i));
            }();
            // Only vector sin and division can differ from the reference.
            // Check cancellation and contraction probes exactly.
            constexpr float eps = std::numeric_limits<float>::epsilon();
            float tolerance = 0.f;
            if constexpr (has_sine)
                tolerance = 4 * eps;
            else if constexpr (Key == scaled_difference)
                tolerance = i ? 2 * eps * std::abs(expected) : 0.f;
            if (!(std::abs(out(i) - expected) <= tolerance))
                throw std::runtime_error("Incorrect result for expression " +
                                         std::to_string(Key) + ", length " +
                                         std::to_string(n) + ", index " +
                                         std::to_string(i));
        }
    };
    const auto timed = [&](Choice choice, auto &&execute) {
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
        state.counters["operations"] = Expr::operations;
        state.counters["add_calls"] = Expr::add_only ? Expr::operations : 1;
        // AUTO (including a lookup miss) can use different loops in one
        // tree. Explicit plans use a single backend for every operation.
        if (choice.route != Route::automatic)
            return benchmarking::label_backend(state, choice.backend);
        // Benchmark buffers are disjoint. An automatic plan therefore
        // takes the short materialized loop whenever it fits.
        if (trial.deployed && n <= md::lazy::detail::short_auto_limit)
            return state.SetLabel("selected=short");
        const auto selected = [n](auto threshold) {
            return md::core::detail::select_elementwise_backend(
                Backend::AUTO, n, n, n, threshold);
        };
        const auto basic = selected(md::core::detail::arithmetic_threshold);
        if (has_sine && basic != selected(md::core::detail::sine_threshold))
            state.SetLabel("selected=mixed");
        else
            benchmarking::label_backend(state, basic);
    };

    if (!trial.deployed && trial.force.route == Route::automatic) {
        auto tmp = md::zeros<float>(n);
        auto second = md::zeros<float>(ir.operations == 3 ? n : 1);
        timed({}, [&] {
            const auto invoke = [](const auto &x, const auto &y, auto &z) {
                static_cast<void>(md::add(md::exec::balanced, x, y, z));
            };
            if constexpr (Key == right_sum) {
                invoke(b, c, tmp);
                invoke(a, tmp, out);
            } else if constexpr (Key == product_sum) {
                static_cast<void>(md::multiply(md::exec::balanced, a, b, tmp));
                invoke(tmp, c, out);
            } else if constexpr (Key == scaled_difference) {
                static_cast<void>(md::subtract(md::exec::balanced, b, c, tmp));
                invoke(a, tmp, second);
                static_cast<void>(
                    md::divide(md::exec::balanced, second, d, out));
            } else if constexpr (Key == sine_product) {
                static_cast<void>(md::sin(md::exec::balanced, a, tmp));
                static_cast<void>(
                    md::multiply(md::exec::balanced, b, c, second));
                invoke(tmp, second, out);
            } else {
                invoke(a, b, tmp);
                if constexpr (Key == balanced_sum) {
                    invoke(c, d, second);
                    invoke(tmp, second, out);
                } else if constexpr (Key == sine_sum) {
                    static_cast<void>(md::sin(md::exec::balanced, tmp, out));
                } else {
                    invoke(tmp, c, out);
                }
            }
            return 0u;
        });
        return;
    }

    auto plan =
        trial.deployed
            ? md::lazy::optimize(*trial.deployed, expr, out)
            : md::lazy::detail::trial_plan(trial.env, trial.force, expr, out);
    benchmark::DoNotOptimize(plan);
    const auto choice = plan.choice();
    if (!trial.deployed && (choice.route != trial.force.route ||
                            choice.backend != trial.force.backend ||
                            choice.workers != trial.force.workers))
        throw std::runtime_error("Forced expression choice was rejected");
    timed(choice, [&] { return plan.execute(); });
}

template <Tree Key>
void register_tree(Environment env, std::uint64_t seed, std::size_t n,
                   const std::vector<unsigned> &teams, const Model *model) {
    const auto prefix =
        "expr/" + std::to_string(Key) + "/" + std::to_string(n) + "/";
    const auto add = [&](const std::string &path, Choice force,
                         const Model *loaded = nullptr) {
        const Trial trial{env, seed, n, force, loaded};
        benchmark::RegisterBenchmark(
            prefix + path,
            [trial](benchmark::State &s) { measure<Key>(s, trial); })
            ->UseRealTime()
            ->Unit(benchmark::kNanosecond);
    };
    add("auto/auto/0", {});
    if (model) {
        add("deployed/auto/0", {}, model);
        if (n <= md::lazy::detail::short_auto_limit) {
            // Compare the deployed hit with the same plan API on a miss.
            static const Model empty;
            add("miss/auto/0", {}, &empty);
        }
    }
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

auto lookup(unsigned key) {
    switch (key) {
    case left_sum:
        return register_tree<left_sum>;
    case right_sum:
        return register_tree<right_sum>;
    case balanced_sum:
        return register_tree<balanced_sum>;
    case product_sum:
        return register_tree<product_sum>;
    case scaled_difference:
        return register_tree<scaled_difference>;
    case sine_sum:
        return register_tree<sine_sum>;
    case sine_product:
        return register_tree<sine_product>;
    default:
        throw std::invalid_argument("Unsupported expression tree key");
    }
}

void configure(Model &model) {
    const auto env =
        md::tuning::probe_environment(setting("MDTENSOR_BENCHMARK_FLAGS", ""));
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
    const auto keys = numbers("MDTENSOR_EXPRESSION_KEYS", "56",
                              std::numeric_limits<unsigned>::max());
    const auto *path = std::getenv("MDTENSOR_EXPRESSION_MODEL");
    if (path) {
        model = Model::load(path, env);
        if (!model.valid())
            throw std::runtime_error("Invalid or mismatched expression model");
    }

    benchmarking::Settings settings;
    settings.shape = "ordered expression tree, length n";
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
        const auto tree = lookup(key);
        for (const auto n : sizes)
            tree(env, seed, n, teams, path ? &model : nullptr);
    }
}
} // namespace

int main(int argc, char **argv) {
    // The specialized registration always probes the team and treats an
    // empty filter as an error. Accept the common runner's matching flags.
    argc = static_cast<int>(std::remove_if(argv + 1, argv + argc,
                                           [](std::string_view arg) {
                                               return arg == "--probe-team" ||
                                                      arg == "--strict";
                                           }) -
                            argv);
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
