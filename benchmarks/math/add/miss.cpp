/**
 * @file
 * @brief Compare add loops with an empty context or a deployed profile.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include "benchmarks/common/benchmarking.hpp"

enum class Path { plain, direct, prepared, executor };

// The original add_miss defaults need no environment probe or file.
static md::tuning::Profile profile;

static void load_profile(const benchmarking::Options &options) {
    const auto *path = std::getenv("MDTENSOR_TUNING_PROFILE");
    if (!path)
        return;
    if (!options.probe_team || options.dtype != "ps" ||
        options.backend != "auto")
        throw std::invalid_argument(
            "Use --probe-team --dtype=ps --backend=auto with a profile");
    const auto *flags = std::getenv("MDTENSOR_BENCHMARK_FLAGS");
    const auto env = md::tuning::probe_environment(flags ? flags : "");
    profile = md::tuning::Profile::load(path, env);
    if (!profile.valid())
        throw std::runtime_error("Invalid or mismatched tuning profile");
    benchmark::AddCustomContext("mdtensor.tuning_fingerprint",
                                std::to_string(env.fingerprint));
    benchmark::AddCustomContext("mdtensor.tuning_workers",
                                std::to_string(env.workers));
#ifdef MDTENSOR_USE_OPENMP
    benchmark::AddCustomContext("mdtensor.tuning_openmp", "yes");
#else
    benchmark::AddCustomContext("mdtensor.tuning_openmp", "no");
#endif
    benchmark::AddCustomContext("mdtensor.tuning_loaded", "yes");
}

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
        if constexpr (Mode == Path::plain)
            load_profile(options);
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
            // Scope decisions can differ even at the same length. Check
            // both once, then discard decisions in all four timed loops.
            auto ctx = md::tuning::make_context(profile, profile.environment());
            benchmark::DoNotOptimize(ctx);
            auto plan = ctx.prepare_add(Policy, a, b, out);
            benchmark::DoNotOptimize(plan);
            const auto direct = ctx.add(Policy, a, b, out);
            const auto prepared = plan.execute(a, b, out);
            const auto plain = md::tuning::baseline_add(Policy, a, b, out);
            const auto check = [&](auto decision, md::tuning::Scope scope) {
                const auto expected = profile.lookup(n, scope);
                using md::tuning::Reason;
                if (decision.hit != expected.has_value() ||
                    decision.backend != expected.value_or(plain.backend) ||
                    decision.reason != (expected ? Reason::measured
                                                : Reason::profile_miss))
                    throw std::runtime_error("Unexpected add dispatch");
            };
            check(direct, md::tuning::Scope::api_out);
            check(prepared, md::tuning::Scope::prepared_execute);
            if (prepared.hit != plan.has_selection())
                throw std::runtime_error("Prepared choice was not applied");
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
            // with_executor returns void. Its label comes from the same
            // plan executed on the same buffers before timing.
            const auto decision = Mode == Path::plain    ? plain
                                  : Mode == Path::direct ? direct
                                                         : prepared;
            if (profile.valid())
                state.counters["profile_hit"] = decision.hit ? 1 : 0;
            return decision.backend;
        }
    }
};

int main(int argc, char **argv) {
    static constexpr std::int64_t extra[] = {7, 12, 16, 24, 31, 32, 64, 96};
    benchmarking::Settings settings;
    settings.benchmark_name =
        std::getenv("MDTENSOR_TUNING_PROFILE") ? "add_profile" : "add_miss";
    settings.defaults.range_end = 128;
    settings.defaults.range_step = 128;
    settings.defaults.extra_sizes = extra;
    settings.unit = benchmark::kNanosecond;
    return benchmarking::run<Miss<Path::plain>, Miss<Path::direct>,
                             Miss<Path::prepared>, Miss<Path::executor>>(
        argc, argv, std::move(settings));
}
