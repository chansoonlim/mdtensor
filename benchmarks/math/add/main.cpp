/**
 * @file
 * @brief Benchmark add and validate machine-specific execution choices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <chrono>

#include "benchmarks/common/benchmarking.hpp"

struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::elementwise;

    // The tuner launches one process per mode. An ordinary invocation
    // keeps the original seeds and never probes the host or reads a file.
    static inline std::uint64_t seed = 1;
    static inline std::optional<md::tuning::Context> context;
    static inline bool prepared = false;
    static inline bool plain = false;
    static inline bool expect_hit = false;

    static void configure(const benchmarking::Options &options) {
        const auto *mode = std::getenv("MDTENSOR_TUNING_SCOPE");
        const auto *start = std::getenv("MDTENSOR_TUNING_SEED");
        const auto *path = std::getenv("MDTENSOR_TUNING_PROFILE");
        const auto *expect = std::getenv("MDTENSOR_TUNING_EXPECT");
        if (!mode && !start && !path && !expect)
            return;

        const std::string_view scope = mode ? mode : "";
        prepared = scope == "prepared_execute";
        const bool validate = prepared || scope == "api_out";
        plain = scope == "plain";
        if (!validate && !plain && scope != "baseline")
            throw std::invalid_argument("Invalid MDTENSOR_TUNING_SCOPE");
        if (options.dtype != "ps" || options.accuracy != "balanced" ||
            !options.range_start || !options.probe_team ||
            ((validate || plain) && options.backend != "auto"))
            throw std::invalid_argument(
                "Tuning requires ps, balanced, positive sizes, --probe-team "
                "and --backend=auto for plain or validation");
        if ((validate && (!path || !*path)) || (!validate && path))
            throw std::invalid_argument("Unexpected or missing tuning profile");

        if (!expect)
            expect = validate ? "hit" : "none";
        const std::string_view expected = expect;
        if (validate ? (expected != "hit" && expected != "miss")
                     : expected != "none")
            throw std::invalid_argument("Invalid MDTENSOR_TUNING_EXPECT");
        expect_hit = expected == "hit";

        seed = benchmarking::detail::parse_integer(
            start ? start : "", "MDTENSOR_TUNING_SEED");
        if (seed == 0 || !std::in_range<std::uint32_t>(seed))
            throw std::invalid_argument("Expected a positive uint32 seed");

        const auto *flags = std::getenv("MDTENSOR_BENCHMARK_FLAGS");
        const auto env = md::tuning::probe_environment(flags ? flags : "");
        if (!env.valid())
            throw std::runtime_error(
                "Missing build flags or invalid host probe");
        if (validate) {
            auto profile = md::tuning::Profile::load(path, env);
            if (!profile.valid())
                throw std::runtime_error(
                    "Invalid or mismatched tuning profile");
            context.emplace(md::tuning::make_context(std::move(profile), env));
        }
        benchmark::AddCustomContext("mdtensor.tuning_fingerprint",
                                    std::to_string(env.fingerprint));
        benchmark::AddCustomContext("mdtensor.tuning_workers",
                                    std::to_string(env.workers));
        // A compiler can expose OpenMP to the benchmark harness while
        // the library itself offers only serial and SIMD implementations.
#ifdef MDTENSOR_USE_OPENMP
        benchmark::AddCustomContext("mdtensor.tuning_openmp", "yes");
#else
        benchmark::AddCustomContext("mdtensor.tuning_openmp", "no");
#endif
        benchmark::AddCustomContext("mdtensor.tuning_seed",
                                    std::to_string(seed));
        benchmark::AddCustomContext("mdtensor.tuning_scope", mode);
        benchmark::AddCustomContext("mdtensor.tuning_expect", expect);
        benchmark::AddCustomContext("mdtensor.tuning_loaded",
                                    context ? "yes" : "no");
    }

    template <typename dtype, auto policy>
    static md::Backend run(benchmark::State &state) {
        const auto len = static_cast<std::size_t>(state.range(0));
        const auto in1 = benchmarking::input<dtype>(len, seed);
        const auto in2 = benchmarking::input<dtype>(len, seed + 1);
        auto out = md::empty<dtype>(len);

        // Choose the API and prepare any reusable plan before timing.
        // An environment change or an unsupported call is not a lookup miss.
        using md::tuning::Reason;
        const bool hit = expect_hit;
        const auto reason = hit ? Reason::measured : Reason::profile_miss;
        md::tuning::Decision decision{};
        bool all_expected = true;
        const auto measure = [&](auto invoke) {
            benchmark::ClobberMemory();
            for (auto _ : state) {
                decision = invoke();
                all_expected &=
                    decision.hit == hit && decision.reason == reason;
                benchmark::ClobberMemory();
            }
        };
        const auto baseline = [&] {
            return md::tuning::baseline_add(policy, in1, in2, out);
        };
        if constexpr (std::same_as<dtype, float> &&
                      policy.accuracy == md::Accuracy::BALANCED &&
                      policy.backend == md::Backend::AUTO) {
            if (plain) {
                // Time the public overload without any dispatch observer.
                benchmark::ClobberMemory();
                for (auto _ : state) {
                    static_cast<void>(
                        md::add(md::exec::balanced, in1, in2, out));
                    benchmark::ClobberMemory();
                }
            } else if (!context) {
                measure(baseline);
            } else if (prepared) {
                // Report warm preparation separately. Profiling and file
                // loading belong to initialization and never run here.
                using clock = std::chrono::steady_clock;
                using ns = std::chrono::duration<double, std::nano>;
                constexpr int count = 128;
                const auto start = clock::now();
                for (int i = 0; i < count; ++i) {
                    benchmark::ClobberMemory();
                    auto p = context->prepare_add(policy, in1, in2, out);
                    benchmark::DoNotOptimize(p);
                }
                const auto prepare_ns = ns(clock::now() - start).count() / count;
                const auto plan = context->prepare_add(policy, in1, in2, out);
                measure([&] { return plan.execute(in1, in2, out); });
                state.counters["prepare_ns"] = prepare_ns;
            } else {
                measure([&] { return context->add(policy, in1, in2, out); });
            }
        } else {
            measure(baseline);
        }
        if (context && !all_expected)
            throw std::runtime_error(
                hit ? "Tuning profile missed the measured call"
                    : "Expected a tuning profile miss on every measured call");

        // Check the measured dispatch against scalar addition outside the
        // timer, including bool and full-range modular integer inputs.
        for (std::size_t i = 0; i < len; ++i) {
            if (out(i) != md::add(in1(i), in2(i)))
                throw std::runtime_error("add mismatch at index " +
                                         std::to_string(i));
        }
        // Infer the plain label on the same buffers only after checking the
        // timed result. The instrumented call writes into out as well.
        return plain ? baseline().backend : decision.backend;
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "add";
    settings.defaults.dtype = "ps";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
