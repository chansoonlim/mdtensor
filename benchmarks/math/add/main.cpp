/**
 * @file
 * @brief Benchmark add and validate machine-specific execution choices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <chrono>
#include <exception>
#include <thread>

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
    static inline std::size_t idle_us{}, burst_calls{};
    static inline double burst_prepare_ns{};

    struct Probes {
        double first_ns{}, idle_ns{}, nested_ns{}, burst_ns{};
        md::Backend selected{}, nested_backend{};
    };
    static inline std::optional<Probes> probes;

    static void configure(const benchmarking::Options &options) {
        const auto *mode = std::getenv("MDTENSOR_TUNING_SCOPE");
        const auto *start = std::getenv("MDTENSOR_TUNING_SEED");
        const auto *path = std::getenv("MDTENSOR_TUNING_PROFILE");
        const auto *expect = std::getenv("MDTENSOR_TUNING_EXPECT");
        const auto *idle = std::getenv("MDTENSOR_TUNING_IDLE_US");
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

        if (const auto *burst = std::getenv("MDTENSOR_TUNING_BURST_CALLS")) {
            burst_calls = benchmarking::detail::parse_integer(
                burst, "MDTENSOR_TUNING_BURST_CALLS");
            if (!burst_calls || burst_calls > 1024 ||
                options.range_start != options.range_end ||
                options.backend == "all")
                throw std::invalid_argument(
                    "Burst requires one size, one backend and "
                    "MDTENSOR_TUNING_BURST_CALLS between 1 and 1024");
        }
        benchmark::AddCustomContext("mdtensor.tuning_burst_calls",
                                    std::to_string(burst_calls));
        if (idle) {
            idle_us = benchmarking::detail::parse_integer(
                idle, "MDTENSOR_TUNING_IDLE_US");
            if ((!idle_us && !burst_calls) || idle_us > 1'000'000 ||
                options.range_start != options.range_end ||
                options.backend == "all")
                throw std::invalid_argument(
                    "Latency probes require one size, one backend and "
                    "MDTENSOR_TUNING_IDLE_US between 1 and 1000000");
        }
        benchmark::AddCustomContext("mdtensor.tuning_idle_us",
                                    std::to_string(idle_us));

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

    // Probe only once in a single-case process, before Google Benchmark's
    // calibration. The team has already been probed during initialization.
    // Repetitions report the same one-shot values, not independent samples.
    static void probe(bool automatic, auto invoke, auto baseline,
                      const auto &a, const auto &b, auto &out) {
        if ((!idle_us && !burst_calls) || probes)
            return;

        using md::tuning::Reason;
        using Clock = std::chrono::steady_clock;
        using Ns = std::chrono::duration<double, std::nano>;
        const auto check_output = [&] {
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (out(i) != md::add(a(i), b(i)))
                    throw std::runtime_error("Latency probe result mismatch");
                // Make a later missing write observable on the same buffers.
                out(i) = out(i) == 0.f ? 1.f : 0.f;
            }
        };
        // Keep the preceding operation identical across measured paths.
        const auto warm_up = [&] {
            static_cast<void>(md::add(md::exec::balanced, a, b, out));
            benchmark::ClobberMemory();
            check_output();
        };
        const auto time_calls = [&](double &elapsed, bool nested,
                                    std::size_t count = 1) {
            bool consistent = true;
            benchmark::ClobberMemory();
            const auto start = Clock::now();
            auto d = invoke();
            benchmark::ClobberMemory();
            for (std::size_t i = 1; i < count; ++i) {
                const auto next = invoke();
                benchmark::ClobberMemory();
                consistent &= next.hit == d.hit && next.reason == d.reason &&
                              next.backend == d.backend;
            }
            elapsed = Ns(Clock::now() - start).count();
            check_output();
            if (plain && nested)
                d = baseline();
            auto expected = Reason::baseline;
            if (context) {
                expected = Reason::profile_miss;
                if (expect_hit)
                    expected = nested ? Reason::environment_changed
                                      : Reason::measured;
            }
            if (!consistent || d.hit != (expect_hit && !nested) ||
                d.reason != expected)
                throw std::runtime_error("Latency probe dispatch mismatch");
            return d.backend;
        };

        Probes result{};
        if (burst_calls) {
            if (idle_us) {
                warm_up();
                std::this_thread::sleep_for(std::chrono::microseconds(idle_us));
            }
            result.selected = time_calls(result.burst_ns, false, burst_calls);
            probes = result;
            return;
        }
        result.selected = time_calls(result.first_ns, false);
        std::this_thread::sleep_for(std::chrono::microseconds(idle_us));
        if (time_calls(result.idle_ns, false) != result.selected)
            throw std::runtime_error("Backend changed after idle");
#ifdef MDTENSOR_USE_OPENMP
        const int workers = omp_get_max_threads();
        if (automatic && workers > 1) {
            // Only the primary thread calls add. Do not time team creation
            // or propagate exceptions across the parallel region.
            std::exception_ptr failure;
#pragma omp parallel
            {
#pragma omp barrier
#pragma omp master
                {
                    try {
                        if (omp_get_num_threads() != workers ||
                            !omp_in_parallel())
                            throw std::runtime_error("Inactive probe team");
                        warm_up();
                        result.nested_backend =
                            time_calls(result.nested_ns, true);
                    } catch (...) {
                        failure = std::current_exception();
                    }
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            if (result.nested_backend != md::Backend::NATIVE &&
                result.nested_backend != md::Backend::SIMD)
                throw std::runtime_error("Unexpected nested backend");
        }
#else
        static_cast<void>(automatic);
#endif
        probes = result;
    }

    static void report_probes(benchmark::State &state, md::Backend selected) {
        if (!probes)
            return;
        if (!plain && selected != probes->selected)
            throw std::runtime_error("Probe and steady backends differ");
        if (burst_calls) {
            state.counters["burst_ns"] = probes->burst_ns;
            if (prepared)
                state.counters["burst_prepare_ns"] = burst_prepare_ns;
            return;
        }
        state.counters["first_call_ns"] = probes->first_ns;
        state.counters["idle_call_ns"] = probes->idle_ns;
        if (probes->nested_backend != md::Backend::AUTO) {
            state.counters["nested_call_ns"] = probes->nested_ns;
            state.counters["nested_backend"] =
                probes->nested_backend == md::Backend::NATIVE ? 1 : 2;
            state.counters["nested_hit"] = 0;
        }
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
        const auto baseline = [&] {
            return md::tuning::baseline_add(policy, in1, in2, out);
        };
        const auto measure = [&](auto invoke) {
            if constexpr (std::same_as<dtype, float> &&
                          policy.accuracy == md::Accuracy::BALANCED)
                probe(policy.backend == md::Backend::AUTO, invoke, baseline,
                      in1, in2, out);
            benchmark::ClobberMemory();
            for (auto _ : state) {
                decision = invoke();
                all_expected &=
                    decision.hit == hit && decision.reason == reason;
                benchmark::ClobberMemory();
            }
        };
        if constexpr (std::same_as<dtype, float> &&
                      policy.accuracy == md::Accuracy::BALANCED &&
                      policy.backend == md::Backend::AUTO) {
            if (plain) {
                // No dispatch observer in the public call. Report the label
                // after timing and checking the output.
                const auto direct = [&] {
                    static_cast<void>(md::add(policy, in1, in2, out));
                };
                probe(
                    true,
                    [&] {
                        direct();
                        return md::tuning::Decision{};
                    },
                    baseline, in1, in2, out);
                benchmark::ClobberMemory();
                for (auto _ : state) {
                    direct();
                    benchmark::ClobberMemory();
                }
            } else if (!context) {
                measure(baseline);
            } else if (prepared) {
                using clock = std::chrono::steady_clock;
                using ns = std::chrono::duration<double, std::nano>;
                const auto plan = [&] {
                    if (!burst_calls || probes)
                        return context->prepare_add(policy, in1, in2, out);
                    const auto start = clock::now();
                    auto p = context->prepare_add(policy, in1, in2, out);
                    benchmark::DoNotOptimize(p);
                    burst_prepare_ns = ns(clock::now() - start).count();
                    return p;
                }();
                measure([&] { return plan.execute(in1, in2, out); });

                // Report warm preparation after execution. Neither this
                // loop nor the initial plan creation enters a call probe.
                constexpr int count = 128;
                const auto start = clock::now();
                for (int i = 0; i < count; ++i) {
                    benchmark::ClobberMemory();
                    auto p = context->prepare_add(policy, in1, in2, out);
                    benchmark::DoNotOptimize(p);
                }
                const auto prepare_ns = ns(clock::now() - start).count() / count;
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
        const auto selected = plain ? baseline().backend : decision.backend;
        report_probes(state, selected);
        return selected;
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;

    settings.benchmark_name = "add";
    settings.defaults.dtype = "ps";
    settings.defaults.range_end = 10'000'000;

    return benchmarking::run<Target>(argc, argv, std::move(settings));
}
