/**
 * @file
 * @brief Common runtime dispatcher for mdtensor benchmarks.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cctype>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <benchmark/benchmark.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/mdtensor.hpp"
#endif

namespace md = mdtensor;

namespace benchmarking {

// Describe the measured shape, not every possible use of the operation.
// A single system can take a backend argument but has no batch to split.
// A fixed kernel has no selectable backend at all.
enum class Dispatch { elementwise, batch, rows, single, fixed };

// Identical operands across backend runs. Setup is outside the timed loop.
template <typename T>
[[nodiscard]] auto input(const auto &shape, std::uint64_t seed = 1) {
    if constexpr (std::is_floating_point_v<T>) {
        return md::random::rand<T>(shape, std::nullopt,
                                   md::random::seed_t{seed});
    } else {
        return md::random::randint<T>(shape, std::nullopt, std::nullopt,
                                      std::nullopt, md::random::seed_t{seed});
    }
}

// Keep the requested mode in the benchmark name. Record the loop selected
// for the measured input separately, including runtime AUTO decisions.
inline void label_backend(benchmark::State &state, md::Backend backend) {
    switch (backend) {
    case md::Backend::NATIVE:
        return state.SetLabel("selected=native");
    case md::Backend::SIMD:
        return state.SetLabel("selected=simd");
#ifdef MDTENSOR_USE_OPENMP
    case md::Backend::OPENMP:
        return state.SetLabel("selected=openmp");
#endif
    default:
        throw std::invalid_argument("Expected a resolved benchmark backend.");
    }
}

struct Options {
    std::string dtype = "ps";
    std::string backend = "auto";
    std::string accuracy = "balanced";
    bool range_multiplier = true;
    std::size_t range_start = 1;
    std::size_t range_end = 1'000'000;
    std::size_t range_step = 10;
    // Additional default arguments, e.g. points around dispatch thresholds.
    // Any explicit --range_* option requests just the caller's range.
    std::span<const std::int64_t> extra_sizes{};
    bool strict = false;
    bool probe_team = false;
};

struct Settings {
    Options defaults{};
    std::string benchmark_name{};
    std::string context_prefix = "mdtensor";
    benchmark::TimeUnit unit = benchmark::kMicrosecond;
    benchmark::BigO complexity = benchmark::oN;
    bool use_real_time = true;
    // n is the size in the benchmark name. Describe non-vector cases locally.
    std::string shape = "n";
};

namespace detail {

[[nodiscard]] inline std::optional<std::string_view>
option_value(std::string_view argument, std::string_view option_name,
             int &read_index, int argc, char **argv) {
    if (argument == option_name) {
        if (++read_index >= argc) {
            throw std::invalid_argument(std::string(option_name) +
                                        " requires a value");
        }
        return std::string_view(argv[read_index]);
    }

    if (argument.size() > option_name.size() &&
        argument.compare(0, option_name.size(), option_name) == 0 &&
        argument[option_name.size()] == '=') {
        return argument.substr(option_name.size() + 1);
    }

    return std::nullopt;
}

[[nodiscard]] inline std::size_t parse_integer(std::string_view text,
                                               std::string_view option_name) {
    std::size_t value{};
    const auto [ptr, error] =
        std::from_chars(text.data(), text.data() + text.size(), value);

    if (error != std::errc{} || ptr != text.data() + text.size()) {
        throw std::invalid_argument(
            std::string(option_name) +
            " has an invalid integer value: " + std::string(text));
    }

    return value;
}

[[nodiscard]] inline Options parse_options(int &argc, char **argv,
                                           Options options = {}) {
    int write_index = 1;

    for (int read_index = 1; read_index < argc; ++read_index) {
        const std::string_view argument(argv[read_index]);

        if (argument == "--strict") {
            options.strict = true;
        } else if (argument == "--probe-team") {
            options.probe_team = true;
        } else if (const auto value = option_value(argument, "--dtype",
                                                   read_index, argc, argv)) {
            options.dtype = *value;

        } else if (const auto value = option_value(argument, "--backend",
                                                   read_index, argc, argv)) {
            options.backend = *value;

        } else if (const auto value = option_value(argument, "--accuracy",
                                                   read_index, argc, argv)) {
            options.accuracy = *value;

        } else if (const auto value = option_value(argument, "--range_start",
                                                   read_index, argc, argv)) {
            options.extra_sizes = {};
            options.range_start = parse_integer(*value, "--range_start");

        } else if (const auto value = option_value(argument, "--range_end",
                                                   read_index, argc, argv)) {
            options.extra_sizes = {};
            options.range_end = parse_integer(*value, "--range_end");

        } else if (const auto value = option_value(argument, "--range_step",
                                                   read_index, argc, argv)) {
            options.extra_sizes = {};
            options.range_step = parse_integer(*value, "--range_step");

        } else {
            argv[write_index++] = argv[read_index];
        }
    }

    // Validate the merged options, so a single override is checked against
    // the benchmark's default for the other endpoint.
    if (options.range_start > options.range_end) {
        throw std::invalid_argument(
            "--range_start must not exceed --range_end");
    }
    if (!std::in_range<std::int64_t>(options.range_end)) {
        throw std::invalid_argument("--range_end must fit in int64_t");
    }
    if (!std::in_range<int>(options.range_step) || options.range_step == 0) {
        throw std::invalid_argument("--range_step must be a positive int");
    }
    if (options.range_multiplier && options.range_step == 1) {
        throw std::invalid_argument(
            "--range_step must be at least 2 for powers");
    }
    // Google Benchmark indexes the instances of one family with an int.
    if (!options.range_multiplier &&
        (options.range_end - options.range_start) / options.range_step >=
            std::numeric_limits<int>::max()) {
        throw std::invalid_argument("--range_step produces too many sizes");
    }

    argc = write_index;
    argv[write_index] = nullptr;

    return options;
}

template <typename Target, typename dtype, md::Backend backend>
[[nodiscard]] consteval bool target_supports() {
    if constexpr (requires {
                      {
                          Target::template supports<dtype, backend>()
                      } -> std::convertible_to<bool>;
                  }) {
        return static_cast<bool>(Target::template supports<dtype, backend>());
    } else {
        return true;
    }
}

[[nodiscard]] inline std::string
make_benchmark_name(const Settings &settings, std::string_view dtype_name,
                    std::string_view mpmode_name) {
    const std::string prefix = settings.benchmark_name.empty()
                                   ? std::string{}
                                   : settings.benchmark_name + "/";
    return prefix + std::string(dtype_name) + "/" + std::string(mpmode_name);
}

// Google Benchmark stops the clock when the state loop finishes. Label
// the operation's actual choice whenever the target returns it.
template <typename Target, typename dtype, auto policy>
inline void measure(benchmark::State &state) {
    constexpr auto path = Target::dispatch;
    const auto n = static_cast<std::size_t>(state.range(0));
    if constexpr (path == Dispatch::rows ||
                  (path == Dispatch::elementwise && requires {
                       { Target::template run<dtype, policy>(state) }
                           -> std::same_as<md::Backend>;
                   })) {
        const auto selected = Target::template run<dtype, policy>(state);
        if (n)
            label_backend(state, selected);
    } else if constexpr (path == Dispatch::fixed || path == Dispatch::single) {
        if constexpr (path == Dispatch::fixed) {
            Target::template run<dtype>(state);
        } else {
            Target::template run<dtype, policy>(state);
        }
        if (n) {
            if constexpr (requires {
                              Target::template kernel<dtype, policy>(n);
                          })
                state.SetLabel(Target::template kernel<dtype, policy>(n));
            else if constexpr (requires { Target::template kernel<policy>(n); })
                state.SetLabel(Target::template kernel<policy>(n));
            else
                state.SetLabel(Target::kernel(n));
        }
    } else {
        Target::template run<dtype, policy>(state);
        if constexpr (path == Dispatch::elementwise) {
            // Packed 1-D built-ins follow run_builtin with these extents.
            constexpr auto threshold = [] {
                if constexpr (std::same_as<dtype, float> &&
                              requires { Target::threshold; })
                    return Target::threshold;
                else
                    return md::core::detail::general_threshold;
            }();
            if (n)
                label_backend(state,
                              md::core::detail::select_elementwise_backend(
                                  policy.backend, n, n, n, threshold));
        } else {
            static_assert(path == Dispatch::batch);
            // Generic batch_impl uses its ordered loop unless explicitly
            // asked for OpenMP. All these targets have positive batch rank.
            if (n)
                label_backend(state, policy.backend == md::Backend::AUTO
                                         ? md::Backend::NATIVE
                                         : policy.backend);
        }
    }
    if (!n)
        state.SetLabel("kernel=empty");
    state.SetComplexityN(state.range(0));
}

template <typename Target, typename dtype, md::Backend backend,
          md::Accuracy accuracy>
inline void register_policy(const Options &options, const Settings &settings,
                            std::string_view dtype_name,
                            std::string_view mpmode_name,
                            std::string_view accuracy_name) {
    std::string name = make_benchmark_name(settings, dtype_name, mpmode_name);
    if (options.accuracy == "all")
        name += "/" + std::string(accuracy_name);
    if constexpr (requires { Target::suffix; })
        name += Target::suffix;

    auto *registered = benchmark::RegisterBenchmark(
        name.c_str(), &measure<Target, dtype, md::Policy<accuracy, backend>{}>);

    registered->Unit(settings.unit);

    if (options.range_multiplier) {
        registered->RangeMultiplier(static_cast<int>(options.range_step))
            ->Range(static_cast<std::int64_t>(options.range_start),
                    static_cast<std::int64_t>(options.range_end));
    } else {
        // DenseRange adds the step once past the last argument, even
        // when that argument is INT64_MAX. Stop before the addition.
        for (auto n = options.range_start;; n += options.range_step) {
            registered->Arg(static_cast<std::int64_t>(n));
            if (options.range_end - n < options.range_step)
                break;
        }
    }

    for (const auto n : options.extra_sizes)
        registered->Arg(n);

    if (settings.use_real_time) {
        registered->UseRealTime();
    }
    // BigO and RMS inherit the first label. Never fit across runtime
    // dispatch paths, and never feed a zero size to a complexity fit.
    constexpr bool varies = Target::dispatch == Dispatch::rows ||
                            (Target::dispatch == Dispatch::elementwise &&
                             backend == md::Backend::AUTO);
    if (!varies && options.range_start != 0 &&
        settings.complexity != benchmark::oNone) {
        registered->Complexity(settings.complexity);
    }
}

// Compare alternatives only where the input exercises distinct numerical
// kernels. Single-policy runs preserve names and record the policy in context.
template <typename Target, typename dtype, md::Backend backend>
[[nodiscard]] inline std::size_t
register_one(const Options &options, const Settings &settings,
             std::string_view dtype_name, std::string_view backend_name) {
    if constexpr (!target_supports<Target, dtype, backend>()) {
        return 0;
    } else {
        constexpr bool selectable = [] {
            if constexpr (requires { Target::compare_accuracy; })
                return Target::compare_accuracy &&
                       (std::same_as<dtype, float> ||
                        std::same_as<dtype, double>);
            return false;
        }();
        const bool all = options.accuracy == "all";
        std::size_t count = 0;
        const auto add = [&]<md::Accuracy A>(std::string_view name) {
            if (options.accuracy == name || (all && selectable)) {
                register_policy<Target, dtype, backend, A>(
                    options, settings, dtype_name, backend_name, name);
                ++count;
            }
        };
        if constexpr (selectable)
            add.template operator()<md::Accuracy::FAST>("fast");
        // Single runs include the broader range and retry controls. Only
        // compare all three policies when every policy supports the fixture.
        add.template operator()<md::Accuracy::BALANCED>("balanced");
        add.template operator()<md::Accuracy::ACCURATE>("accurate");
        return count;
    }
}

template <typename Target, typename dtype>
[[nodiscard]] inline std::size_t register_modes(const Options &options,
                                                const Settings &settings,
                                                std::string_view dtype_name) {
    const bool all = options.backend == "all";
    std::size_t count = 0;

    const auto register_mode = [&]<md::Backend backend>(std::string_view name) {
        if (all || options.backend == name) {
            count += register_one<Target, dtype, backend>(options, settings,
                                                          dtype_name, name);
        }
    };

    constexpr auto path = Target::dispatch;
    register_mode.template operator()<md::Backend::AUTO>("auto");
    if constexpr (path == Dispatch::single) {
        // Keep explicit requests for rank-zero batches, but measure their
        // one kernel just once under --backend=all.
        if (!all) {
            register_mode.template operator()<md::Backend::NATIVE>("native");
            if constexpr (requires { Target::accepts_simd; }) {
                static_assert(Target::accepts_simd);
                register_mode.template operator()<md::Backend::SIMD>("simd");
            }
        }
    } else if constexpr (path != Dispatch::fixed) {
        register_mode.template operator()<md::Backend::NATIVE>("native");
        if constexpr (path == Dispatch::elementwise) {
            register_mode.template operator()<md::Backend::SIMD>("simd");
        }
#ifdef MDTENSOR_USE_OPENMP
        register_mode.template operator()<md::Backend::OPENMP>("openmp");
#endif
    }

    return count;
}

template <typename Target>
[[nodiscard]] inline std::size_t register_benchmarks(const Options &options,
                                                     const Settings &settings) {
    if constexpr (requires { Target::configure(options); })
        Target::configure(options);
    const bool all = options.dtype == "all";
    std::size_t count = 0;

    const auto register_dtype = [&]<typename dtype>(std::string_view name) {
        if (all || options.dtype == name) {
            count += register_modes<Target, dtype>(options, settings, name);
        }
    };

#ifndef BENCHMARK_SKIP_INTEGER_TYPES
    register_dtype.template operator()<bool>("b");

    register_dtype.template operator()<std::uint8_t>("u8");
    register_dtype.template operator()<std::uint16_t>("u16");
    register_dtype.template operator()<std::uint32_t>("u32");
    register_dtype.template operator()<std::uint64_t>("u64");

    register_dtype.template operator()<std::int8_t>("i8");
    register_dtype.template operator()<std::int16_t>("i16");
    register_dtype.template operator()<std::int32_t>("i32");
    register_dtype.template operator()<std::int64_t>("i64");
#endif

#ifndef BENCHMARK_SKIP_FLOATING_POINT_TYPES
    register_dtype.template operator()<float>("ps");
    register_dtype.template operator()<double>("pd");
    register_dtype.template operator()<long double>("pl");
#endif

    return count;
}

// Record conditions once, before Google Benchmark starts timing. A probe
// can warm up workers, so only start a team when explicitly requested.
inline std::string proc_value(const char *path, std::string_view key) {
#ifdef __linux__
    std::ifstream file(path);
    for (std::string line; std::getline(file, line);) {
        if (!line.starts_with(key))
            continue;
        const auto colon = line.find(':');
        if (colon != std::string::npos) {
            if (const auto value = line.find_first_not_of(" \t", colon + 1);
                value != std::string::npos)
                return line.substr(value);
        }
    }
#else
    (void)path;
    (void)key;
#endif
    return "unknown";
}

inline void add_context(const Options &options, const Settings &settings) {
    if (settings.context_prefix.empty())
        return;

    const auto add = [&](const char *key, const std::string &value) {
        benchmark::AddCustomContext(settings.context_prefix + "." + key, value);
    };
    const auto env = [](const char *name, const char *fallback = "unset") {
        const auto *value = std::getenv(name);
        return value && *value ? value : fallback;
    };

    add("dtype", options.dtype);
    add("backend", options.backend);
    add("accuracy", options.accuracy);
    add("shape", settings.shape);
    add("layout", "contiguous row-major");
    add("cpu", proc_value("/proc/cpuinfo", "model name"));
    add("affinity", proc_value("/proc/self/status", "Cpus_allowed_list:"));
#if defined(__clang__)
    add("compiler", "clang " __clang_version__);
#elif defined(__GNUC__)
    add("compiler", "gcc " __VERSION__);
#elif defined(_MSC_VER)
    add("compiler", "msvc " + std::to_string(_MSC_FULL_VER));
#else
    add("compiler", "unknown");
#endif
    // Full flags (e.g. FP contraction) cannot be inferred from macros.
    add("flags", env("MDTENSOR_BENCHMARK_FLAGS", "unknown"));
    add("cplusplus", std::to_string(__cplusplus));
#if defined(__FAST_MATH__)
    add("fp", "fast-math");
#elif defined(__ASSOCIATIVE_MATH__)
    add("fp", "associative-math");
#else
    add("fp", "default");
#endif
#ifdef _OPENMP
    add("openmp", std::to_string(_OPENMP));
    add("omp_num_threads", env("OMP_NUM_THREADS"));
    add("omp_max_threads", std::to_string(omp_get_max_threads()));
    add("omp_thread_limit", std::to_string(omp_get_thread_limit()));
    add("omp_dynamic", omp_get_dynamic() ? "true" : "false");
    add("omp_proc_bind", env("OMP_PROC_BIND"));
    add("omp_places", env("OMP_PLACES"));
    add("omp_wait_policy", env("OMP_WAIT_POLICY"));
    add("gomp_spincount", env("GOMP_SPINCOUNT"));
    add("kmp_blocktime", env("KMP_BLOCKTIME"));
    add("gomp_cpu_affinity", env("GOMP_CPU_AFFINITY"));
    add("kmp_affinity", env("KMP_AFFINITY"));
    add("kmp_hw_subset", env("KMP_HW_SUBSET"));
    if (options.probe_team) {
        // /proc/self/status describes the leader only. Read each worker's
        // allowed CPUs after binding, preserving duplicates and team order.
        // The current CPU of an unbound thread can change while sampling.
        std::vector<std::string> masks(
            std::min(omp_get_max_threads(), omp_get_thread_limit()));
        int size = 0;
#pragma omp parallel shared(size, masks)
        {
#pragma omp single
            size = omp_get_num_threads();
            try {
                masks[omp_get_thread_num()] = proc_value(
                    "/proc/thread-self/status", "Cpus_allowed_list:");
            } catch (...) {
                // Leave the entry empty. Exceptions cannot escape the team.
            }
        }
        std::string placement;
        for (int i = 0; i < size; ++i) {
            if (masks[i].empty() || masks[i] == "unknown") {
                placement = "unknown";
                break;
            }
            if (i)
                placement += '|';
            placement += masks[i];
        }
        add("omp_probe_team", std::to_string(size));
        add("omp_probe_affinity", placement);
    } else {
        add("omp_probe_team", "unmeasured");
        add("omp_probe_affinity", "unmeasured");
    }
#else
    add("openmp", "disabled");
#endif
}

} // namespace detail

template <typename... Targets>
[[nodiscard]] inline int run(int argc, char **argv, Settings settings = {}) {
    // libgomp can bind the main thread before main(). Re-exec would
    // make this single place the CPU set for the entire next team.
#ifndef _OPENMP
    benchmark::MaybeReenterWithoutASLR(argc, argv);
#endif

    try {
        const Options options =
            detail::parse_options(argc, argv, std::move(settings.defaults));

        std::size_t registered_count = 0;
        ((registered_count +=
          detail::register_benchmarks<Targets>(options, settings)),
         ...);
        if (registered_count == 0) {
            std::cerr << "No benchmark combination matched dtype="
                      << options.dtype << ", backend=" << options.backend
                      << ", accuracy=" << options.accuracy << '\n';
            return EXIT_FAILURE;
        }

        detail::add_context(options, settings);

        benchmark::Initialize(&argc, argv);
        if (benchmark::ReportUnrecognizedArguments(argc, argv)) {
            benchmark::Shutdown();
            return EXIT_FAILURE;
        }

        std::size_t matched = 0;
        try {
            matched = benchmark::RunSpecifiedBenchmarks();
        } catch (const std::exception &error) {
            benchmark::Shutdown();
            std::cerr << "Benchmark execution failed: " << error.what() << '\n';
            return EXIT_FAILURE;
        }
        benchmark::Shutdown();
        return options.strict && !matched ? EXIT_FAILURE : EXIT_SUCCESS;

    } catch (const std::exception &error) {
        std::cerr << "Benchmark option error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}

} // namespace benchmarking
