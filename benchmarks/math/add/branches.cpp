/**
 * @file
 * @brief Compare scheduling two independent sums with a scalar dependency.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "benchmarks/common/benchmarking.hpp"

#include <barrier>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {

// Explicit serial kernels keep the scheduling decision at the branch level.
struct Branch {
    md::tensor<float, md::dims<1>> a, b, tmp;
    float result = 0;
    float expected = 0;

    Branch(std::size_t n, unsigned offset) : a(n), b(n), tmp(n) {
        // Integer-valued lanes keep either reduction exact up to the size cap.
        for (std::size_t i = 0; i < n; ++i) {
            a(i) = float(i % 5);
            b(i) = float(offset + (i % 2));
            expected += float((i % 5) + offset + (i % 2));
        }
    }

    void operator()() {
        static_cast<void>(md::add(md::exec::native, a, b, tmp));
        result = md::sum(md::exec::native, tmp);
    }

    void check() const {
        for (std::size_t i = 0; i < tmp.size(); ++i)
            if (tmp(i) != a(i) + b(i))
                throw std::runtime_error("Incorrect branch addition");
        if (result != expected)
            throw std::runtime_error("Incorrect branch reduction");
    }
};

// The first phase publishes work or shutdown. The second publishes the sum.
// Destroy the worker before its barrier, including on a failed result check.
struct Worker {
    std::barrier<> phase{2};
    bool done = false;
    std::jthread thread;

    explicit Worker(Branch &right)
        : thread([this, &right] {
              for (;;) {
                  phase.arrive_and_wait();
                  if (done)
                      return;
                  right();
                  phase.arrive_and_wait();
              }
          }) {}

    ~Worker() {
        done = true;
        phase.arrive_and_wait();
    }
};

enum class Mode { serial, spawn, persistent, openmp };

template <Mode M> struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::fixed;
    static constexpr auto suffix = M == Mode::serial       ? "/serial"
                                   : M == Mode::spawn      ? "/spawn"
                                   : M == Mode::persistent ? "/persistent"
                                                           : "/openmp";
    static constexpr auto kernel(std::size_t) { return "kernel=native"; }
    template <class T, md::Backend> static consteval bool supports() {
        return std::same_as<T, float>;
    }

    template <class T> static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        if (!n || n > 2'097'152)
            throw std::invalid_argument("Use 1 to 2097152 elements per branch");
        Branch left(n, 1), right(n, 3);
        auto measure = [&](auto execute) {
            auto evaluate = [&] {
                execute();
                return left.result * right.result;
            };
            auto check = [&](float product) {
                left.check();
                right.check();
                if (product != left.expected * right.expected)
                    throw std::runtime_error("Incorrect joined product");
            };
            check(evaluate());
            left.result = right.result = -1;
            float product = -1;
            benchmark::ClobberMemory();
            for (auto _ : state) {
                product = evaluate();
                benchmark::DoNotOptimize(product);
                benchmark::ClobberMemory();
            }
            check(product);
            state.counters["actual_workers"] = M == Mode::serial ? 1 : 2;
        };

        if constexpr (M == Mode::serial) {
            measure([&] {
                left();
                right();
            });
        } else if constexpr (M == Mode::spawn) {
            measure([&] {
                std::jthread worker([&] { right(); });
                left();
                worker.join();
            });
        } else if constexpr (M == Mode::persistent) {
            Worker worker(right);
            measure([&] {
                worker.phase.arrive_and_wait();
                left();
                worker.phase.arrive_and_wait();
            });
#ifdef _OPENMP
        } else {
            measure([&] {
                // Assign one branch per worker even on very short inputs.
                int team = 0;
#pragma omp parallel num_threads(2)
                {
                    if (omp_get_thread_num() == 0) {
                        team = omp_get_num_threads();
                        left();
                    } else {
                        right();
                    }
                }
                if (team != 2)
                    throw std::runtime_error("OpenMP needs a two-worker team");
            });
#endif
        }
    }
};
} // namespace

int main(int argc, char **argv) {
    static constexpr std::int64_t extra[] = {4096, 65536, 262144};
    benchmarking::Settings settings;
    settings.benchmark_name = "branches";
    settings.shape = "sum(a+b) * sum(c+d), length n per branch";
    settings.defaults.range_start = settings.defaults.range_end = 7;
    settings.defaults.extra_sizes = extra;
    settings.unit = benchmark::kNanosecond;
    settings.complexity = benchmark::oNone;
    return benchmarking::run<Target<Mode::serial>, Target<Mode::spawn>,
#ifdef _OPENMP
                             Target<Mode::openmp>,
#endif
                             Target<Mode::persistent>>(argc, argv,
                                                       std::move(settings));
}
