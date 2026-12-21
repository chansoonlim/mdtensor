// SPDX-License-Identifier: Apache-2.0
// Sample individual static-size control workloads. See README.md for units,
// reference solutions and the separate allocation and retry probes.

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

#include <benchmark/benchmark.h>
#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"
#endif

namespace md = mdtensor;
using std::size_t;

#ifdef MDTENSOR_COUNT_ALLOCATIONS
namespace {
struct Count {
    size_t calls{}, bytes{};
};
thread_local Count *active = nullptr;

void record(size_t n) {
    if (active) {
        ++active->calls;
        active->bytes += n;
    }
}
} // namespace

extern "C" void *__real__Znwm(size_t);
extern "C" void *__real__Znam(size_t);
extern "C" void *__wrap__Znwm(size_t n) {
    record(n);
    return __real__Znwm(n);
}
extern "C" void *__wrap__Znam(size_t n) {
    record(n);
    return __real__Znam(n);
}
#endif

namespace {
enum class Case { dense, diagonal, cancellation, range, coupled, mixed };
constexpr const char *names[]{"dense", "diagonal", "cancellation", "range",
                              "coupled", "mixed"};

template <class T, size_t... Shape>
using View = md::mdspan<T, md::extents<size_t, Shape...>>;

// K=N denotes inv. Other K use the corresponding columns of the analytic
// inverse, starting with column 2 so even the vector case tests cancellation.
template <size_t N, size_t K, size_t B> struct Workload {
    std::array<double, B * N * N> a{};
    std::array<double, B * N * K> b{};
    std::array<long double, B * N * K> expected{};

    explicit Workload(Case family) {
        for (size_t s = 0; s < B; ++s) {
            const auto kind = family == Case::mixed ? Case(s) : family;
            auto m = View<double, N, N>(a.data() + s * N * N);
            std::array<long double, N * N> storage{};
            auto inverse = View<long double, N, N>(storage.data());
            if (kind == Case::dense) {
                // A=2I+vv'/64, v=(1,...,N). Apply the rank-one inverse.
                constexpr auto d = 128 + N * (N + 1) * (2 * N + 1) / 6;
                for (size_t i = 0; i < N; ++i)
                    for (size_t j = 0; j < N; ++j) {
                        const auto v = (i + 1) * (j + 1);
                        m(i, j) = 2 * (i == j) + v / 64.;
                        inverse(i, j) = ((i == j) - (1.L * v / d)) / 2;
                    }
            } else if (kind == Case::cancellation) {
                // The first equation fixes x0+x2. In the second, this
                // cancels two large terms leaving x1=1 for RHS e2.
                for (size_t i = 0; i < N; ++i) {
                    m(i, i) = 0x1p-57;
                    inverse(i, i) = 0x1p57L;
                }
                m(0, 0) = m(0, 2) = 11 * 0x1p-61;
                m(1, 0) = m(1, 2) = 15 * 0x1p-61;
                m(1, 3) = -0x1p-86;
                m(3, 2) = -0x1p-85;
                inverse(0, 0) *= 16.L / 11;
                inverse(0, 2) = -0x1p57L;
                inverse(1, 0) = -0x1p57L * 15 / 11;
                inverse(1, 2) = 1;
                inverse(1, 3) = 0x1p28L;
                inverse(3, 2) = 0x1p29L;
            } else if (kind == Case::coupled) {
                // x3=b2/h, x4=(b2+b4)/h. Two nearly equal quotients
                // determine x2=b3/h-x0+x1. Compute that difference
                // symbolically so its small component survives rounding.
                constexpr double h = 0x1p-57;
                constexpr long double q = 1.L / (3 * h);
                m(0, 0) = m(1, 1) = 3 * h;
                m(0, 3) = m(1, 3) = m(3, 1) = m(4, 3) = -h;
                m(1, 4) = h * h;
                m(2, 3) = m(3, 0) = m(3, 2) = m(4, 4) = h;
                inverse(0, 0) = inverse(0, 2) = inverse(1, 1) = q;
                inverse(1, 2) = q - 1.L / 3;
                inverse(2, 0) = -q;
                inverse(2, 1) = q;
                inverse(1, 4) = inverse(2, 2) = inverse(2, 4) = -1.L / 3;
                inverse(2, 3) = inverse(3, 2) = inverse(4, 2) =
                    inverse(4, 4) = 1.L / h;
                for (size_t i = 5; i < N; ++i) {
                    m(i, i) = h;
                    inverse(i, i) = 1.L / h;
                }
            } else {
                for (size_t i = 0; i < N; ++i) {
                    m(i, i) = kind == Case::range ? 0x1p300 : 2. + i / 4.;
                    inverse(i, i) = 1.L / m(i, i);
                }
            }
            for (size_t i = 0; i < N; ++i)
                for (size_t j = 0; j < K; ++j) {
                    const size_t col = K == N ? j : j + 2;
                    const size_t index = (s * N + i) * K + j;
                    b[index] = i == col;
                    expected[index] = inverse(i, col);
                }
        }
    }

    auto matrix(size_t s) const {
        return View<const double, N, N>(a.data() + s * N * N);
    }
    auto rhs(size_t s) const {
        if constexpr (K == 1)
            return View<const double, N>(b.data() + s * N);
        else
            return View<const double, N, K>(b.data() + s * N * K);
    }
    auto dest(double *x, size_t s) const {
        if constexpr (K == 1)
            return View<double, N>(x + s * N);
        else
            return View<double, N, K>(x + s * N * K);
    }

    auto api(auto p) const {
        if constexpr (B == 1) {
            if constexpr (K == N)
                return md::linalg::inv(p, matrix(0));
            else
                return md::linalg::solve(p, matrix(0), rhs(0));
        } else {
            const View<const double, B, N, N> matrices(a.data());
            if constexpr (K == N)
                return md::linalg::inv(p, matrices);
            else
                return md::linalg::solve(p, matrices,
                                         View<const double, B, N, K>(b.data()));
        }
    }

    // Replay just the bounded stage outside timing. These direct static
    // double outputs enter that stage once per BALANCED system.
    size_t retries() const {
        std::array<double, N * K> tmp{};
        size_t count = 0;
        for (size_t s = 0; s < B; ++s) {
            const auto read = [&](auto i, auto j) {
                if constexpr (K == N)
                    return i == j;
                else
                    return b[(s * N + i) * K + j];
            };
            if (!md::linalg::detail::bounded_solve_columns<double, N, true>(
                    matrix(s), dest(tmp.data(), 0), read))
                ++count;
        }
        return count;
    }
};

#ifndef MDTENSOR_COUNT_ALLOCATIONS
size_t samples = 1000;
#endif
bool passed = true;

void measure(auto &w, auto run, bool usable) {
    const auto prepare = [&] {
        benchmark::DoNotOptimize(w.a);
        benchmark::DoNotOptimize(w.b);
    };
    const auto call = [&] {
        run([](auto &values, auto &flags) {
            benchmark::DoNotOptimize(values);
            benchmark::DoNotOptimize(flags);
        });
    };
#ifdef MDTENSOR_COUNT_ALLOCATIONS
    (void)usable;
    prepare();
    Count cost;
    active = &cost;
    call();
    active = nullptr;
    std::printf(",%zu,%zu\n", cost.calls, cost.bytes);
#else
    if (!usable) {
        std::puts(",0,,,,");
        return;
    }
    std::vector<double> times(samples);
    for (int i = 0; i < 8; ++i)
        call();
    using Clock = std::chrono::steady_clock;
    for (auto &t : times) {
        prepare();
        const auto start = Clock::now();
        call();
        t = std::chrono::duration<double, std::nano>(Clock::now() - start)
                .count();
    }
    std::sort(times.begin(), times.end());
    const auto rank = [&](size_t p) { return times[(samples * p - 1) / 100]; };
    const auto median = (times[(samples - 1) / 2] + times[samples / 2]) / 2;
    std::printf(",%zu,%.2f,%.2f,%.2f,%.2f\n", samples, median, rank(95),
                rank(99), times.back());
#endif
}

template <size_t N, size_t K, size_t B>
void report(Case kind, Workload<N, K, B> &w, auto policy, const char *name) {
    constexpr auto accuracy = decltype(policy)::accuracy;
    const auto evaluate = [&](const char *scope, auto run) {
        constexpr double limit = 512 * std::numeric_limits<double>::epsilon();
        size_t failed = 0, inaccurate = 0;
        long double relative = 0, zero = 0;
        run([&](auto &values, auto &flags) {
            for (size_t s = 0; s < B; ++s) {
                const auto lane = kind == Case::mixed ? Case(s) : kind;
                const bool strict = accuracy != md::Accuracy::FAST ||
                                    lane == Case::dense ||
                                    lane == Case::diagonal;
                if (!md::core::to_mdspan(flags).data_handle()[s]) {
                    passed &= !strict;
                    ++failed;
                    continue;
                }
                long double worst = 0;
                for (size_t j = 0; j < N * K; ++j) {
                    const auto index = s * N * K + j;
                    const auto want = w.expected[index];
                    const auto value = values.data()[index];
                    if (!md::core::is_finite_value(value)) {
                        passed = false;
                        worst = std::numeric_limits<long double>::infinity();
                        (want == 0 ? zero : relative) = worst;
                        continue;
                    }
                    const auto error = want == 0
                                           ? std::abs(1.L * value)
                                           : std::abs((value - want) / want);
                    auto &maximum = want == 0 ? zero : relative;
                    maximum = std::max(maximum, error);
                    worst = std::max(worst, error);
                }
                if (worst > limit) {
                    ++inaccurate;
                    passed &= !strict;
                }
            }
        });
        std::printf("%s,%zu,%zu,%zu,%s,%s,%s,%zu,%.6g,%zu,",
                    K == N ? "inv" : "solve", N, K, B,
                    names[static_cast<size_t>(kind)], name, scope, failed,
                    double(failed) / B, inaccurate);
        if constexpr (accuracy == md::Accuracy::BALANCED)
            std::printf("%.6g", double(w.retries()) / B);
        if (failed == B)
            std::printf(",,");
        else
            std::printf(",%.9Lg,%.9Lg", relative, zero);
        measure(w, run, !inaccurate && !failed);
    };
    evaluate("api", [&](auto consume) {
        auto result = w.api(policy);
        consume(result.first, result.second);
    });
    std::array<double, N * K * B> out{};
    evaluate("kernel", [&](auto consume) {
        md::tensor<bool, md::extents<size_t, B>> valid{};
        for (size_t s = 0; s < B; ++s) {
            const auto dest = w.dest(out.data(), s);
            if constexpr (K == N)
                valid(s) =
                    md::linalg::ufunc::inv_ufunc_native<double, accuracy>(
                        w.matrix(s), dest);
            else
                valid(s) = md::linalg::ufunc::solve_ufunc<double, accuracy>(
                    w.matrix(s), w.rhs(s), dest);
        }
        consume(out, valid);
    });
}

template <size_t N, size_t K, size_t B = 1> void scenario(Case kind) {
    Workload<N, K, B> w(kind);
    report(kind, w, md::exec::fast, "fast");
    report(kind, w, md::exec::balanced, "balanced");
    report(kind, w, md::exec::accurate, "accurate");
}

template <size_t N> void suite() {
    for (auto kind :
         {Case::dense, Case::diagonal, Case::cancellation, Case::range,
          Case::coupled}) {
        scenario<N, 1>(kind);
        scenario<N, 3>(kind);
        scenario<N, N>(kind);
    }
    for (auto kind : {Case::dense, Case::coupled, Case::mixed}) {
        scenario<N, 3, 4>(kind);
        scenario<N, N, 4>(kind);
    }
}
} // namespace

int main(int argc, char **argv) {
#ifdef MDTENSOR_COUNT_ALLOCATIONS
    (void)argv;
    if (argc != 1)
        return 2;
    // Check that both wrappers are effective before reporting zero counts.
    Count control;
    active = &control;
    auto *scalar = ::operator new(7);
    auto *array = ::operator new[](13);
    benchmark::DoNotOptimize(scalar);
    benchmark::DoNotOptimize(array);
    active = nullptr;
    ::operator delete(scalar);
    ::operator delete[](array);
    if (control.calls != 2 || control.bytes != 20) {
        std::fputs("Allocation counter self-check failed.\n", stderr);
        return 1;
    }
#else
    if (argc > 1) {
        const std::string_view arg(argv[1]);
        const auto end = arg.data() + arg.size();
        const auto result = std::from_chars(arg.data(), end, samples);
        if (argc != 2 || result.ec != std::errc{} || result.ptr != end ||
            samples == 0 || samples > 1000000) {
            std::fputs("Usage: latency [samples_per_row: 1..1000000]\n",
                       stderr);
            return 2;
        }
    }
#endif
    std::printf(
        "operation,order,rhs,batch,case,accuracy,scope,rejected,rejection_rate,"
        "inaccurate,bounded_retry_rate,max_relative_error,max_zero_abs_error,");
#ifdef MDTENSOR_COUNT_ALLOCATIONS
    std::puts("new_calls,new_bytes");
#else
    std::puts("samples,median_ns,p95_ns,p99_ns,max_ns");
#endif
    suite<6>();
    suite<7>();
    if (!passed)
        std::fputs("Invalid result or unexpected solver rejection.\n", stderr);
    return passed ? 0 : 1;
}
