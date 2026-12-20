/**
 * @file
 * @brief Compare one and multiple right-hand sides in a single solve.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#define BENCHMARK_SKIP_INTEGER_TYPES

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

#include "benchmarks/common/benchmarking.hpp"

enum class Case { single, multi, dense, tridiagonal, mixed, scaled, blocks };

template <Case kind> struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto suffix = [] {
        switch (kind) {
        case Case::single: return "/single_rhs";
        case Case::multi: return "/multi_rhs";
        case Case::dense: return "/dense_control";
        case Case::tridiagonal: return "/tridiagonal";
        case Case::mixed: return "/mixed_rhs";
        case Case::scaled: return "/scaled_columns";
        case Case::blocks: return "/independent_blocks";
        }
    }();

    static constexpr auto order(std::size_t n) {
        // Reserve the last two equations for a sensitive independent block.
        return kind == Case::blocks && n >= 2 ? n - 2 : n;
    }

    static constexpr long double d = 0x1p-24L;
    static constexpr long double b_off = 0x1p-27L;

    static constexpr auto kernel(std::size_t n) {
        return n == 1 ? "kernel=diagonal" : "kernel=lu";
    }

    template <typename T>
    static void validate(const auto &a, const auto &b, const auto &x,
                         std::size_t n, std::size_t k) {
        // Compare each component with its analytic solution. The small
        // mixed-RHS components require a relative bound even near zero.
        constexpr bool banded = kind == Case::tridiagonal;
        const auto steps = banded ? 16.L : std::max(16.L, 2.L * n + 1);
        const auto tolerance = steps * std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                const auto value = x(i, j);
                if (!md::core::is_finite_value(value) ||
                    (kind != Case::mixed && std::abs(value) > 1))
                    throw std::runtime_error("solve result out of range");
                if constexpr (kind == Case::mixed) {
                    // A=(1-d)I+dJ, B=(1-b)I+bJ, where every entry of J is 1.
                    const auto off = (b_off - d) / ((1 - d) * (1 + (n - 1) * d));
                    const auto want = off + (i == j ? (1 - b_off) / (1 - d) : 0);
                    if (!(std::abs(value - want) <= tolerance * std::abs(want)))
                        throw std::runtime_error("solve mixed RHS mismatch");
                } else if constexpr (!banded) {
                    int expected = 2 * (i == j) - 1;
                    if constexpr (kind == Case::single || kind == Case::multi)
                        expected = (i == j) - (i == (j + 1) % n);
                    if (i >= order(n))
                        expected = i == order(n) ? 3 : -3;
                    if (!(std::abs(3.L * value - expected) <= tolerance))
                        throw std::runtime_error("solve forward check failed");
                }
            }
        }

        // Keep setup quadratic. Check every RHS in the first, middle and
        // last rows, or every equation for one RHS or a tridiagonal A.
        for (std::size_t i = 0; i < n; ++i) {
            if (!banded && k > 1 && i != 0 && i != n / 2 && i != n - 1)
                continue;
            const auto begin = banded && i ? i - 1 : 0;
            const auto end = banded ? std::min(n, i + 2) : n;
            for (std::size_t j = 0; j < k; ++j) {
                long double residual = -b(i, j);
                long double scale = std::abs(residual);
                for (auto p = begin; p < end; ++p) {
                    const auto term =
                        static_cast<long double>(a(i, p)) * x(p, j);
                    residual += term;
                    scale += std::abs(term);
                }
                // A fixed absolute threshold hides missing inverse tails.
                // Rounding three subnormal x values can cost (1+4+1)/2 ulps.
                constexpr auto floor =
                    3.L * std::numeric_limits<T>::denorm_min();
                if (!md::core::is_finite_value(scale) ||
                    !(std::abs(residual) <= tolerance * scale + floor))
                    throw std::runtime_error("solve residual too large");
            }
        }
    }

    template <typename T, md::Backend backend>
    static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto k = kind == Case::single ? 1 : n;
        auto a = md::empty<T>(md::dims<2>{n, n});
        auto b = md::empty<T>(md::dims<2>{n, k});
        auto x = md::empty<T>(md::dims<2>{n, k});

        // A = 3Z is strictly diagonally dominant. Sparse solutions have
        // columns (e_j - e_{j+1})/3, the dense control (2e_j - ones)/3.
        // The tridiagonal system uses the identity as a matrix RHS.
        for (std::size_t i = 0; i < n; ++i) {
            T sum{};
            for (std::size_t j = 0; j < n; ++j) {
                if constexpr (kind == Case::tridiagonal) {
                    a(i, j) = i == j ? 4 : i + 1 == j || j + 1 == i ? -1 : 0;
                } else if constexpr (kind == Case::mixed) {
                    a(i, j) = i == j ? 1 : d;
                } else if constexpr (kind == Case::scaled || kind == Case::blocks) {
                    // 3TC with T=tridiag(1,17/8,1) and periodic column scales.
                    if (i < order(n) && j < order(n)) {
                        const auto t = i == j ? T{2.125}
                                      : i + 1 == j || j + 1 == i ? T{1} : T{0};
                        a(i, j) = 3 * t * (j % 3 ? T{0.75} : T{1});
                    } else if (i >= order(n) && j >= order(n)) {
                        a(i, j) = i + 1 == n && j + 1 == n ? 1 - d : 1;
                    } else {
                        a(i, j) = 0;
                    }
                    sum += a(i, j);
                } else {
                    const auto r = (31 * i + 29 * j + 5 * i * j) % 13;
                    a(i, j) = i == j ? 6 * T(n) : r < 6 ? 3 : -3;
                    sum += a(i, j);
                }
            }
            for (std::size_t j = 0; j < k; ++j) {
                if constexpr (kind == Case::tridiagonal)
                    b(i, j) = i == j;
                else if constexpr (kind == Case::mixed)
                    b(i, j) = i == j ? 1 : b_off;
                else if (i >= order(n))
                    b(i, j) = i == order(n) ? 0 : d;
                else if constexpr (kind != Case::single && kind != Case::multi)
                    b(i, j) = (2 * a(i, j) - sum) / 3;
                else
                    b(i, j) = (a(i, j) - a(i, (j + 1) % n)) / 3;
            }
        }

        const auto solve = [&] {
            return md::linalg::solve<void, backend>(a, b, x);
        };
        if (!solve().second)
            throw std::runtime_error("solve rejected a nonsingular system");
        validate<T>(a, b, x, n, k);

        benchmark::ClobberMemory();
        for (auto _ : state) {
            static_cast<void>(solve());
            benchmark::ClobberMemory();
        }
    }
};

int main(int argc, char **argv) {
    benchmarking::Settings settings;
    settings.benchmark_name = "solve";
    settings.complexity = benchmark::oNone;
    settings.defaults.range_start = 8;
    settings.defaults.range_step = 2;
    settings.defaults.range_end = 64;

    return benchmarking::run<Target<Case::single>, Target<Case::multi>,
                             Target<Case::dense>, Target<Case::tridiagonal>,
                             Target<Case::mixed>, Target<Case::scaled>,
                             Target<Case::blocks>>(
        argc, argv, std::move(settings));
}
