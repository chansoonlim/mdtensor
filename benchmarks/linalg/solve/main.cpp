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

enum class Case { single, multi, dense, tridiagonal };

template <Case kind> struct Target {
    static constexpr auto dispatch = benchmarking::Dispatch::single;
    static constexpr auto suffix = kind == Case::single  ? "/single_rhs"
                                   : kind == Case::multi ? "/multi_rhs"
                                   : kind == Case::dense ? "/dense_control"
                                                         : "/tridiagonal";

    static constexpr auto kernel(std::size_t n) {
        return n == 1 ? "kernel=diagonal" : "kernel=lu";
    }

    template <typename T>
    static void validate(const auto &a, const auto &b, const auto &x,
                         std::size_t n, std::size_t k) {
        // These systems have condition number at most 3 in the infinity
        // norm. Allow roundoff to grow with the substitution length, but
        // keep a fixed bound for the three-term tridiagonal equations.
        constexpr bool banded = kind == Case::tridiagonal;
        const auto steps = banded ? 16.L : std::max(16.L, 2.L * n + 1);
        const auto tolerance = steps * std::numeric_limits<T>::epsilon();
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < k; ++j) {
                const auto value = x(i, j);
                if (!md::core::is_finite_value(value) || std::abs(value) > 1)
                    throw std::runtime_error("solve result out of range");
                if constexpr (!banded) {
                    const auto expected = kind == Case::dense
                                              ? 2 * (i == j) - 1
                                              : (i == j) - (i == (j + 1) % n);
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
                } else {
                    const auto r = (31 * i + 29 * j + 5 * i * j) % 13;
                    a(i, j) = i == j ? 6 * T(n) : r < 6 ? 3 : -3;
                    sum += a(i, j);
                }
            }
            for (std::size_t j = 0; j < k; ++j) {
                if constexpr (kind == Case::tridiagonal)
                    b(i, j) = i == j;
                else if constexpr (kind == Case::dense)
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
                             Target<Case::dense>, Target<Case::tridiagonal>>(
        argc, argv, std::move(settings));
}
