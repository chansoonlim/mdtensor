// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "benchmarking.hpp"

namespace benchmarking {

// Mixed signs and fractional products exercise rounding even at small sizes.
// Keep the original integer workload to check modular arithmetic exactly.
template <typename T>
auto contraction_input(const auto &shape, unsigned seed) {
    if constexpr (std::is_floating_point_v<T>) {
        auto values = input<T>(shape, seed);
        for (auto &x : values.container())
            x = 2 * x - 1;
        return values;
    } else {
        return md::ones<T>(shape);
    }
}

// Row-major (m,k) @ (k,n). The matrix benchmark flattens its batches into m
// because they all share the same right operand. Bound the reference work
// on large matrices by checking up to 33 rows, including both ends. Always
// check every entry for dot and matrix-vector products.
template <typename T>
void check_contraction(benchmark::State &state, std::size_t m, std::size_t k,
                       std::size_t n, const T *a, const T *b, const T *c) {
    if constexpr (std::is_floating_point_v<T>) {
        long double worst = 0;
        const auto tolerance = 4.L * k * std::numeric_limits<T>::epsilon();
        const auto step = n == 1 || m <= 32 ? 1 : 1 + (m - 1) / 32;
        std::size_t checked = 0;
        for (std::size_t row = 0; row < m; ++row) {
            if (row % step && row + 1 != m)
                continue;
            checked += n;
            for (std::size_t j = 0; j < n; ++j) {
                long double sum = 0, scale = 0;
                for (std::size_t p = 0; p < k; ++p) {
                    const auto term = static_cast<long double>(a[row * k + p]) *
                                      b[p * n + j];
                    sum += term;
                    scale += std::abs(term);
                }
                const auto error = std::abs(c[row * n + j] - sum);
                if (!(error <= tolerance * scale))
                    throw std::runtime_error("contraction mismatch");
                if (scale)
                    worst = std::max(worst, error / scale);
            }
        }
        state.counters["checked_outputs"] = static_cast<double>(checked);
        state.counters["scaled_max_error"] = static_cast<double>(worst);
    } else {
        for (std::size_t i = 0; i < m * n; ++i)
            if (c[i] != static_cast<T>(k))
                throw std::runtime_error("integer contraction mismatch");
    }
}

} // namespace benchmarking
