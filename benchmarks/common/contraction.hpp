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
template <typename T> auto contraction_input(const auto &shape, unsigned seed) {
    if constexpr (std::is_floating_point_v<T>) {
        auto values = input<T>(shape, seed);
        for (auto &x : values.container())
            x = 2 * x - 1;
        return values;
    } else {
        return md::ones<T>(shape);
    }
}

// Independent reference for the bounded, signed random operands above.
// Accumulate a correction outside the timed loop. In particular the
// reference need not use the same reduction tree as the measured kernel.
struct contraction_reference {
    long double sum{}, correction{}, scale{}, squares{};

    void add(long double term) {
        const auto next = sum + term;
        correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term
                                                      : (term - next) + sum;
        sum = next;
        scale += std::abs(term);
        squares += term * term;
    }

    // A quality threshold for these seeded workloads, not a worst-case
    // forward error bound. Allow a random walk in rounding error over
    // the reduction depth, using the product L2 norm near cancellation.
    template <md::Accuracy A, std::floating_point T>
    long double checked_error(T actual, std::size_t k) const {
        using Acc = std::conditional_t<
            std::same_as<T, float> && A != md::Accuracy::FAST, double, T>;
        const long double expected = sum + correction;
        const auto signal = std::abs(expected);
        const auto noise = 4 * std::numeric_limits<long double>::epsilon() * scale;
        // The ordinary FAST and BALANCED kernels fold four partial sums.
        // Use the full length for the ordered or checked reductions.
        constexpr bool lanes = A != md::Accuracy::ACCURATE &&
                               !std::same_as<T, long double>;
        const auto depth = lanes ? (k / 4 + (k % 4 != 0) + 2) : k;
        const auto work = 8 * std::numeric_limits<Acc>::epsilon() *
                          std::sqrt(static_cast<long double>(depth)) *
                          std::max(signal, std::sqrt(squares));
        const auto storage = std::numeric_limits<T>::epsilon() * signal;
        const auto error = std::abs(actual - expected);
        // When the reference resolves the sign, zero and sign reversal
        // cannot pass, even on a very long or nearly cancelling input.
        if (!std::isfinite(error) || !std::isfinite(work) ||
            !(error <= noise + work + storage) ||
            (signal > noise && error >= signal))
            throw std::runtime_error("contraction mismatch");
        return scale ? error / scale : 0;
    }
};

// Row-major (m,k) @ (k,n). The matrix benchmark flattens its batches into m
// because they all share the same right operand. Bound the reference work
// on large matrices by checking up to 33 rows, including both ends. Always
// check every entry for dot and matrix-vector products.
template <md::Accuracy A, typename T>
void check_contraction(benchmark::State &state, std::size_t m, std::size_t k,
                       std::size_t n, const T *a, const T *b, const T *c) {
    if constexpr (std::is_floating_point_v<T>) {
        long double worst = 0;
        const auto step = n == 1 || m <= 32 ? 1 : 1 + (m - 1) / 32;
        std::size_t checked = 0;
        for (std::size_t row = 0; row < m; ++row) {
            if (row % step && row + 1 != m)
                continue;
            checked += n;
            for (std::size_t j = 0; j < n; ++j) {
                contraction_reference reference;
                for (std::size_t p = 0; p < k; ++p)
                    reference.add(static_cast<long double>(a[row * k + p]) *
                                  b[p * n + j]);
                worst = std::max(
                    worst, reference.checked_error<A>(c[row * n + j], k));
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
