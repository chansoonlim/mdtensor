/**
 * @file
 * @brief Independent numerical checks for small, well-conditioned systems.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace reference {

template <std::size_t N> using Vector = std::array<double, N>;
template <std::size_t N> using Matrix = std::array<Vector<N>, N>;

struct Errors {
    long double forward = 0;
    long double backward = 0;

    bool within(long double tolerance) const {
        return forward <= tolerance && backward <= tolerance;
    }
};

constexpr auto infinity = std::numeric_limits<long double>::infinity();

inline long double relative(long double error, long double scale) {
    if (!std::isfinite(error) || !std::isfinite(scale))
        return infinity;
    if (scale == 0)
        return error == 0 ? 0 : infinity;
    return std::abs(error) / scale;
}

// A*x = b is the exact, unscaled fixture. The operation used b*2^k.
// Undo the scale before evaluating the residual, including for a solution
// close to the smallest normal. Reject nonfinite values before taking maxima.
template <std::size_t N>
Errors solve(const Matrix<N> &a, const Vector<N> &b, const Vector<N> &x,
             const Vector<N> &actual, int k) {
    Errors result;
    std::array<long double, N> y{};
    for (std::size_t i = 0; i < N; ++i) {
        y[i] = std::ldexp(static_cast<long double>(actual[i]), -k);
        result.forward = std::max(
            result.forward, relative(y[i] - x[i], std::abs(x[i])));
    }
    for (std::size_t i = 0; i < N; ++i) {
        long double residual = b[i], scale = std::abs(b[i]);
        for (std::size_t j = 0; j < N; ++j) {
            const auto term = a[i][j] * y[j];
            residual -= term;
            scale += std::abs(term);
        }
        result.backward = std::max(result.backward, relative(residual, scale));
    }
    return result;
}

// Both products must reconstruct I after inverting A*2^k. Use absolute
// error here because the off-diagonal targets are exactly zero.
template <std::size_t N>
long double inverse(const Matrix<N> &a, const Matrix<N> &actual, int k) {
    const auto scaled = [&](std::size_t i, std::size_t j) {
        return std::ldexp(static_cast<long double>(actual[i][j]), k);
    };
    long double worst = 0;
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            long double left = i == j, right = left;
            for (std::size_t h = 0; h < N; ++h) {
                left -= a[i][h] * scaled(h, j);
                right -= scaled(i, h) * a[h][j];
            }
            if (!std::isfinite(left) || !std::isfinite(right))
                return infinity;
            worst = std::max({worst, std::abs(left), std::abs(right)});
        }
    }
    return worst;
}

} // namespace reference
