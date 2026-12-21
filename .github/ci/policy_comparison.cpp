// SPDX-License-Identifier: Apache-2.0
// Small fixed-size kernels for policy_comparison.py. Select the algorithm
// before timing. Each input and output occupies its own contiguous slice.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "mdtensor/linalg/linalg.hpp"
#include "mdtensor/math/sum.hpp"

namespace md = mdtensor;

template <class T, std::size_t... Shape>
using View = md::mdspan<T, md::extents<std::size_t, Shape...>>;

template <class T, std::size_t N>
double compare(auto policy, std::string_view operation, std::size_t count,
               const T *a, const T *b, T *out, std::uint8_t *ok) {
    const auto measure = [&](auto kernel) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        for (std::size_t i = 0; i < count; ++i)
            ok[i] = kernel(i);
        const auto elapsed = Clock::now() - start;
        // The driver reads each distinct output and flag after every call.
        return std::chrono::duration<double, std::nano>(elapsed).count() /
               count;
    };

    using Matrix = View<const T, N, N>;
    using Vector = View<const T, N>;
    const auto dest = [&](std::size_t i) {
        return md::noalias(View<T, N, N>(out + i * N * N));
    };
    if (operation == "solve")
        return measure([&](auto i) {
            return md::linalg::solve(policy, Matrix(a + i * N * N),
                                     Vector(b + i * N),
                                     md::noalias(View<T, N>(out + i * N)))
                .second;
        });
    if (operation == "inv")
        return measure([&](auto i) {
            return md::linalg::inv(policy, Matrix(a + i * N * N), dest(i))
                .second;
        });
    if (operation == "cholesky")
        return measure([&](auto i) {
            return md::linalg::cholesky(policy, Matrix(a + i * N * N), false,
                                        dest(i))
                .second;
        });
    if (operation == "matmul")
        return measure([&](auto i) {
            (void)md::matmul(policy, Matrix(a + i * N * N),
                             Matrix(b + i * N * N), dest(i));
            return true;
        });
    if (operation == "matvec")
        return measure([&](auto i) {
            (void)md::matvec(policy, Matrix(a + i * N * N), Vector(b + i * N),
                             md::noalias(View<T, N>(out + i * N)));
            return true;
        });
    if (operation == "vecmat")
        return measure([&](auto i) {
            (void)md::vecmat(policy, Vector(a + i * N), Matrix(b + i * N * N),
                             md::noalias(View<T, N>(out + i * N)));
            return true;
        });
    if (operation == "dot")
        return measure([&](auto i) {
            out[i] = md::dot(policy, Vector(a + i * N), Vector(b + i * N));
            return true;
        });
    if (operation == "norm")
        return measure([&](auto i) {
            out[i] = md::linalg::norm(policy, Vector(a + i * N));
            return true;
        });
    if (operation == "sum")
        return measure([&](auto i) {
            // Cross the 128-, 256- and 1024-term leaf sizes.
            out[i] = md::sum(policy, View<const T, 1025>(a + i * 1025));
            return true;
        });
    return -1;
}

extern "C" double run_policy(int bits, int order, const char *policy_name,
                             const char *operation, std::size_t count,
                             const void *a, const void *b, void *out,
                             std::uint8_t *ok) noexcept {
    const std::string_view mode{policy_name};
    const auto run = [&]<class T, std::size_t N>() {
        const auto invoke = [&](auto policy) {
            return compare<T, N>(
                policy, operation, count, static_cast<const T *>(a),
                static_cast<const T *>(b), static_cast<T *>(out), ok);
        };
        if (mode == "fast")
            return invoke(md::exec::fast);
        if (mode == "balanced")
            return invoke(md::exec::balanced);
        if (mode == "accurate")
            return invoke(md::exec::accurate);
        return -1.;
    };
    try {
        if (order == 6 && bits == 32)
            return run.operator()<float, 6>();
        if (order == 7 && bits == 32)
            return run.operator()<float, 7>();
        if (order == 6 && bits == 64)
            return run.operator()<double, 6>();
        if (order == 7 && bits == 64)
            return run.operator()<double, 7>();
    } catch (...) {
        // An unexpected exception must fail the driver, not count as a
        // legitimate numerical rejection or unwind across the C boundary.
    }
    return -1;
}
