/**
 * @file
 * @brief Packed comparison benchmarks with an independent scalar reference.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <functional>
#include <limits>

#include "benchmarking.hpp"

namespace benchmarking {

template <class Operation, bool Tiny> struct Comparison {
    static constexpr auto dispatch = Dispatch::elementwise;
    static constexpr auto suffix = Tiny ? "/tiny" : "";

    template <typename T, md::Backend> static consteval bool supports() {
        return !Tiny || ((std::same_as<T, float> || std::same_as<T, double>) &&
                         md::core::detail::binary_float<T>);
    }

    template <typename T, auto policy>
    static void run(benchmark::State &state) {
        const auto n = static_cast<std::size_t>(state.range(0));
        const auto make_input = [=](int seed) {
            if constexpr (Tiny)
                return md::empty<T>(n);
            else
                return input<T>(n, seed);
        };
        auto a = make_input(1);
        auto b = make_input(2);
        auto out = md::empty<bool>(n);

        // Do not derive the expected ordering by comparing the stored
        // subnormals. DAZ could erase the very difference being checked.
        const auto sample = [](std::size_t i) {
            constexpr T d = std::numeric_limits<T>::denorm_min();
            struct Pair {
                T a, b;
                int order;
            };
            static constexpr std::array<Pair, 8> pairs{{
                {-d, 0, -1},
                {d, 0, 1},
                {-T{0}, T{0}, 0},
                {d, d, 0},
                {d, -d, 1},
                {-d, d, -1},
                {-d, -d, 0},
                {0, d, -1},
            }};
            return pairs[i % pairs.size()];
        };
        if constexpr (Tiny) {
            for (std::size_t i = 0; i < n; ++i) {
                const auto p = sample(i);
                a(i) = p.a;
                b(i) = p.b;
            }
        }

        Operation::template apply<policy>(a, b, out);
        for (std::size_t i = 0; i < n; ++i) {
            const bool expected = [&] {
                if constexpr (Tiny)
                    return Operation::reference(sample(i).order, 0);
                else
                    return Operation::reference(a(i), b(i));
            }();
            if (out(i) != expected)
                throw std::runtime_error("comparison mismatch at index " +
                                         std::to_string(i));
        }

        benchmark::ClobberMemory();
        for (auto _ : state) {
            Operation::template apply<policy>(a, b, out);
            benchmark::ClobberMemory();
        }
    }
};

} // namespace benchmarking
