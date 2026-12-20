/**
 * @file
 * @brief Serial and OpenMP pointer loops for the add benchmark.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "benchmarks/common/benchmarking.hpp"

namespace raw_add {

template <typename T> constexpr T sum(T a, T b) {
    if constexpr (std::is_same_v<T, bool>) {
        return a || b;
    } else if constexpr (std::is_integral_v<T>) {
        // Use modular addition even when the two full-range draws overflow T.
        using U = std::make_unsigned_t<decltype(a + b)>;
        return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
    } else {
        return a + b;
    }
}

template <typename T> void measure(benchmark::State &state, auto add) {
    const auto len = static_cast<std::size_t>(state.range(0));
    // Match math/add's seeds and contiguous layout, including unpacked bools.
    const auto a = benchmarking::input<T>(len);
    const auto b = benchmarking::input<T>(len, 2);
    auto out = md::empty<T>(len);

    benchmark::ClobberMemory();
    for (auto _ : state) {
        add(a.data(), b.data(), out.data(), len);
        benchmark::ClobberMemory();
    }

    for (std::size_t i = 0; i < len; ++i) {
        if (out(i) != md::add(a(i), b(i))) {
            throw std::runtime_error("raw add disagrees at index " +
                                     std::to_string(i));
        }
    }
}

} // namespace raw_add
