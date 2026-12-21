// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>;

// Keep the strict reference driver independent of the library headers.
enum class Variant { ordinary, fast, balanced, accurate };

template <std::size_t N, Variant V = Variant::ordinary>
bool solve_system(const std::array<std::array<double, N>, N> &a,
                  const std::array<double, N> &b, std::array<double, N> &out);

template <std::size_t N, Variant V = Variant::ordinary>
bool inverse_system(const std::array<std::array<double, N>, N> &a,
                    std::array<std::array<double, N>, N> &out);
