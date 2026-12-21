// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>;

template <std::size_t N>
bool solve_system(const std::array<std::array<double, N>, N> &a,
                  const std::array<double, N> &b, std::array<double, N> &out);

bool inverse3(const Mat3 &a, Mat3 &out);
