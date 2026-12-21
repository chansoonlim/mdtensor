// SPDX-License-Identifier: Apache-2.0
// Only this translation unit sees the library or relaxed arithmetic.
#include "kernel.hpp"

#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"

namespace md = mdtensor;

template <std::size_t N>
bool solve_system(const std::array<std::array<double, N>, N> &a,
                  const std::array<double, N> &b, std::array<double, N> &out) {
    md::tensor<double, md::extents<std::size_t, N, N>> matrix{};
    md::tensor<double, md::extents<std::size_t, N>> rhs{};
    for (unsigned i = 0; i < N; ++i) {
        rhs(i) = b[i];
        for (unsigned j = 0; j < N; ++j)
            matrix(i, j) = a[i][j];
    }
    auto [x, ok] = md::linalg::solve(matrix, rhs);
    if (ok)
        for (unsigned i = 0; i < N; ++i)
            out[i] = x(i);
    return ok;
}

template bool solve_system<3>(const Mat3 &, const Vec3 &, Vec3 &);
using Vec4 = std::array<double, 4>;
template bool solve_system<4>(const std::array<Vec4, 4> &, const Vec4 &, Vec4 &);

bool inverse3(const Mat3 &a, Mat3 &out) {
    md::tensor<double, md::extents<std::size_t, 3, 3>> matrix{};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            matrix(i, j) = a[i][j];
    auto [x, ok] = md::linalg::inv(matrix);
    if (ok)
        for (unsigned i = 0; i < 3; ++i)
            for (unsigned j = 0; j < 3; ++j)
                out[i][j] = x(i, j);
    return ok;
}
