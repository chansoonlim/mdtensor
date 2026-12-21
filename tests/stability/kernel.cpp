// SPDX-License-Identifier: Apache-2.0
// Only this translation unit sees the library or relaxed arithmetic.
#include "kernel.hpp"

#include "mdtensor/linalg/inv.hpp"
#include "mdtensor/linalg/solve.hpp"

namespace md = mdtensor;

template <Variant V> constexpr auto policy = md::exec::default_policy;
template <> constexpr auto policy<Variant::accurate> = md::exec::accurate;
template <> constexpr auto policy<Variant::fast> = md::exec::fast;
template <> constexpr auto policy<Variant::balanced> = md::exec::balanced;

template <std::size_t N, Variant V>
bool solve_system(const std::array<std::array<double, N>, N> &a,
                  const std::array<double, N> &b, std::array<double, N> &out) {
    md::tensor<double, md::extents<std::size_t, N, N>> matrix{};
    md::tensor<double, md::extents<std::size_t, N>> rhs{};
    for (unsigned i = 0; i < N; ++i) {
        rhs(i) = b[i];
        for (unsigned j = 0; j < N; ++j)
            matrix(i, j) = a[i][j];
    }
    auto [x, ok] = [&] {
        if constexpr (V == Variant::ordinary)
            return md::linalg::solve(matrix, rhs);
        else
            return md::linalg::solve(policy<V>, matrix, rhs);
    }();
    if (ok)
        for (unsigned i = 0; i < N; ++i)
            out[i] = x(i);
    return ok;
}

template bool solve_system<3>(const Mat3 &, const Vec3 &, Vec3 &);
template bool solve_system<3, Variant::fast>(const Mat3 &, const Vec3 &,
                                             Vec3 &);
template bool solve_system<3, Variant::balanced>(const Mat3 &, const Vec3 &,
                                                 Vec3 &);
template bool solve_system<3, Variant::accurate>(const Mat3 &, const Vec3 &,
                                                 Vec3 &);
using Vec4 = std::array<double, 4>;
template bool solve_system<4>(const std::array<Vec4, 4> &, const Vec4 &,
                              Vec4 &);

template <std::size_t N, Variant V>
bool inverse_system(const std::array<std::array<double, N>, N> &a,
                    std::array<std::array<double, N>, N> &out) {
    md::tensor<double, md::extents<std::size_t, N, N>> matrix{};
    for (unsigned i = 0; i < N; ++i)
        for (unsigned j = 0; j < N; ++j)
            matrix(i, j) = a[i][j];
    auto [x, ok] = [&] {
        if constexpr (V == Variant::ordinary)
            return md::linalg::inv(matrix);
        else
            return md::linalg::inv(policy<V>, matrix);
    }();
    if (ok)
        for (unsigned i = 0; i < N; ++i)
            for (unsigned j = 0; j < N; ++j)
                out[i][j] = x(i, j);
    return ok;
}

template bool inverse_system<3>(const Mat3 &, Mat3 &);
template bool inverse_system<3, Variant::fast>(const Mat3 &, Mat3 &);
template bool inverse_system<3, Variant::balanced>(const Mat3 &, Mat3 &);
template bool inverse_system<3, Variant::accurate>(const Mat3 &, Mat3 &);
using Mat4 = std::array<Vec4, 4>;
template bool inverse_system<4>(const Mat4 &, Mat4 &);
