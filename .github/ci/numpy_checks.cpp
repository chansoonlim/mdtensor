// SPDX-License-Identifier: Apache-2.0
// Small C interface for the scheduled NumPy differential tests.
#include <array>
#include <cstddef>
#include <optional>

#include "mdtensor/math/divide.hpp"
#include "mdtensor/math/sum.hpp"

namespace md = mdtensor;

template <class T>
auto view(const T *data, const int *dims, const int *strides) {
    using V = md::mdspan<const T, md::dims<4>, md::core::stdex::layout_stride>;
    return V(data,
             typename V::mapping_type{
                 md::dims<4>{dims[0], dims[1], dims[2], dims[3]},
                 std::array{strides[0], strides[1], strides[2], strides[3]}});
}

extern "C" void sums(const float *data, const bool *mask, const int *layout,
                     int mode, float *out) {
    const auto x = view(data, layout, layout + 4);
    const auto w = view(mask, layout + 8, layout + 12);
    if (mode == 0) {
        out[0] = md::sum(x, std::nullopt, w);
        return;
    }
    const auto write = [&](auto axes) {
        const auto result = md::sum(x, axes, std::nullopt, std::nullopt, w);
        for (std::size_t i = 0; i < result.size(); ++i)
            out[i] = result(i);
    };
    if (mode == 1)
        write(md::axes<1, 2, 3>{});
    else
        write(md::axes<0, 2, 3>{});
}

template <class T>
void divide(const T *data, const T *divisors, int rows, int cols, T *out) {
    using Row = md::dims<1>;
    for (int i = 0; i < rows; ++i) {
        md::mdspan<const T, Row> x(data + i * cols, Row{cols});
        md::mdspan<T, Row> y(out + i * cols, Row{cols});
        (void)md::divide(x, divisors[i], y);
    }
}

extern "C" void ratios32(const float *x, const float *d, int n, int k,
                         float *y) {
    divide(x, d, n, k, y);
}
extern "C" void ratios64(const double *x, const double *d, int n, int k,
                         double *y) {
    divide(x, d, n, k, y);
}
