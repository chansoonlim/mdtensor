/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace detail {

// A small leading minor can corrupt every later column. Recompute the
// selected triangle in two-component arithmetic, including on platforms
// where long double is binary64. Rounding barriers preserve the residuals
// of TwoSum and Dekker's product under contraction and reassociation.
template <class T>
struct cholesky_pair {
    T hi = 0, lo = 0;
    // A zero low part alone cannot certify an earlier rounded operation.
    // Keep the proof local to the operands so disjoint blocks stay independent.
    bool exact = true;

    static constexpr T rounded(T x) {
        if (std::is_constant_evaluated()) {
            return x;
        }
        const volatile T y = x;
        return y;
    }

    static constexpr cholesky_pair sum(T a, T b) {
        const T s = rounded(a + b), v = rounded(s - a);
        const T e = rounded(rounded(a - rounded(s - v)) + rounded(b - v));
        return {s, e, e == 0};
    }

    friend constexpr cholesky_pair operator-(cholesky_pair a, cholesky_pair b) {
        if (b.exact && b.hi == 0) {
            return a;
        }
        const auto d = sum(a.hi, -b.hi);
        auto result = sum(d.hi, d.lo + (a.lo - b.lo));
        result.exact = a.exact && b.exact && d.exact;
        return result;
    }

    friend constexpr cholesky_pair operator*(cholesky_pair a, cholesky_pair b) {
        if ((a.exact && a.hi == 0) || (b.exact && b.hi == 0)) {
            return {};
        }
        const auto high = [](T x) {
            constexpr int bits = (std::numeric_limits<T>::digits + 1) / 2;
            constexpr T splitter = (std::uint64_t{1} << bits) + 1;
            const T c = rounded(splitter * x);
            return rounded(c - rounded(c - x));
        };
        const T ah = high(a.hi), al = rounded(a.hi - ah);
        const T bh = high(b.hi), bl = rounded(b.hi - bh);
        const T p = rounded(a.hi * b.hi);
        T e = rounded(rounded(ah * bh) - p);
        e = rounded(e + rounded(ah * bl));
        e = rounded(e + rounded(al * bh));
        e = rounded(e + rounded(al * bl));
        auto result = sum(p, e + (a.hi * b.lo + a.lo * b.hi));
        // Near underflow a product residual can itself round to zero.
        constexpr T eps = std::numeric_limits<T>::epsilon();
        constexpr T safe = std::numeric_limits<T>::min() / (eps * eps);
        result.exact = a.exact && b.exact && e == 0 && magnitude(p) >= safe;
        return result;
    }

    friend constexpr cholesky_pair operator/(cholesky_pair a, cholesky_pair b) {
        if (a.exact && a.hi == 0) {
            return {};
        }
        const T q = rounded(a.hi / b.hi);
        const auto rem = a - b * cholesky_pair{q};
        auto result = sum(q, rem.hi / b.hi);
        result.exact = rem.exact && rem.hi == 0;
        return result;
    }
};

constexpr std::size_t cholesky_offset(std::size_t i) {
    return i % 2 ? i * (i / 2 + 1) : (i / 2) * (i + 1);
}

template <class T, class Matrix>
constexpr auto cholesky_storage(const Matrix &src) {
    constexpr auto dim = Matrix::static_extent(0);
    constexpr auto count = dim == core::dyn ? core::dyn : cholesky_offset(dim);
    return core::make_tensor<T>(
        core::extents<std::size_t, count>{cholesky_offset(src.extent(0))});
}

template <class calc_t, class T, class Matrix>
constexpr bool cholesky_retry(const Matrix &src, const auto &dst,
                              const auto &entry) {
    using pair = cholesky_pair<T>;
    using index_t = typename Matrix::index_type;
    const auto n = src.extent(0);
    auto tmp = cholesky_storage<pair>(src);
    const auto rows = core::slice_extents_from_left<1>(src.extents());
    auto scale = core::make_tensor<T>(rows);
    auto z = core::make_tensor<T>(rows);
    const auto ld = [&](index_t i, index_t j) -> pair & {
        return tmp(cholesky_offset(i) + j);
    };

    // Equilibrate by exact powers of two before splitting products.
    // Normalized diagonals are in [1,4), even for very different scales.
    for (index_t i = 0; i < n; ++i) {
        T d = static_cast<calc_t>(entry(src, i, i));
        if (!(d > 0 && core::is_finite_value(d))) {
            return false;
        }
        scale(i) = 1;
        while (d >= 4) {
            d *= T{0.25};
            scale(i) *= 2;
        }
        while (d < 1) {
            d *= 4;
            scale(i) *= T{0.5};
        }
        // Unit lower L and diagonal D avoid rounding a square root
        // before the sign of the final Schur complement is known.
        for (index_t j = 0; j <= i; ++j) {
            const T a = static_cast<calc_t>(entry(src, i, j));
            // Combine opposite powers before division to avoid a transient
            // underflow. Two tiny scales can have an unrepresentable product.
            const T x = scale(i) < 1 && scale(j) < 1
                            ? a / scale(i) / scale(j)
                            : a / pair::rounded(scale(i) * scale(j));
            const bool normal = magnitude(x) >= std::numeric_limits<T>::min();
            pair r{x, 0, a == 0 || normal};
            for (index_t k = 0; k < j; ++k) {
                r = r - ld(i, k) * ld(j, k) * ld(k, k);
            }
            if (i != j) {
                ld(i, j) = r / ld(j, j);
                continue;
            }
            if (!(r.hi > 0 && core::is_finite_value(r.hi))) {
                return false;
            }
            // Exact elimination has no rounding error to propagate, even
            // for a badly conditioned block with a large inverse factor.
            if (r.exact) {
                ld(i, i) = r;
                continue;
            }
            // Only columns in the triangular solve L^T z = e_i
            // contribute to the propagated second-order rounding error.
            constexpr T eps = std::numeric_limits<T>::epsilon();
            z(i) = 1;
            T bound = 1;
            std::size_t connected = 1;
            for (index_t end = i; end > 0; --end) {
                const index_t k = end - 1;
                T v = 0;
                for (index_t row = k + 1; row <= i; ++row) {
                    v -= z(row) * ld(row, k).hi;
                }
                z(k) = v;
                bound += v * v;
                connected += v != 0;
            }
            if (!(r.hi > 64 * eps * eps * connected * bound)) {
                return false;
            }
            ld(i, i) = r;
        }
    }
    for (index_t j = 0; j < n; ++j) {
        const T root = sqrt(ld(j, j).hi);
        entry(dst, j, j) = static_cast<calc_t>(root * scale(j));
        for (index_t i = j + 1; i < n; ++i) {
            const T value = ld(i, j).hi * root * scale(i);
            entry(dst, i, j) = static_cast<calc_t>(value);
            entry(dst, j, i) = 0;
        }
    }
    return true;
}

} // namespace detail

namespace ufunc {

template <bool upper, core::floating_c calc_t>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto src = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto dst = core::to_output_mdspan(std::forward<decltype(out)>(out));

    // Early rounding of a factor can reverse the sign of a later pivot,
    // even when that pivot is well outside its local rounding tolerance.
    constexpr bool widen = std::same_as<calc_t, float>;
    using work_t = std::conditional_t<widen, double, calc_t>;
    using output_t = typename decltype(dst)::value_type;
    using index_t = typename decltype(src)::index_type;
    const index_t n = src.extent(0);

    // Traverse either triangle as a lower factor.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    const auto factor = [&](const auto &work) {
#if defined(__clang__) && __clang_major__ >= 12
        // Keep reductions and divisions consistent for either triangle.
#pragma float_control(precise, on)
#endif
        for (index_t i = 0; i < n; ++i) {
            const work_t aii = static_cast<calc_t>(entry(src, i, i));
            if (!(aii > 0 && aii <= std::numeric_limits<calc_t>::max())) {
                return false;
            }
            work_t pivot = aii;
            if constexpr (widen) {
                // Store the unscaled columns L(:,k)*D(k) below D. In a
                // Schur update, subtract the products before dividing by
                // the pivot. In particular both products in every leading
                // 2x2 minor of float32 data are exact in double. Rounding
                // L(i,k) first can flip the sign of a later pivot.
                for (index_t j = 0; j < i; ++j) {
                    work(i, j) = static_cast<calc_t>(entry(src, i, j));
                }
                work(i, i) = aii;
                for (index_t k = 0; k < i; ++k) {
                    const work_t x = work(i, k);
                    if (x == 0) {
                        continue;
                    }
                    const work_t d = work(k, k);
                    const work_t inv = 1 / d;
                    for (index_t j = k + 1; j <= i; ++j) {
                        const work_t minor =
                            d * static_cast<work_t>(work(i, j)) -
                            x * static_cast<work_t>(work(j, k));
                        work(i, j) = minor * inv;
                    }
                }
                pivot = work(i, i);
            } else {
                // Direct Cholesky avoids products outside the exponent
                // range when no wider workspace is available.
                for (index_t j = 0; j <= i; ++j) {
                    work_t sum = 0;
                    for (index_t k = 0; k < j; ++k) {
                        sum += static_cast<work_t>(work(i, k)) *
                               static_cast<work_t>(work(j, k));
                    }
                    if (i != j) {
                        const work_t aij = static_cast<calc_t>(entry(src, i, j));
                        work(i, j) =
                            (aij - sum) / static_cast<work_t>(work(j, j));
                    } else {
                        pivot -= sum;
                    }
                }
            }

            // The fast estimate only decides whether to retry. Never
            // patch a diagonal while retaining inaccurate off-diagonals.
            constexpr auto eps = std::numeric_limits<work_t>::epsilon();
            if (!core::is_finite_value(pivot)) {
                return false;
            }
            const work_t tol = sqrt(2 * (i + 1) * eps);
            if (i != 0 && pivot <= tol * aii) {
                return detail::cholesky_retry<calc_t, work_t>(src, dst, entry);
            }

            // Estimate how earlier errors grow along the triangular solve.
            // Sum squared path weights (L_ik / L_ii)^2, where L denotes
            // the Cholesky factor. Local pivots alone miss long chains.
            // The opposite triangle is unused until the final zero fill.
            const work_t root = sqrt(pivot);
            const work_t inv_root = 1 / root;
            work_t growth = 1;
            for (index_t k = 0; k < i; ++k) {
                const work_t ratio = static_cast<work_t>(work(i, k)) * inv_root;
                work_t weight = ratio * ratio;
                if constexpr (widen) {
                    // The float32 path stores L_ik * sqrt(D_k).
                    weight /= static_cast<work_t>(work(k, k));
                }
                growth += weight * static_cast<work_t>(entry(dst, k, n - 1));
            }
            if (growth * tol >= 1) {
                return detail::cholesky_retry<calc_t, work_t>(src, dst, entry);
            }
            if (i + 1 < n) {
                entry(dst, i, n - 1) = static_cast<calc_t>(growth);
            }
            if constexpr (!widen) {
                work(i, i) = root;
            }
        }

        // Round only the final factor, even for a wider supplied output.
        for (index_t j = 0; j < n; ++j) {
            if constexpr (widen) {
                const auto scale = sqrt(static_cast<work_t>(work(j, j)));
                entry(dst, j, j) = static_cast<calc_t>(scale);
                for (index_t i = j + 1; i < n; ++i) {
                    const work_t value = static_cast<work_t>(work(i, j)) / scale;
                    entry(dst, i, j) = static_cast<calc_t>(value);
                }
            }
            for (index_t i = j + 1; i < n; ++i) {
                entry(dst, j, i) = 0;
            }
        }
        return true;
    };

    if constexpr (widen && std::same_as<output_t, float>) {
        // Only a narrow destination needs separate storage. Pack one
        // triangle and retain static allocation for known dimensions.
        auto tmp = detail::cholesky_storage<work_t>(src);
        return factor([&](index_t i, index_t j) -> work_t & {
            return tmp(detail::cholesky_offset(i) + j);
        });
    } else {
        return factor([&](index_t i, index_t j) -> output_t & {
            return entry(dst, i, j);
        });
    }
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_matrix_c<decltype(in)>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        core::batch<backend, core::alias_mode_v<out_t, mode>>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::cholesky_ufunc<upper_v, calc_t>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            core::detail::scratch_output{valid});
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

} // namespace mdtensor::linalg
