/**
 * @file
 * @brief Shared product accumulation for vector and matrix contractions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../../core/base/checked_cast.hpp"
#include "../../math/add.hpp"
#include "../../math/multiply.hpp"

namespace mdtensor::linalg::detail {

enum class product_kind { dot, matmul, matvec, vecmat };

template <typename T>
using product_extents_t =
    typename decltype(core::to_mdspan(std::declval<T>()))::extents_type;

template <typename Out, typename Shape>
concept product_output_shape_c =
    core::nullopt_t_c<Out> ||
    (!core::is_always_different_extents<product_extents_t<Out>, Shape>());

// Reject only statically impossible shapes here. Dynamic dimensions are
// still checked against the actual operands before resolving the output.
template <product_kind Kind, typename A, typename B, typename Out>
[[nodiscard]] consteval bool product_shapes_match() {
    constexpr auto ra = A::rank();
    constexpr auto rb = B::rank();
    constexpr bool dot = Kind == product_kind::dot;
    if constexpr (ra == 0 || rb == 0) {
        // A scalar dot multiplies every element of the other operand.
        using shape = std::conditional_t<ra == 0, B, A>;
        return dot && product_output_shape_c<Out, shape>;
    } else if constexpr ((Kind == product_kind::matvec && ra < 2) ||
                         (Kind == product_kind::vecmat && rb < 2)) {
        return false;
    } else {
        // matvec and vecmat allow batches of vectors. matmul interprets
        // only rank-one arguments as vectors.
        constexpr std::size_t left =
            (Kind == product_kind::vecmat || ra == 1) ? 1 : 2;
        constexpr std::size_t right =
            (Kind == product_kind::matvec || rb == 1) ? 1 : 2;
        using x = core::slice_extents_from_right_t<1, A>;
        using y = core::slice_extents_type_t<rb - right, 1, B>;
        using batch_a = core::slice_extents_from_left_t<ra - left, A>;
        using batch_b = core::slice_extents_from_left_t<rb - right, B>;
        using cols = core::slice_extents_from_right_t<right - 1, B>;

        if constexpr (core::is_always_different_extents<x, y>()) {
            return false;
        } else if constexpr (
            !dot && core::always_cannot_broadcast_extents<batch_a, batch_b>()) {
            return false;
        } else if constexpr (core::nullopt_t_c<Out>) {
            return true;
        } else if constexpr (dot) {
            // Dot concatenates batch axes instead of broadcasting them.
            using rows = core::slice_extents_from_left_t<ra - 1, A>;
            using shape =
                decltype(core::compose_extents(rows{}, batch_b{}, cols{}));
            return product_output_shape_c<Out, shape>;
        } else {
            using batch =
                decltype(core::broadcast_extents(batch_a{}, batch_b{}));
            using rows = core::slice_extents_type_t<ra - left, left - 1, A>;
            using shape =
                decltype(core::compose_extents(batch{}, rows{}, cols{}));
            return product_output_shape_c<Out, shape>;
        }
    }
}

// Only dot accepts explicit operand truncation. Even a vector-vector
// matmul must satisfy multiply's same_kind rule before dispatch to dot.
template <product_kind Kind, typename D, typename A, typename B, typename Out>
concept product_inputs_c =
    core::ufunc_dtype_c<D> && core::arithmetic_tensor_c<A> &&
    core::arithmetic_tensor_c<B> &&
    (Kind == product_kind::dot || core::ufunc_inputs_c<D, A, B>) &&
    core::ufunc_output_c<Out, core::calc_type_t<D, A, B>> &&
    product_shapes_match<Kind, product_extents_t<A>, product_extents_t<B>, Out>();

// Revisit nonfinite binary64 sums and severe cancellation. Rescaling
// can discard small terms between products as large as DBL_MAX^2.
// Sum integer significands in units of 2^-2148, even if long double has
// the same exponent range. Only this exceptional path needs the scratch.
template <class T>
inline constexpr bool binary64_product =
    std::numeric_limits<T>::is_iec559 && sizeof(T) == 8 &&
    std::numeric_limits<T>::digits == 53;

template <class T, class Index>
constexpr T retry_product(Index n, const auto &x, const auto &y, T original) {
    using word = std::uint64_t;
    constexpr word hidden = word{1} << 52;
    constexpr std::int64_t base = 1 << 16;
    // Each finite operand occupies at most 2098 bits in units of 2^-1074.
    constexpr int count =
        (2 * 2098 + std::numeric_limits<std::size_t>::digits + 15) / 16;
    std::array<std::int64_t, count> digits{};
    // Restrict normalization to touched words. In particular, a tiny
    // residual of normal operands rarely spans the whole exponent range.
    int bottom = count, top = -1;
    for (Index i = 0; i < n; ++i) {
        const T a = static_cast<T>(x(i)), b = static_cast<T>(y(i));
        if (!core::is_finite_value(a) || !core::is_finite_value(b)) {
            return original; // Preserve the native NaN and infinity rules.
        }
        const word u = std::bit_cast<word>(a), v = std::bit_cast<word>(b);
        if (!(u << 1) || !(v << 1)) continue;
        const int ea = (u >> 52) & 2047, eb = (v >> 52) & 2047;
        const word ma = (u & (hidden - 1)) | (ea ? hidden : 0);
        const word mb = (v & (hidden - 1)) | (eb ? hidden : 0);
        const int offset = (ea ? ea - 1 : 0) + (eb ? eb - 1 : 0);
        const auto scale = ((u ^ v) >> 63 ? -1LL : 1LL) * (1 << (offset % 16));
        const int start = offset / 16;
        if (start < bottom) bottom = start;
        // Four 16-bit chunks suffice for each 53-bit significand. Carry
        // after each product so even long contractions fit signed 64 bits.
        for (int j = 0; j < 4; ++j) {
            const std::int64_t left = (ma >> (16 * j)) & (base - 1);
            for (int k = 0; k < 4; ++k) {
                const std::int64_t right = (mb >> (16 * k)) & (base - 1);
                digits[start + j + k] += left * right * scale;
            }
        }
        for (int j = start; j + 1 < count; ++j) {
            const auto carry = digits[j] / base;
            digits[j] %= base;
            digits[j + 1] += carry;
            if (j >= start + 6 && !carry) {
                if (j > top) top = j;
                break;
            }
            if (j == count - 2) top = count - 1;
        }
    }

    // The most significant nonzero digit fixes the sign. Borrow once
    // across the signed digits to recover the unsigned magnitude.
    while (top >= bottom && !digits[top]) --top;
    if (top < bottom) return T{0};
    const bool negative = digits[top] < 0;
    std::int64_t borrow = 0;
    for (int j = bottom; j <= top; ++j) {
        const auto d = (negative ? -digits[j] : digits[j]) + borrow;
        digits[j] = d & (base - 1);
        borrow = d >> 16;
    }
    while (!digits[top]) --top;
    const int high = top * 16 + std::bit_width(unsigned(digits[top])) - 1;
    const int low = high > 1074 + 52 ? high - 52 : 1074;
    if (low - 1074 >= 2046) {
        constexpr T inf = std::numeric_limits<T>::infinity();
        return negative ? -inf : inf;
    }
    // Round once to nearest, ties to even, including subnormals. The
    // implicit leading bit supplies one unit of the biased exponent.
    const auto bit = [&](int i) { return (digits[i / 16] >> (i % 16)) & 1; };
    word bits = 0;
    for (int j = top; j >= low / 16; --j) {
        const int skip = j == low / 16 ? low % 16 : 0;
        bits = (bits << (16 - skip)) | (digits[j] >> skip);
    }
    if (bit(low - 1)) {
        bool up = bits & 1;
        for (int i = low - 2; i >= bottom * 16 && !up; --i) up = bit(i);
        bits += up;
    }
    bits += word(low - 1074) << 52;
    return std::bit_cast<T>(bits | (word(negative) << 63));
}

// Float products and partial sums can overflow even when the final value
// is representable. Widen only after converting each operand to the requested
// dtype, and round back to that dtype even when out has wider storage.
template <core::arithmetic_c T> class product_accumulator {
    using wide_t = std::conditional_t<std::is_same_v<T, float>, double, T>;
    wide_t sum_{};
    double absolute_sum_{};

  public:
    constexpr void add(const auto &x, const auto &y) {
        if constexpr (core::integral_c<T>) {
            // Preserve modular arithmetic and Boolean AND/OR.
            T term{};
            // Convert noncopyable accessor references before the scalar
            // kernel. Integer dot has already checked floating operands.
            mdtensor::ufunc::multiply_ufunc<T>(static_cast<T>(x),
                                               static_cast<T>(y), term,
                                               std::nullopt);
            mdtensor::ufunc::add_ufunc<T>(sum_, term, sum_, std::nullopt);
        } else {
            const wide_t a = static_cast<T>(x);
            const wide_t b = static_cast<T>(y);
            const wide_t term = a * b;
            sum_ += term;
            if constexpr (std::same_as<T, float>) {
                // A binary32 product is exact in binary64. Even the sum
                // of the magnitudes fits for any addressable input.
                absolute_sum_ += term < 0 ? -term : term;
            }
        }
    }

    template <class Index>
    [[nodiscard]] constexpr T value(Index n, const auto &x, const auto &y) const {
        if constexpr (std::same_as<T, float> && binary64_product<double>) {
            const auto mag = sum_ < 0 ? -sum_ : sum_;
            if (absolute_sum_ != 0 && mag <= 0x1p-26 * absolute_sum_ &&
                core::is_finite_value(sum_)) [[unlikely]] {
                // Replay with the same operand conversions, including
                // explicit dot<float> on higher-precision inputs.
                return static_cast<T>(retry_product<double>(
                    n, [&](Index i) { return static_cast<T>(x(i)); },
                    [&](Index i) { return static_cast<T>(y(i)); }, sum_));
            }
        }
        return static_cast<T>(sum_);
    }
};

// C++20 constant expressions must detect overflow before the operation.
// Only the high end of the exponent range needs the exact boundary check.
template <class T>
constexpr bool product_overflow(T a, T b, T sum) {
    constexpr T max = std::numeric_limits<T>::max();
    const auto abs = [](T v) { return v < 0 ? -v : v; };
    return (abs(a) > 1 && abs(b) > max / abs(a)) ||
           abs((a * 0.5) * b) > max * 0.5 ||
           abs(sum * 0.5 + (a * b) * 0.5) > max * 0.5;
}

template <class T, class Index>
constexpr T contract(Index n, const auto &x, const auto &y) {
    if constexpr (binary64_product<T>) {
        // A fused update can conceal a product overflow. Round each
        // product first so the final finite check catches cancellation.
        // Clang -ffp-contract=fast overrides a lexical contract(off).
#if defined(__clang__) && __clang_major__ >= 12 && \
    (defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__FP_FAST_FMA) || \
     defined(__FAST_MATH__))
#pragma clang fp exceptions(strict)
#endif
        T sum{};
        const auto add = [&](Index i) -> T {
            const T a = static_cast<T>(x(i)), b = static_cast<T>(y(i));
            // Below these bounds |a*b| and |sum| are each below 2^1022.
            if (std::is_constant_evaluated() &&
                (a >= 0x1p511 || a <= -0x1p511 || b >= 0x1p511 ||
                 b <= -0x1p511 || sum >= 0x1p1022 || sum <= -0x1p1022) &&
                core::is_finite_value(a) && core::is_finite_value(b)) {
                if (!core::is_finite_value(sum)) return sum;
                if (product_overflow(a, b, sum)) {
                    constexpr T inf = std::numeric_limits<T>::infinity();
                    sum = (a < 0) != (b < 0) ? -inf : inf;
                    return sum;
                }
            }
#if defined(REAL_GCC) && REAL_GCC >= 12
            const T term = __builtin_assoc_barrier(a * b);
#else
            const T term = a * b;
#endif
#if defined(REAL_GCC) && REAL_GCC >= 12 && defined(__ASSOCIATIVE_MATH__)
            sum = __builtin_assoc_barrier(sum + term);
#else
            sum += term;
#endif
            return term;
        };
        // Dropping the sign bit gives an unsigned key ordered by magnitude.
        // Tracking the largest product is independent of the ordered sum.
        using word = std::uint64_t;
        const auto key = [](T v) { return std::bit_cast<word>(v) << 1; };
        word peak{};
        if (n < 8) {
            // Avoid a horizontal integer reduction for very short vectors.
            T largest{};
            for (Index i = 0; i < n; ++i) {
                const T term = add(i);
                const T size = std::is_constant_evaluated()
                                   ? (term < 0 ? -term : term) : std::abs(term);
                largest = std::max(largest, size);
            }
            peak = key(largest);
        } else {
            for (Index i = 0; i < n; ++i) {
                peak = std::max(peak, key(add(i)));
            }
        }

        // Retry after losing half the significand to cancellation. The
        // unsigned interval also excludes zero, subnormals, infinity and NaN.
        constexpr word normal = word{1} << 53;
        constexpr word infinity = 2047 * normal;
        constexpr word gap = 26 * normal;
        const word mag = key(sum);
        if (mag - normal < infinity - normal && (peak < gap || mag > peak - gap)) {
            // Up to 4096 terms, 2*eps*n^2 is below 2^-26. Beyond that,
            // account for growth of the partial sums up to n*max|term|.
            if (n <= 4096) return sum;
            const T len = static_cast<T>(n);
            const T scale = 2 * std::numeric_limits<T>::epsilon() * len;
            if (scale < 1 && std::bit_cast<T>(mag >> 1) / len >
                                 scale * std::bit_cast<T>(peak >> 1)) {
                return sum;
            }
        }
        if (n < 2 && mag < infinity) return sum;
        if (peak == 0 && mag == 0) {
            // All products rounded to zero. Only actual zero factors
            // make an exact retry unnecessary.
            Index i = 0;
            while (i < n && (static_cast<T>(x(i)) == 0 ||
                             static_cast<T>(y(i)) == 0)) ++i;
            if (i == n) return sum;
        }
        return retry_product(n, x, y, sum);
    } else {
        product_accumulator<T> acc;
        for (Index i = 0; i < n; ++i) acc.add(x(i), y(i));
        return acc.value(n, x, y);
    }
}

} // namespace mdtensor::linalg::detail
