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
#include "../../core/base/floating.hpp"
#include "../../math/add.hpp"
#include "../../math/multiply.hpp"
#include "float_result.hpp"

namespace mdtensor::linalg::detail {

enum class product_kind { dot, matmul, matvec, vecmat };

// A row can feed several columns and a cancellation retry can revisit every
// factor. Stabilize custom and volatile reads once, before broadcasting or
// writing a result. AUTO and ALWAYS_COPY already do so during alias staging.
template <core::Backend Backend, core::AliasMode Mode>
constexpr void product_batch(auto kernel, auto ranks, const auto &a,
                             const auto &b, auto &out) {
    if (core::to_mdspan(out).empty())
        return;

    constexpr std::integer_sequence<bool, true, true, false> flags{};
    const auto apply = [&](const auto &x, const auto &y) {
        core::batch<Backend, Mode>(kernel, ranks, flags, x, y, out);
    };
    if constexpr (Mode == core::AliasMode::NO_ALIAS)
        core::detail::with_stable_inputs(a, b, apply);
    else
        apply(a, b);
}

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
        } else if constexpr (!dot &&
                             core::always_cannot_broadcast_extents<batch_a,
                                                                   batch_b>()) {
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
    product_shapes_match<Kind, product_extents_t<A>, product_extents_t<B>,
                         Out>();

// Rescaling can discard small terms between products as large as
// DBL_MAX^2. Accumulate integer significands in units of denorm_min()
// squared, then round directly to the requested binary format.
template <class T>
inline constexpr bool binary64_product =
    std::numeric_limits<T>::is_iec559 && sizeof(T) == 8 &&
    std::numeric_limits<T>::digits == 53;

// Convert an accessor proxy to its declared element type before any
// dtype change. Converting the proxy straight to the calculation type
// could flush a subnormal inside an implicit hardware conversion.
template <class View, class... I>
constexpr auto product_element(const View &v, I... i) {
    return static_cast<typename View::value_type>(v(i...));
}

template <class T, class X> constexpr T product_input(const X &v) {
    using input_t = std::remove_cv_t<X>;
    if constexpr (core::bool_c<T>)
        return core::detail::truth(v);
    else if constexpr (std::same_as<T, float> && std::same_as<input_t, double>)
        return store_float_result(v);
    else if constexpr (std::same_as<T, double> && std::same_as<input_t, float>)
        return widen_float_result(v);
    else
        return static_cast<T>(v);
}

// Round to the calculation dtype before converting to wider storage.
template <class Out, class T> constexpr auto product_result(T value) {
    if constexpr (std::same_as<T, float> && std::floating_point<Out> &&
                  !std::same_as<Out, float>)
        return widen_float_result(value);
    else
        return value;
}

// A nonzero subnormal factor can disappear before multiplication. Even
// with normal factors, products below 2^-970 can be subnormal or cancel
// to a subnormal partial sum. In those cases use the existing exact
// binary64 accumulator. A genuine zero factor needs no retry.
constexpr bool check_product_range(double &a, double &b) {
    const auto u = std::bit_cast<std::uint64_t>(a) << 1;
    const auto v = std::bit_cast<std::uint64_t>(b) << 1;
    const auto ea = u >> 53, eb = v >> 53;
    if (ea && eb)
        return ea + eb < 2 * 1023 - 970;
    if (!u || !v)
        return false;
    // Keep inf * subnormal signed infinite if the nonfinite-input rule
    // retains the native sum. The substituted normal has the same sign.
    if (ea == 2047)
        b = std::copysign(1., b);
    if (eb == 2047)
        a = std::copysign(1., a);
    return true;
}

template <class T, class Index>
constexpr T retry_product(Index n, const auto &x, const auto &y, T original) {
    using limits = std::numeric_limits<T>;
    using bits_t =
        std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
    using word = std::uint64_t;
    constexpr int fraction = limits::digits - 1;
    constexpr int sign = std::numeric_limits<bits_t>::digits - 1;
    constexpr int exponent_mask = 2 * limits::max_exponent - 1;
    constexpr word hidden = word{1} << fraction;
    constexpr std::int64_t base = 1 << 16;
    constexpr int chunks = (limits::digits + 15) / 16;
    // denorm_min is 2^-149 or 2^-1074. Reserve enough high digits
    // for the sum of any addressable number of finite products.
    constexpr int shift = limits::digits - limits::min_exponent;
    constexpr int width = limits::max_exponent + shift;
    constexpr int count =
        (2 * width + std::numeric_limits<std::size_t>::digits + 15) / 16;
    std::array<std::int64_t, count> digits{};
    // Restrict normalization to touched words. In particular, a tiny
    // residual of normal operands rarely spans the whole exponent range.
    int bottom = count, top = -1;
    for (Index i = 0; i < n; ++i) {
        const T a = product_input<T>(x(i)), b = product_input<T>(y(i));
        if (!core::is_finite_value(a) || !core::is_finite_value(b)) {
            return original; // Preserve the native NaN and infinity rules.
        }
        const auto u = std::bit_cast<bits_t>(a), v = std::bit_cast<bits_t>(b);
        if (!(u << 1) || !(v << 1))
            continue;
        const int ea = (u >> fraction) & exponent_mask;
        const int eb = (v >> fraction) & exponent_mask;
        const word ma = (u & (hidden - 1)) | (ea ? hidden : 0);
        const word mb = (v & (hidden - 1)) | (eb ? hidden : 0);
        const int offset = (ea ? ea - 1 : 0) + (eb ? eb - 1 : 0);
        const auto scale =
            ((u ^ v) >> sign ? -1LL : 1LL) * (1 << (offset % 16));
        const int start = offset / 16;
        if (start < bottom)
            bottom = start;
        // Carry after each product so even long contractions fit signed 64
        // bits.
        for (int j = 0; j < chunks; ++j) {
            const std::int64_t left = (ma >> (16 * j)) & (base - 1);
            for (int k = 0; k < chunks; ++k) {
                const std::int64_t right = (mb >> (16 * k)) & (base - 1);
                digits[start + j + k] += left * right * scale;
            }
        }
        for (int j = start; j + 1 < count; ++j) {
            const auto carry = digits[j] / base;
            digits[j] %= base;
            digits[j + 1] += carry;
            if (j >= start + 2 * (chunks - 1) && !carry) {
                if (j > top)
                    top = j;
                break;
            }
            if (j == count - 2)
                top = count - 1;
        }
    }

    // The most significant nonzero digit fixes the sign. Borrow once
    // across the signed digits to recover the unsigned magnitude.
    while (top >= bottom && !digits[top])
        --top;
    if (top < bottom)
        return T{0};
    const bool negative = digits[top] < 0;
    std::int64_t borrow = 0;
    for (int j = bottom; j <= top; ++j) {
        const auto d = (negative ? -digits[j] : digits[j]) + borrow;
        digits[j] = d & (base - 1);
        borrow = d >> 16;
    }
    while (!digits[top])
        --top;
    const int high = top * 16 + std::bit_width(unsigned(digits[top])) - 1;
    const int low = std::max(shift, high - fraction);
    if (low - shift >= exponent_mask - 1) {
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
        for (int i = low - 2; i >= bottom * 16 && !up; --i)
            up = bit(i);
        bits += up;
    }
    bits += word(low - shift) << fraction;
    return std::bit_cast<T>(
        static_cast<bits_t>(bits | (word(negative) << sign)));
}

// Rank-zero dot is a single product. Keep the sign of a zero product
// rather than adding it to the vector accumulator's positive-zero seed.
template <class T> constexpr T scalar_product(T a, T b) {
    if constexpr (std::same_as<T, float>) {
        return store_float_result(widen_float_result(a) *
                                  widen_float_result(b));
    } else {
        if (check_product_range(a, b))
            return retry_product(
                1, [&](int) { return a; }, [&](int) { return b; }, a * b);
        return a * b;
    }
}

// In the normal binary32 range, the rounding midpoint in the current
// interval is obtained by replacing the bottom 29 binary64 fraction bits.
// At a power of two the preceding interval can be half as wide. Reserve
// a factor of two for that boundary. The subtraction is exact and no
// trial float conversions can raise underflow or inexact exceptions.
template <class Wide> constexpr Wide float_midpoint_gap(Wide mag) {
    constexpr std::uint64_t half = std::uint64_t{1} << 28;
    const auto bits = std::bit_cast<std::uint64_t>(mag);
    const auto mid = std::bit_cast<Wide>((bits & ~(2 * half - 1)) | half);
    return mag > mid ? mag - mid : mid - mag;
}

template <class Wide> constexpr bool same_float_rounding(Wide sum, Wide error) {
    const Wide mag = sum < 0 ? -sum : sum;
    if (mag < std::numeric_limits<float>::min() ||
        mag > std::numeric_limits<float>::max())
        return false;
    return float_midpoint_gap(mag) > 2 * error;
}

// TwoSum for widened binary32 products. Every nonzero term or tail
// is at least 2^-298 and remains normal in binary64.
constexpr double add_float_product(double &sum, double term) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    const auto rounded = [](double a) {
#if defined(REAL_GCC) && REAL_GCC >= 12 && defined(__ASSOCIATIVE_MATH__)
        return __builtin_assoc_barrier(a);
#elif (defined(__FAST_MATH__) && !defined(__clang__)) || defined(_M_FP_FAST)
        if (!std::is_constant_evaluated()) {
            const volatile double value = a;
            return value;
        }
        return a;
#else
        return a;
#endif
    };
    const double next = rounded(sum + term);
    const double delta = rounded(next - sum);
    const double tail =
        rounded(rounded(sum - rounded(next - delta)) + rounded(term - delta));
    sum = next;
    return tail;
}

// A finite binary32 product is exact in binary64. Use TwoSum to bound
// the actual lost addends before paying for integer accumulation.
template <class Index>
constexpr float refine_float_product(Index n, const auto &x, const auto &y) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    double sum{}, lost{}, correction{};
    for (Index i = 0; i < n; ++i) {
        const double a = widen_float_result(product_input<float>(x(i)));
        const double b = widen_float_result(product_input<float>(y(i)));
        const double term = a * b;
        const double tail = add_float_product(sum, term);
        lost += tail < 0 ? -tail : tail;
        correction += tail;
    }
    // Even the smallest nonzero residual is a multiple of 2^-298.
    // For n*eps < 1/4 twice the rounded absolute sum bounds the loss.
    if (lost == 0 || (n * std::numeric_limits<double>::epsilon() < 0.25 &&
                      same_float_rounding(sum, 2 * lost))) {
        return store_float_result(sum);
    }
    // If the leading sum cancels, the signed tails may already give
    // the result. Bound their accumulation before the integer retry.
    if (sum == 0 && correction != 0) {
        const double scale = std::numeric_limits<double>::epsilon() *
                             std::bit_floor(std::size_t(n));
        if (scale < 0.125 &&
            same_float_rounding(correction, 4 * scale * lost)) {
            return store_float_result(correction);
        }
    }
    return retry_product<float>(n, x, y, 0.f);
}

// Float products and partial sums can overflow even when the final value
// is representable. Widen only after converting each operand to the requested
// dtype, and round back to that dtype even when out has wider storage.
template <core::arithmetic_c T, bool protect> class product_accumulator {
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
            mdtensor::ufunc::multiply_ufunc<T>(
                product_input<T>(x), product_input<T>(y), term, std::nullopt);
            mdtensor::ufunc::add_ufunc<T>(sum_, term, sum_, std::nullopt);
        } else {
            const auto widen = [](const auto &v) -> wide_t {
                if constexpr (protect && std::same_as<T, float>)
                    return widen_float_result(product_input<float>(v));
                else
                    return static_cast<T>(v);
            };
            const wide_t a = widen(x);
            const wide_t b = widen(y);
            const wide_t term = a * b;
            sum_ += term;
            if constexpr (std::same_as<T, float>) {
                // A binary32 product is exact in binary64. Even the sum
                // of the magnitudes fits for any addressable input.
                absolute_sum_ += term < 0 ? -term : term;
            }
        }
    }

    // Scalar and interleaved float kernels must use the same reduction tree.
    static constexpr std::size_t block_size = 256;
    static constexpr std::size_t blocked_depth(std::size_t n) {
        return n <= block_size ? n : block_size + 1 + (n - 1) / block_size;
    }

    constexpr void merge(const product_accumulator &block)
        requires std::same_as<T, float>
    {
        sum_ += block.sum_;
        absolute_sum_ += block.absolute_sum_;
    }

    template <class Index>
    [[nodiscard]] constexpr T value(Index n, const auto &x, const auto &y,
                                    std::size_t depth = 0) const {
        if constexpr (std::same_as<T, float> && sizeof(T) == 4 &&
                      std::numeric_limits<T>::is_iec559 &&
                      binary64_product<double>) {
            // Bound both sums by the longest path through the additions.
            // Round the depth up to a power of two so computing the
            // error bound only scales the sum of magnitudes exactly.
            if (n > 1 && absolute_sum_ != 0 && core::is_finite_value(sum_)) {
                const double scale =
                    2 * std::numeric_limits<double>::epsilon() *
                    std::bit_floor(depth ? depth : std::size_t(n));
                if (scale >= 0.25 ||
                    !same_float_rounding(sum_, 2 * scale * absolute_sum_)) {
                    return refine_float_product(n, x, y);
                }
            }
        }
        if constexpr (protect && std::same_as<T, float>)
            return store_float_result(sum_);
        else
            return static_cast<T>(sum_);
    }
};

// C++20 constant expressions must detect overflow before the operation.
// Only the high end of the exponent range needs the exact boundary check.
template <class T> constexpr bool product_overflow(T a, T b, T sum) {
    constexpr T max = std::numeric_limits<T>::max();
    const auto abs = [](T v) { return v < 0 ? -v : v; };
    return (abs(a) > 1 && abs(b) > max / abs(a)) ||
           abs((a * 0.5) * b) > max * 0.5 ||
           abs(sum * 0.5 + (a * b) * 0.5) > max * 0.5;
}

template <class T, bool protect, class Index>
constexpr T contract_impl(Index n, const auto &x, const auto &y) {
    if constexpr (binary64_product<T>) {
        // A fused update can conceal a product overflow. Round each
        // product first so the final finite check catches cancellation.
        // Clang -ffp-contract=fast overrides a lexical contract(off).
#if defined(__clang__) && __clang_major__ >= 12 &&                             \
    (defined(__FMA__) || defined(__ARM_FEATURE_FMA) ||                         \
     defined(__FP_FAST_FMA) || defined(__FAST_MATH__))
#pragma clang fp exceptions(strict)
#endif
        T sum{};
        bool retry = false;
        const auto add = [&](Index i) -> T {
            T a, b;
            if constexpr (protect) {
                a = product_input<T>(x(i));
                b = product_input<T>(y(i));
                retry |= check_product_range(a, b);
            } else {
                a = static_cast<T>(x(i));
                b = static_cast<T>(y(i));
            }
            // Below these bounds |a*b| and |sum| are each below 2^1022.
            if (std::is_constant_evaluated() &&
                (a >= 0x1p511 || a <= -0x1p511 || b >= 0x1p511 ||
                 b <= -0x1p511 || sum >= 0x1p1022 || sum <= -0x1p1022) &&
                core::is_finite_value(a) && core::is_finite_value(b)) {
                if (!core::is_finite_value(sum))
                    return sum;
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
        // Use products for short vectors and observed partial sums otherwise.
        using word = std::uint64_t;
        const auto key = [](T v) { return std::bit_cast<word>(v) << 1; };
        word peak{};
        if (n <= 8) {
            // Avoid a horizontal integer reduction for very short vectors.
            T largest{};
            for (Index i = 0; i < n; ++i) {
                const T term = add(i);
                const T size = std::is_constant_evaluated()
                                   ? (term < 0 ? -term : term)
                                   : std::abs(term);
                largest = std::max(largest, size);
            }
            peak = key(largest);
        } else {
            for (Index i = 0; i < n; ++i) {
                add(i);
                peak = std::max(peak, key(sum));
            }
        }

        if (retry)
            return retry_product(n, x, y, sum);

        // For a peak partial sum B, the largest rounded product is at
        // most (2 + eps)*B. The total rounding error is bounded by
        // 2*eps*n*B. Reserve 20 reliable bits by requiring the result
        // to exceed n*2^-31*B. Also retry after losing 26 bits.
        // For n <= 8 even eight products and 1+...+8 terms in the
        // partial sums cost less than 32*eps times the largest product.
        constexpr word normal = word{1} << 53;
        constexpr word infinity = 2047 * normal;
        // Even a small relative error can change normal to subnormal
        // or finite to infinite. Exclude a 2^-20 relative margin at
        // both ends, using the larger key distance at the upper end.
        constexpr word margin = normal >> 19;
        const word mag = key(sum);
        constexpr word gap = 26 * normal;
        if (mag - (normal + margin) < infinity - normal - 2 * margin &&
            (peak < gap || mag > peak - gap)) {
            if (n <= 32)
                return sum;
            // Compare significands in integers to avoid spurious FP
            // exceptions. For n > 32, peak includes the final sum, so
            // the exponent difference is in [0,26]. Round peak up
            // and the result down to 33 bits to fit the products.
            constexpr word unit = word{1} << 32;
            const auto mantissa = [](word k) {
                return unit | ((k >> 21) & (unit - 1));
            };
            const auto drop = (peak >> 53) - (mag >> 53);
            const auto length = static_cast<word>(n);
            if (length < (word{1} << 31) && (mantissa(mag) << (31 - drop)) >
                                                length * (mantissa(peak) + 1)) {
                return sum;
            }
        }
        if (n < 2 && mag < infinity)
            return sum;
        if (peak == 0 && mag == 0) {
            // All products rounded to zero. Only actual zero factors
            // make an exact retry unnecessary.
            Index i = 0;
            while (i < n &&
                   (static_cast<T>(x(i)) == 0 || static_cast<T>(y(i)) == 0))
                ++i;
            if (i == n)
                return sum;
        }
        return retry_product(n, x, y, sum);
    } else {
        product_accumulator<T, protect> acc;
        if constexpr (std::same_as<T, float> && sizeof(T) == 4 &&
                      std::numeric_limits<T>::is_iec559 &&
                      binary64_product<double>) {
            // A two-level reduction bounds the error by the block length
            // plus the number of blocks, even for million-element inputs.
            constexpr auto block = product_accumulator<T, protect>::block_size;
            const auto len = std::size_t(n);
            if (len > block) {
                Index i = 0;
                while (i < n) {
                    product_accumulator<T, protect> part;
                    const auto count = std::min(block, len - std::size_t(i));
                    for (std::size_t j = 0; j < count; ++j, ++i) {
                        part.add(x(i), y(i));
                    }
                    acc.merge(part);
                }
                return acc.value(n, x, y, acc.blocked_depth(len));
            }
        }
        for (Index i = 0; i < n; ++i)
            acc.add(x(i), y(i));
        return acc.value(n, x, y);
    }
}

// Four independent chains expose vector operations and reduce dependency
// depth. FAST retains the calculation dtype. BALANCED forms exact binary32
// products in binary64, sums them there, and tracks cancellation for
// both types. The existing ordered kernel handles ambiguous cases on the
// already stabilized views, without another allocation or accessor call.
template <class T, core::Accuracy A, bool protect, class Index>
[[nodiscard]] T lane_product(Index n, const auto &x, const auto &y) {
    constexpr bool balanced = A == core::Accuracy::BALANCED;
    using W = std::conditional_t<balanced, double, T>;
    constexpr std::size_t lanes = 4;
    W partial[lanes]{}, absolute[lanes]{};
    bool retry = false;
    const auto add = [&](std::size_t lane, std::size_t i) {
        const auto read = [](auto value) {
            if constexpr (protect)
                return product_input<T>(value);
            else
                return static_cast<T>(value);
        };
        const auto a = read(x(i)), b = read(y(i));
        if constexpr (protect) {
            // If every nonzero factor exceeds this floor, every product is
            // at least min_normal/epsilon in magnitude. Even cancellation
            // cannot then create a subnormal partial sum.
            constexpr auto floor = core::detail::fp_magnitude(
                std::same_as<T, float> ? T(0x1p-51) : T(0x1p-485));
            const auto u = core::detail::fp_magnitude(a);
            const auto v = core::detail::fp_magnitude(b);
            retry |= (u - 1 < floor - 1) || (v - 1 < floor - 1);
        }
        const W term = W(a) * W(b);
        partial[lane] += term;
        if constexpr (balanced)
            absolute[lane] += std::abs(term);
    };
    const auto len = static_cast<std::size_t>(n);
    std::size_t i = 0;
    for (; len - i >= lanes; i += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane)
            add(lane, i + lane);
    }
    for (std::size_t lane = 0; i < len; ++i, ++lane)
        add(lane, i);
    const auto fold = [](const auto &a) {
        return (a[0] + a[1]) + (a[2] + a[3]);
    };
    const W sum = fold(partial);
    // Magnitude keys keep this check valid with DAZ/FTZ, without creating
    // inexact or tiny values during estimation. A zero result can hide two
    // products which each rounded to zero, with a representable sum.
    using core::detail::fp_magnitude;
    const auto bits = fp_magnitude(sum);
    constexpr auto low = fp_magnitude(W(std::numeric_limits<T>::min()));
    constexpr auto high = fp_magnitude(W(std::numeric_limits<T>::max()));
    if constexpr (balanced) {
        // Trigger the checked algorithm near both range boundaries and
        // whenever cancellation and length could amplify rounding by 2^26.
        // A binary32 result near an ordinary midpoint may differ by one
        // final ulp. ACCURATE also screens those midpoint ties.
        constexpr auto margin = std::uint64_t{1} << (52 - 19);
        const auto total = fp_magnitude(fold(absolute));
        const auto loss = std::bit_width(len);
        retry |= bits - (low + margin) >= high - low - 2 * margin ||
                 total >= fp_magnitude(std::numeric_limits<W>::infinity()) ||
                 (total >> 52) + loss >= (bits >> 52) + 26;
    } else {
        // Each lane can repeatedly discard a half-ulp. At either end
        // of the normal range this can change the result class even
        // if every partial sum looks normal. Reserve the two boundary
        // binades without extra work inside the vectorized loop.
        constexpr auto floor = fp_magnitude(2 * std::numeric_limits<T>::min());
        constexpr auto cap = fp_magnitude(std::numeric_limits<T>::max() / 2);
        retry |= bits - floor >= cap - floor;
    }
    if (retry)
        return contract_impl<T, protect>(n, x, y);
    return static_cast<T>(sum);
}

// Bound the absolute sum *before* issuing speculative products. A finite
// product can overflow a diagnostic sum or a SIMD lane even when the
// final result is zero. Adding the unsigned magnitude keys gives an
// upper bound on the sum of biased exponents (the significands can
// carry once). Each product is then below 2^(max_exponent-2-bit_width(n)),
// leaving two bits for rounding during accumulation and folding.
template <core::detail::binary_float T>
constexpr auto product_limit(std::size_t n) {
    using L = std::numeric_limits<T>;
    using U = core::detail::fp_uint<T>;
    return U(3 * L::max_exponent - 5 - std::bit_width(n)) << (L::digits - 1);
}

template <class T, bool protect, class Index>
bool product_at_risk(Index n, const auto &x, const auto &y) {
    // A separate integer reduction keeps the ordinary arithmetic
    // kernel vectorizable even when floating exceptions are observable.
    const auto key = [](auto v) {
        if constexpr (protect)
            return core::detail::fp_magnitude(product_input<T>(v));
        else
            return core::detail::fp_magnitude(static_cast<T>(v));
    };
    const auto limit = product_limit<T>(n);
    // A horizontal maximum costs more than scalar comparisons here.
    if (n < 8) {
        for (Index i = 0; i < n; ++i)
            if (key(x(i)) + key(y(i)) >= limit)
                return true;
        return false;
    }
    core::detail::fp_uint<T> peak{};
    for (Index i = 0; i < n; ++i)
        peak = std::max(peak, key(x(i)) + key(y(i)));
    return peak >= limit;
}

// The upper boundary binade covers half the range. With p significant
// bits this is 2^p half-ulps of the largest finite value. Budget one
// per product, one per lane addition and three for the final fold.
// Check the length before starting a pass that could stagnate entirely.
template <core::detail::binary_float T>
[[nodiscard]] constexpr bool fast_product_length(std::uint64_t n) {
    constexpr auto half = std::uint64_t{1}
                          << (std::numeric_limits<T>::digits - 1);
    return n < half - 1; // 2*n + 3 < 2^p, without overflowing the count.
}

template <class T, bool protect, core::Accuracy A, class Index>
constexpr T policy_product(Index n, const auto &x, const auto &y) {
    if constexpr (binary64_product<T> ||
                  (A == core::Accuracy::FAST &&
                   core::detail::binary_float<T> && std::same_as<T, float> &&
                   binary64_product<double>)) {
        // A widened binary32 product in BALANCED and ACCURATE has
        // sufficient headroom for any addressable number of terms.
        if (!std::is_constant_evaluated() &&
            product_at_risk<T, protect>(n, x, y)) {
            // Preserve native infinity and NaN semantics. Only use the
            // exact accumulator directly for rows known to be finite.
            for (Index i = 0; i < n; ++i) {
                if (!core::is_finite_value(product_input<T>(x(i))) ||
                    !core::is_finite_value(product_input<T>(y(i))))
                    return contract_impl<T, protect>(n, x, y);
            }
            return retry_product<T>(n, x, y, T{});
        }
    }
    if constexpr (A != core::Accuracy::ACCURATE &&
                  core::detail::binary_float<T> && binary64_product<double> &&
                  (std::same_as<T, float> || std::same_as<T, double>)) {
        // A speculative operation can overflow before a retry is possible
        // in a constant expression. Keep the checked path there.
        if (!std::is_constant_evaluated() &&
            (A != core::Accuracy::FAST || fast_product_length<T>(n)))
            return lane_product<T, A, protect>(n, x, y);
    }
    return contract_impl<T, protect>(n, x, y);
}

template <class T, class Out = T, core::Accuracy A = core::Policy<>::accuracy,
          class Index>
constexpr auto contract(Index n, const auto &x, const auto &y) {
    if constexpr (std::same_as<T, float> || std::same_as<T, double>) {
        if (core::detail::protect_subnormals())
            return product_result<Out>(policy_product<T, true, A>(n, x, y));
    }
    return product_result<Out>(policy_product<T, false, A>(n, x, y));
}

} // namespace mdtensor::linalg::detail
