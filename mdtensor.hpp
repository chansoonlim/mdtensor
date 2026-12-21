#ifndef MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_
#define MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_
//BEGIN_FILE_INCLUDE: mdtensor/mdtensor.hpp
/**
 * @file
 * @brief Top-level public API header for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/bitwise/bitwise.hpp
/**
 * @file
 * @brief Bit-wise operation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/bitwise/bitwise_and.hpp
/**
 * @file
 * @brief Bit-wise AND utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/core/core.hpp
/**
 * @file
 * @brief Core utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/core/base/base.hpp
/**
 * @file
 * @brief Base utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/base/type/type.hpp
/**
 * @file
 * @brief Type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


// TODO: include std headers at each file instead of this header
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

//BEGIN_FILE_INCLUDE: mdtensor/core/base/type/concept.hpp
/**
 * @file
 * @brief Concepts
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <concepts>
#include <cstdint>
#include <optional>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/core/base/type/kokkos.hpp
/**
 * @file
 * @brief Kokkos type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

//BEGIN_FILE_INCLUDE: mdtensor/core/base/checked_cast.hpp
/**
 * @file
 * @brief Range checks for floating-point inputs to integer operations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace mdtensor::core {

template <std::floating_point F>
[[nodiscard]] constexpr bool is_finite_value(F value) noexcept {
    using limits = std::numeric_limits<F>;
    if constexpr (limits::is_iec559 && (sizeof(F) == 4 || sizeof(F) == 8)) {
        // Fast-math can discard floating-point comparisons with NaN or
        // infinity.
        using bits_t =
            std::conditional_t<sizeof(F) == 4, std::uint32_t, std::uint64_t>;
        constexpr bits_t exponent =
            sizeof(F) == 4 ? 0x7f800000u : 0x7ff0000000000000ull;
        return (std::bit_cast<bits_t>(value) & exponent) != exponent;
    } else if constexpr (limits::is_iec559 && limits::max_exponent == 16384 &&
                         (limits::digits == 64 || limits::digits == 113) &&
                         std::endian::native == std::endian::little) {
        // The 15-bit exponent precedes any x87 padding.
        constexpr auto n = limits::digits == 64 ? 8 : 14;
        const auto bytes =
            std::bit_cast<std::array<unsigned char, sizeof(F)>>(value);
        return (bytes[n + 1] & 0x7f) != 0x7f || bytes[n] != 0xff;
    } else {
        return value >= limits::lowest() && value <= limits::max();
    }
}

// max()+1 is an exact power of two even when max() rounds up in F.
template <std::integral I, std::floating_point F>
inline constexpr F integer_limit_v =
    static_cast<F>(std::numeric_limits<I>::max() / 2 + 1) * F{2};

template <std::integral I, std::floating_point F>
[[nodiscard]] constexpr bool integer_castable(F value) noexcept {
    if (!is_finite_value(value)) {
        return false;
    }
    if constexpr (std::same_as<std::remove_cv_t<I>, bool>) {
        return true;
    }
    using limits = std::numeric_limits<I>;
    constexpr auto lower = static_cast<F>(limits::lowest());
    if constexpr (std::is_signed_v<I> &&
                  std::numeric_limits<F>::digits <= limits::digits) {
        // No representable fractional value lies just below lowest().
        return value >= lower && value < integer_limit_v<I, F>;
    } else {
        // Conversion truncates toward zero, including -0.5 to unsigned zero.
        return value > lower - F{1} && value < integer_limit_v<I, F>;
    }
}

template <std::integral I, std::floating_point F>
[[nodiscard]] constexpr I checked_integer_cast(F value) {
    if (!integer_castable<I>(value)) {
        throw std::invalid_argument("Integer conversion out of range");
    }
    return static_cast<I>(value);
}

// Explicit copies truncate first, then keep the low bits. Converting an
// out-of-range floating value directly to an integer would be undefined.
template <std::integral I, std::floating_point F>
    requires(!std::same_as<I, bool>)
[[nodiscard]] constexpr I modular_integer_cast(F x) {
    if (integer_castable<I>(x))
        return static_cast<I>(x);
    if (!is_finite_value(x))
        throw std::invalid_argument("Nonfinite integer conversion");

    using U = std::make_unsigned_t<I>;
    constexpr F modulus = integer_limit_v<U, F>;
    F r = x < 0 ? -x : x;
    if (r >= modulus) {
        // Binary scaling is exact. When the ulp reaches the modulus,
        // every representable value is already a multiple of it.
        F step = modulus;
        for (int i = 1; step <= r / 2; ++i) {
            if (i >= std::numeric_limits<F>::digits)
                return I{0};
            step *= 2;
        }
        for (; step >= modulus; step /= 2) {
            if (r >= step)
                r -= step;
        }
    }
    const U low = static_cast<U>(r);
    return static_cast<I>(x < 0 ? U{0} - low : low);
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/checked_cast.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/floating.hpp
/**
 * @file
 * @brief Read IEEE values without depending on denormal handling modes.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace mdtensor::core::detail {

// The process that linked the application may enable DAZ or FTZ even
// when this translation unit used ordinary math flags. Select once per
// kernel, never change the caller's mode. Elsewhere use the portable
// path without assuming that the active mode supports gradual underflow.
constexpr bool protect_subnormals() {
    if (std::is_constant_evaluated())
        return false;
#if defined(__SSE__) && (defined(__i386__) || defined(__x86_64__)) &&          \
    (defined(__GNUC__) || defined(__clang__))
    return (__builtin_ia32_stmxcsr() & ((1u << 6) | (1u << 15))) != 0;
#else
    return true;
#endif
}

template <typename T>
concept binary_float =
    std::floating_point<T> && std::numeric_limits<T>::is_iec559 &&
    ((sizeof(T) == 4 && std::numeric_limits<T>::digits == 24) ||
     (sizeof(T) == 8 && std::numeric_limits<T>::digits == 53));

template <binary_float T>
using fp_uint =
    std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <binary_float T> constexpr fp_uint<T> fp_magnitude(T x) noexcept {
    constexpr auto mask = std::numeric_limits<fp_uint<T>>::max() >> 1;
    return std::bit_cast<fp_uint<T>>(x) & mask;
}

template <binary_float T> constexpr bool fp_negative(T x) noexcept {
    return std::bit_cast<fp_uint<T>>(x) >> (sizeof(T) * 8 - 1);
}

// Test the stored magnitude. Hardware comparison to zero can erase the
// distinction between zero and a nonzero subnormal mask under DAZ.
template <class T>
constexpr bool truth(const T &x) noexcept(noexcept(static_cast<bool>(x))) {
    if constexpr (binary_float<T>) {
#if defined(__clang__)
        // Clang can replace a masked-bit zero test with a floating
        // comparison, which treats a stored subnormal as zero under DAZ.
        // Fold the exponent and fraction with integer operations instead.
        constexpr auto shift = std::numeric_limits<T>::digits - 1;
        constexpr auto fraction = (fp_uint<T>{1} << shift) - 1;
        const auto m = fp_magnitude(x);
        return ((m >> shift) | (m & fraction)) != 0;
#else
        return fp_magnitude(x) != 0;
#endif
    } else {
        return static_cast<bool>(x);
    }
}

template <class T> constexpr bool subnormal(T x) noexcept {
    if constexpr (binary_float<T>)
        return fp_magnitude(x) - 1 <
               fp_magnitude(std::numeric_limits<T>::min()) - 1;
    else
        return false;
}

// Convert a nonnegative count of minimum subnormal units back to bits,
// rounding ties to even. A carry may produce the smallest normal value.
template <binary_float T, std::floating_point F,
          class Residual = std::nullptr_t>
constexpr T fp_from_units(F units, bool negative,
                          Residual residual = {}) noexcept {
    using U = fp_uint<T>;
    constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
    auto n = static_cast<U>(units);
    const F tail = units - static_cast<F>(n);
    bool above = tail > F{0.5};
    if (tail == F{0.5}) {
        // A rounded product can land exactly on a half-unit. Inspect the
        // lost bits before treating that case as an actual tie.
        F error{};
        if constexpr (!std::is_same_v<Residual, std::nullptr_t>)
            error = residual();
        above = error > 0 || (error == 0 && (n & 1));
    }
    if (above)
        ++n;
    return std::bit_cast<T>(negative ? (n | sign) : n);
}

// Widen the significand before converting a tiny input. Conversely, count
// units in the wider format before narrowing into the subnormal range.
template <typename To, typename From>
constexpr To fp_cast(From x) noexcept(noexcept(static_cast<To>(x))) {
    if constexpr (std::same_as<To, bool>) {
        return truth(x);
    } else if constexpr (std::floating_point<To> && std::floating_point<From>) {
        using src = std::numeric_limits<From>;
        using dst = std::numeric_limits<To>;
        if constexpr (binary_float<From> &&
                      dst::min_exponent < src::min_exponent - src::digits) {
            if (!std::is_constant_evaluated() && subnormal(x)) {
                constexpr To unit = src::denorm_min();
                const To v = static_cast<To>(fp_magnitude(x)) * unit;
                return fp_negative(x) ? -v : v;
            }
        } else if constexpr (binary_float<To> &&
                             src::min_exponent <
                                 dst::min_exponent - dst::digits) {
            if (!std::is_constant_evaluated() &&
                std::abs(x) < static_cast<From>(dst::min())) {
                constexpr From unit = dst::denorm_min();
                return fp_from_units<To>(std::abs(x) / unit, std::signbit(x));
            }
        }
    }
    return static_cast<To>(x);
}

// A wider destination changes storage only. A plain implicit conversion
// can discard a correctly rounded subnormal result when DAZ is enabled.
template <typename To, typename From>
constexpr void store_result(To &out, From value) noexcept {
    out = fp_cast<std::remove_cv_t<To>>(value);
}

// A 64-bit exponent shift makes even the smallest binary64 subnormal
// normal. Reconstruct its value from its fraction instead of multiplying
// an operand that DAZ could first turn into zero.
template <binary_float T> constexpr T scale_up_64(T x) noexcept {
    if (subnormal(x)) {
        constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
        const T v = static_cast<T>(fp_magnitude(x)) * step;
        return fp_negative(x) ? -v : v;
    }
    return x * T{0x1p64};
}

template <binary_float T> constexpr T scale_down_64(T x) noexcept {
    constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
    if (fp_magnitude(x) < fp_magnitude(low)) {
        constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
        return fp_from_units<T>(std::abs(x) / step, fp_negative(x));
    }
    return x * T{0x1p-64};
}

// Above this range a subnormal addend is less than half an ulp, and
// cancellation of two distinct normals cannot yield a subnormal.
template <std::floating_point T> constexpr T fp_sum(T a, T b) noexcept {
#if defined(__clang__)
    // The reduction tree also depends on this out-of-line addition.
#pragma clang fp reassociate(off)
#endif
    if constexpr (binary_float<T>) {
        constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
        if (!std::is_constant_evaluated() &&
            fp_magnitude(a) < fp_magnitude(low) &&
            fp_magnitude(b) < fp_magnitude(low)) {
            return scale_down_64(scale_up_64(a) + scale_up_64(b));
        }
    }
    return a + b;
}

template <std::floating_point T> constexpr T fp_product(T a, T b) noexcept {
    if constexpr (binary_float<T>) {
        constexpr int shift = std::numeric_limits<T>::digits - 1;
        constexpr int bias = std::numeric_limits<T>::max_exponent - 1;
        const auto x = fp_magnitude(a) >> shift;
        const auto y = fp_magnitude(b) >> shift;
        if (!std::is_constant_evaluated() &&
            (subnormal(a) || subnormal(b) || x + y <= bias)) {
            // Scaling only the smaller factor also handles subnormal * max.
            // If both are subnormal, their product rounds to zero.
            const auto small = scale_up_64(x <= y ? a : b);
            const auto large = x <= y ? b : a;
            const T product = small * large;
            constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
            if (fp_magnitude(product) >= fp_magnitude(low))
                return product * T{0x1p-64};
            constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
            const T units = std::abs(product) / step;
            return fp_from_units<T>(units, fp_negative(product), [=] {
                return std::fma(std::abs(small) / step, std::abs(large),
                                -units);
            });
        }
    }
    return a * b;
}

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/core/base/floating.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/type/bool_buffer.hpp
/**
 * @file
 * @brief Contiguous Boolean storage for dynamic mdarrays.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include <vector>

namespace mdtensor::core {

// mdspan needs real bool objects and a bool* data handle. std::vector<bool>
// uses proxy references. Owning the array directly keeps this constexpr in
// C++20, where std::unique_ptr<bool[]> is not yet constexpr.
class bool_buffer {
  public:
    using value_type = bool;
    using size_type = std::size_t;
    using pointer = bool *;
    using const_pointer = const bool *;
    using reference = bool &;
    using const_reference = const bool &;
    using iterator = pointer;
    using const_iterator = const_pointer;

    constexpr bool_buffer() noexcept = default;

    constexpr explicit bool_buffer(size_type size)
        : data_(size ? new bool[size]{} : nullptr), size_(size) {}

    constexpr bool_buffer(std::initializer_list<bool> values)
        : bool_buffer(values.size()) {
        std::copy(values.begin(), values.end(), data_);
    }

    // Accept the byte vectors used by earlier dynamic Boolean tensors.
    template <typename T>
        requires(std::is_same_v<T, std::int8_t> || std::is_same_v<T, bool>)
    constexpr bool_buffer(const std::vector<T> &values)
        : bool_buffer(values.size()) {
        std::copy(values.begin(), values.end(), data_);
    }

    constexpr bool_buffer(const bool_buffer &other) : bool_buffer(other.size_) {
        std::copy_n(other.data_, size_, data_);
    }

    constexpr bool_buffer(bool_buffer &&other) noexcept { swap(other); }

    constexpr bool_buffer &operator=(const bool_buffer &other) {
        if (this != &other) {
            if (size_ == other.size_) {
                std::copy_n(other.data_, size_, data_);
            } else {
                bool_buffer(other).swap(*this);
            }
        }
        return *this;
    }

    constexpr bool_buffer &operator=(bool_buffer &&other) noexcept {
        bool_buffer(std::move(other)).swap(*this);
        return *this;
    }

    constexpr ~bool_buffer() { delete[] data_; }

    constexpr void swap(bool_buffer &other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
    }

    [[nodiscard]] constexpr size_type size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] constexpr pointer data() noexcept { return data_; }
    [[nodiscard]] constexpr const_pointer data() const noexcept {
        return data_;
    }

    constexpr reference operator[](size_type i) noexcept { return data_[i]; }
    constexpr const_reference operator[](size_type i) const noexcept {
        return data_[i];
    }

    constexpr iterator begin() noexcept { return data_; }
    constexpr const_iterator begin() const noexcept { return data_; }
    constexpr iterator end() noexcept { return data_ + size_; }
    constexpr const_iterator end() const noexcept { return data_ + size_; }

  private:
    pointer data_ = nullptr;
    size_type size_ = 0;
};

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/type/bool_buffer.hpp

// mdtensor uses operator() in every language mode. Leave Kokkos's C++23
// multidimensional operator[] setting intact for code that uses both.
#ifndef MDSPAN_USE_PAREN_OPERATOR
#define MDSPAN_USE_PAREN_OPERATOR 1
#elif !MDSPAN_USE_PAREN_OPERATOR
#error                                                                         \
    "Define MDSPAN_USE_PAREN_OPERATOR=1 before including Kokkos mdspan in every translation unit"
#endif

// The Kokkos single header may already provide mdarray and mdspan.
#ifndef MDARRAY_HPP_
#include <mdspan/mdarray.hpp>
#endif

namespace mdtensor {

// TODO: move to other header
#if defined(__GNUC__) && !defined(__llvm__) && !defined(__INTEL_COMPILER)
#define REAL_GCC __GNUC__ // probably
#endif

// TODO: modify under define
#if defined(_OPENMP) && defined(REAL_GCC)
#define MDTENSOR_USE_OPENMP
#endif

namespace core {

namespace stdex = ::MDSPAN_IMPL_STANDARD_NAMESPACE;
namespace stdex_proposed = stdex::MDSPAN_IMPL_PROPOSED_NAMESPACE;

constexpr auto dynamic_extent = stdex::dynamic_extent;
constexpr auto dyn = dynamic_extent;
constexpr auto full_extent = stdex::full_extent;

template <typename IndexType, std::size_t... Extents>
using extents = stdex::extents<IndexType, Extents...>;

template <typename IndexType, std::size_t Rank>
using dextents = stdex::dextents<IndexType, Rank>;

template <std::size_t Rank, class IndexType = std::size_t>
using dims = stdex::dims<Rank, IndexType>;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = stdex::layout_right,
          typename AccessorPolicy = stdex::default_accessor<ElementType>>
using mdspan =
    stdex::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>;

namespace detail {

template <typename Container>
inline constexpr std::size_t fixed_span_size = std::dynamic_extent;

template <typename T, std::size_t N>
inline constexpr std::size_t fixed_span_size<std::span<T, N>> = N;

// Validate the partial products that become strides, even for an empty
// matrix. A left layout builds prefix products, a right layout suffixes.
template <typename Layout>
inline constexpr bool left_order_v = std::same_as<Layout, stdex::layout_left>;

template <std::size_t P>
inline constexpr bool left_order_v<stdex::layout_left_padded<P>> = true;

template <typename Index, typename Layout = stdex::layout_right,
          bool CheckSpan = true, typename E>
[[nodiscard]] constexpr std::size_t checked_size(const E &shape) {
    constexpr auto limit =
        static_cast<std::uintmax_t>(std::numeric_limits<Index>::max());
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    constexpr auto bound = limit < max_size ? limit : max_size;
    std::size_t size = 1;
    if constexpr (std::same_as<Layout, stdex::layout_stride>) {
        // An explicit mapping has no implied dense strides.
        for (std::size_t i = 0; i < E::rank(); ++i) {
            if (shape.extent(i) == 0) {
                size = 0;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < E::rank(); ++i) {
        const auto axis = left_order_v<Layout> ? i : E::rank() - 1 - i;
        const auto n = shape.extent(axis);
        if constexpr (std::is_signed_v<typename E::index_type>) {
            if (n < 0) {
                throw std::invalid_argument("Negative extent.");
            }
        }
        // A zero-length axis does not waive the range of the other axes.
        if (static_cast<std::uintmax_t>(n) > (size ? bound / size : bound)) {
            throw std::length_error("Tensor size exceeds the index range.");
        }
        size *= static_cast<std::size_t>(n);
    }
    // layout_right builds strides in reverse, but Kokkos 5.3 computes
    // required_span_size in forward order. A trailing zero can hide
    // signed overflow in that calculation. Model the narrowing at each
    // step, e.g. uint16_t promotes to int and wraps on assignment.
    using promoted = decltype(+Index{});
    if constexpr (CheckSpan && std::same_as<Layout, stdex::layout_right> &&
                  E::rank() >= 3 && std::is_signed_v<promoted>) {
        if (size == 0) {
            promoted prefix = 1;
            for (std::size_t i = 0; i < E::rank() && shape.extent(i); ++i) {
                const auto n = static_cast<promoted>(shape.extent(i));
                if (prefix > std::numeric_limits<promoted>::max() / n ||
                    prefix < std::numeric_limits<promoted>::min() / n) {
                    throw std::length_error("Dense prefix exceeds range.");
                }
                prefix = static_cast<Index>(prefix * n);
            }
        }
    }
    return size;
}

// layout_stride adds partial spans in axis order until the first zero.
// Its promoted product and sum must both fit, even when the final span
// is zero. The accumulator itself narrows back to index_t on each step.
template <class E, class Strides>
constexpr void check_empty_span(const E &exts, const Strides &strides) {
    using index_t = typename E::index_type;
    using promoted = decltype(+index_t{});
    if constexpr (std::is_signed_v<promoted>) {
        index_t span = 1;
        for (std::size_t i = 0; i < E::rank() && exts.extent(i); ++i) {
            const auto last = exts.extent(i) - 1;
            const auto room =
                std::numeric_limits<promoted>::max() - (span > 0 ? span : 0);
            if (strides[i] && last > room / strides[i]) {
                throw std::length_error("Empty span exceeds index range.");
            }
            span = static_cast<index_t>(span + last * strides[i]);
        }
    }
}

// Dense and default layout_stride mappings can have zero pitches outside
// an empty axis. Keep the existing positive strides, which already form
// a chain ending at that axis. Append the missing pitches as a disjoint
// chain, restarting at one after each additional zero-length dimension.
template <class Layout, auto Axes = std::array<std::size_t, 0>{}, class E,
          class Strides>
constexpr void complete_empty_strides(const E &exts, Strides &strides) {
    using index_t = typename E::index_type;
    constexpr auto rank = E::rank();
    // Restore pitches in source order, even when a transpose moves two
    // large axes separated by an empty axis next to one another.
    constexpr auto destination = [] {
        std::array<std::size_t, E::rank()> dst{};
        for (std::size_t i = 0; i < E::rank(); ++i)
            dst[Axes.empty() ? i : Axes[i]] = i;
        return dst;
    }();
    auto prev = rank;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto axis = destination[left_order_v<Layout> ? i : rank - 1 - i];
        if (strides[axis] != 0)
            continue;
        if (prev == rank || exts.extent(prev) == 0) {
            strides[axis] = 1;
        } else {
            const auto width = exts.extent(prev);
            if (strides[prev] > std::numeric_limits<index_t>::max() / width) {
                throw std::length_error("Empty stride exceeds index range.");
            }
            strides[axis] = strides[prev] * width;
        }
        prev = axis;
    }
    check_empty_span(exts, strides);
}

} // namespace detail

template <typename ElementType, typename Extents,
          typename LayoutPolicy = stdex::layout_right,
          typename Container =
              std::conditional_t<std::is_same_v<ElementType, bool>, bool_buffer,
                                 std::vector<ElementType>>>
class mdarray : public stdex_proposed::mdarray<ElementType, Extents,
                                               LayoutPolicy, Container> {
  public:
    using base_type =
        stdex_proposed::mdarray<ElementType, Extents, LayoutPolicy, Container>;

    using container_type = typename base_type::container_type;
    using extents_type = typename base_type::extents_type;

  private:
    using index_t = typename extents_type::index_type;
    static_assert(
        extents_type::rank_dynamic() != 0 ||
            detail::checked_size<std::size_t, LayoutPolicy>(extents_type{}) <=
                static_cast<std::uintmax_t>(
                    std::numeric_limits<index_t>::max()),
        "Static tensor size exceeds the index range.");

    // Let the ordinary copy operations handle std::ref and std::cref of
    // this exact type. The forwarding overloads expect a shape or mapping.
    template <typename T>
    static constexpr bool same_owner =
        std::same_as<std::remove_cvref_t<std::unwrap_ref_decay_t<T>>, mdarray>;

    // Unary + unwraps integral_constant without first narrowing to index_t.
    template <typename Size> static constexpr index_t dimension(Size size) {
        const auto n = +size;
        if constexpr (std::is_signed_v<decltype(n)>) {
            if (n < 0) {
                throw std::invalid_argument("Negative extent.");
            }
        }
        if constexpr (std::is_floating_point_v<decltype(n)>) {
            if (!integer_castable<index_t>(n)) {
                throw std::length_error("Extent exceeds the index range.");
            }
            // A nonzero subnormal is fractional even when DAZ makes it
            // compare equal to zero. Keep both signs of actual zero valid.
            if (detail::subnormal(n) || static_cast<index_t>(n) != n) {
                throw std::invalid_argument("Fractional extent.");
            }
        } else if (static_cast<std::uintmax_t>(n) >
                   static_cast<std::uintmax_t>(
                       std::numeric_limits<index_t>::max())) {
            throw std::length_error("Extent exceeds the index range.");
        }
        return static_cast<index_t>(n);
    }

    template <typename... Sizes>
    static constexpr extents_type dimensions(Sizes... sizes) {
        const std::array<index_t, sizeof...(Sizes)> axes{dimension(sizes)...};
        if constexpr (sizeof...(Sizes) == extents_type::rank()) {
            for (std::size_t i = 0; i < axes.size(); ++i) {
                const auto fixed = extents_type::static_extent(i);
                if (fixed != dyn &&
                    fixed != static_cast<std::size_t>(axes[i])) {
                    throw std::invalid_argument("Static extent mismatch.");
                }
            }
        }
        return extents_type(axes);
    }

    template <typename Shape>
    static constexpr extents_type shape_of(const Shape &shape) {
        if constexpr (std::same_as<Shape, extents_type>) {
            return shape;
        } else if constexpr (requires { shape.extent(0); }) {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return dimensions(shape.extent(I)...);
            }(std::make_index_sequence<extents_type::rank()>{});
        } else if constexpr (requires { shape[0]; }) {
            // An implicitly convertible std::array/span holds dynamic axes.
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return dimensions(shape[I]...);
            }(std::make_index_sequence<extents_type::rank_dynamic()>{});
        } else {
            return shape;
        }
    }

    // Check the actual container. The source of a conversion can have a
    // different length (e.g. a null-terminated array) or no size at all.
    template <typename T>
    static constexpr bool too_small(const T &arg, std::size_t required) {
        if constexpr (std::same_as<T, container_type>) {
            return arg.size() < required;
        }
        return false;
    }

    using mapping_t = typename base_type::mapping_type;
    static constexpr bool dense =
        std::same_as<LayoutPolicy, stdex::layout_right> ||
        std::same_as<LayoutPolicy, stdex::layout_left>;
    static constexpr bool padded = requires { mapping_t::padding_value; };

    // Kokkos needs both the full padded product and every stride to fit,
    // even if the last row's unused padding is absent from the buffer.
    template <typename Shape>
    static constexpr std::size_t padded_storage(const extents_type &exts,
                                                const Shape &shape) {
        constexpr auto rank = extents_type::rank();
        constexpr bool left = detail::left_order_v<LayoutPolicy>;
        constexpr auto limit =
            static_cast<std::size_t>(std::numeric_limits<index_t>::max());
        constexpr auto padding = mapping_t::padding_value;
        constexpr auto inner = left ? 0 : rank - 1;
        const auto width = static_cast<std::size_t>(exts.extent(inner));
        auto pitch = width;
        if constexpr (padding == dyn) {
            if constexpr (requires { shape.stride(0); }) {
                pitch = dimension(shape.stride(left ? 1 : rank - 2));
            }
        } else if constexpr (padding == 0) {
            pitch = 0;
        } else if (const auto rem = width % padding) {
            if (padding - rem > limit - width) {
                throw std::length_error(
                    "Padded stride exceeds the index range.");
            }
            pitch += padding - rem;
        }
        if (pitch < width) {
            throw std::invalid_argument(
                "Padded stride is shorter than its axis.");
        }

        if constexpr (requires { shape.stride(0); }) {
            if (shape.stride(inner) != 1) {
                throw std::invalid_argument("Incompatible padded strides.");
            }
        }
        auto product = pitch;
        for (std::size_t i = 1; i < rank; ++i) {
            const auto axis = left ? i : rank - 1 - i;
            if constexpr (requires { shape.stride(0); }) {
                if (static_cast<std::size_t>(dimension(shape.stride(axis))) !=
                    product) {
                    throw std::invalid_argument("Incompatible padded strides.");
                }
            }
            const auto n = static_cast<std::size_t>(exts.extent(axis));
            if (n && product > limit / n) {
                throw std::length_error("Padded size exceeds the index range.");
            }
            product *= n;
        }
        if (product == 0) {
            if constexpr (!left) {
                // mdspan 5.3 computes the span in forward order. A zero
                // can hide an overflow in a prefix or a suffix.
                auto prefix = pitch;
                for (std::size_t i = 0; i < inner; ++i) {
                    const auto n = static_cast<std::size_t>(exts.extent(i));
                    if (n && prefix > limit / n) {
                        throw std::length_error("Padded prefix exceeds range.");
                    }
                    prefix *= n;
                }
                if (!width) {
                    (void)detail::checked_size<index_t, stdex::layout_left>(
                        exts);
                }
            }
            return 0;
        }
        // mdspan 5.3 adds width before subtracting pitch. Protect the
        // signed intermediate even when the final span would fit.
        using promoted = decltype(+index_t{});
        if constexpr (std::is_signed_v<promoted>) {
            if (product > std::numeric_limits<promoted>::max() - width) {
                throw std::length_error(
                    "Padded span calculation exceeds range.");
            }
        }
        return product - pitch + width;
    }

    template <typename M>
    static constexpr bool convert_stride =
        std::same_as<LayoutPolicy, stdex::layout_stride> &&
        extents_type::rank() > 0 &&
        !std::same_as<std::remove_cvref_t<M>, mapping_t> &&
        requires(const M &m) {
            m.required_span_size();
            m.stride(0);
        };

    template <typename A>
    static constexpr bool owner = requires(const A &a) {
        a.container();
        a.mapping();
    };

    // A temporary owner cannot keep a span alive. Moving an existing
    // span is fine because the lifetime of its elements is independent.
    static constexpr bool borrowed_storage =
        std::ranges::enable_borrowed_range<container_type>;

    template <typename Source>
    static constexpr bool safe_storage =
        !borrowed_storage || std::is_lvalue_reference_v<Source> ||
        std::is_reference_v<std::unwrap_ref_decay_t<Source>> ||
        std::ranges::enable_borrowed_range<std::remove_cvref_t<Source>>;

    template <typename Alloc>
    static constexpr bool allocator_arg =
        std::uses_allocator_v<container_type, const Alloc &>;

    // Perform implicit storage conversions once, before checking the
    // mapping. Keep the original value category for ordinary containers.
    template <typename T> static constexpr decltype(auto) storage_arg(T &&arg) {
        using source_t = std::remove_cvref_t<T>;
        using unwrapped_t = std::unwrap_reference_t<source_t>;
        if constexpr (std::same_as<source_t, container_type> ||
                      allocator_arg<T> ||
                      !std::is_convertible_v<T &&, container_type>) {
            return std::forward<T>(arg);
        } else if constexpr (std::same_as<std::remove_cvref_t<unwrapped_t>,
                                          container_type>) {
            return arg.get();
        } else {
            container_type storage = std::forward<T>(arg);
            return storage;
        }
    }

    // A deleted forwarding overload cannot deduce a braced source. Check
    // the source inside the braces, before implicit conversion to a span
    // erases the difference between a live array and an owning temporary.
    struct borrowed_values {
        container_type storage;

        constexpr borrowed_values() = default;

        template <typename Source>
            requires(safe_storage<Source> &&
                     std::is_convertible_v<Source &&, container_type>)
        constexpr borrowed_values(Source &&src)
            : storage(storage_arg(std::forward<Source>(src))) {}

        // Retain implicit {first, count} and {first, last} construction.
        static void accept(container_type);

        template <typename It, typename End>
            requires requires(It first, End last) { accept({first, last}); }
        constexpr borrowed_values(It first, End last) : storage(first, last) {}

        // Keep list narrowing checks at the call site for literal counts.
        template <typename It>
            requires requires(It first, std::size_t n) { accept({first, n}); }
        constexpr borrowed_values(It first, std::size_t n)
            : storage(first, n) {}
    };

    using values_arg =
        std::conditional_t<borrowed_storage, borrowed_values, container_type>;

    // These bindings matched the original values-first parameters exactly.
    // A mutable lvalue instead preferred the shape-first forwarding reference.
    template <typename T>
    static constexpr bool exact_borrowed_values =
        borrowed_storage && (std::same_as<T, const container_type &> ||
                             std::same_as<T, container_type>);

    static constexpr decltype(auto) unwrap_values(auto &&arg) {
        if constexpr (borrowed_storage) {
            return (std::forward<decltype(arg)>(arg).storage);
        } else {
            return std::forward<decltype(arg)>(arg);
        }
    }

    template <typename A>
    static constexpr bool can_transfer_storage =
        std::is_rvalue_reference_v<A &&> && requires(A &src) {
            src.mapping();
            { src.container() } -> std::same_as<container_type &>;
        };

    template <typename Shape>
    static constexpr std::size_t required_storage(const Shape &shape) {
        constexpr bool mapped = requires { shape.required_span_size(); };
        const auto exts = [&] {
            if constexpr (mapped) {
                return shape_of(shape.extents());
            } else {
                return shape_of(shape);
            }
        }();
        const auto count = detail::checked_size<index_t, LayoutPolicy>(exts);
        if constexpr (padded && extents_type::rank() > 1) {
            return padded_storage(exts, shape);
        } else if constexpr (dense || padded) {
            if constexpr (mapped && extents_type::rank() > 0 &&
                          !std::same_as<Shape, mapping_t>) {
                // A converting mdarray copies physical storage verbatim.
                // Require identical offsets before it can discard the strides.
                const mapping_t expected(exts);
                for (std::size_t i = 0; i < extents_type::rank(); ++i) {
                    if (dimension(shape.stride(i)) != expected.stride(i)) {
                        throw std::invalid_argument(
                            "Incompatible dense strides.");
                    }
                }
            }
            return count;
        } else if constexpr (mapped) {
            if constexpr (convert_stride<Shape>) {
                // A singleton or empty axis can hide stride narrowing.
                for (std::size_t i = 0; i < extents_type::rank(); ++i) {
                    if (dimension(shape.stride(i)) == 0 && count != 0) {
                        throw std::invalid_argument("Nonpositive stride.");
                    }
                }
                if (count == 0) {
                    return 0;
                }
            } else if constexpr (extents_type::rank() > 1 &&
                                 std::same_as<LayoutPolicy,
                                              stdex::layout_stride>) {
                if (count == 0)
                    detail::check_empty_span(exts, shape.strides());
            }
            return dimension(shape.required_span_size());
        } else {
            return dimension(mapping_t(exts).required_span_size());
        }
    }

    template <typename M>
    static constexpr mapping_t empty_mapping(const M &map) {
        constexpr auto rank = extents_type::rank();
        const auto exts = shape_of(map.extents());
        std::array<index_t, rank> strides{};
        for (std::size_t i = 0; i < rank; ++i)
            strides[i] = dimension(map.stride(i));
        detail::complete_empty_strides<typename M::layout_type>(exts, strides);
        return mapping_t(exts, strides);
    }

    // Validate before Kokkos can allocate or take ownership of the buffer.
    template <typename Shape, typename... Args>
    static constexpr decltype(auto) checked(Shape &&shape, Args &&...args) {
        [[maybe_unused]] const auto required = required_storage(shape);
        if ((too_small(args, required) || ...)) {
            throw std::length_error("Insufficient tensor storage.");
        }
        if constexpr (requires { std::tuple_size<container_type>::value; }) {
            if (required > std::tuple_size_v<container_type>) {
                throw std::length_error("Insufficient static storage.");
            }
        }
        if constexpr (convert_stride<Shape>) {
            return required == 0 ? empty_mapping(shape) : mapping_t(shape);
        } else {
            return std::forward<Shape>(shape);
        }
    }

    struct normalized_args {};

    template <typename Shape, typename... Args>
    constexpr mdarray(normalized_args, Shape &&shape, Args &&...args)
        : base_type(checked(std::forward<Shape>(shape), args...),
                    std::forward<Args>(args)...) {}

    // Validate the source before an explicit fixed-span conversion and
    // the result before passing it to Kokkos. Keep ordinary copies direct.
    template <typename Source, typename... Args>
    static constexpr decltype(auto) converted_storage(const Source &source,
                                                      const Args &...args) {
        const auto &src = source.container();
        if constexpr (sizeof...(Args) == 0 &&
                      std::same_as<typename Source::container_type,
                                   container_type>) {
            return (src);
        } else {
            constexpr auto n = detail::fixed_span_size<container_type>;
            if constexpr (n != std::dynamic_extent) {
                if (src.size() != n) {
                    throw std::length_error("Incompatible fixed span size.");
                }
            }
            container_type storage(src, args...);
            if (storage.size() < required_storage(source.mapping())) {
                throw std::length_error("Insufficient converted storage.");
            }
            return storage;
        }
    }

    static constexpr auto checked_default() {
        if constexpr (std::same_as<LayoutPolicy, stdex::layout_stride>) {
            // Only default construction synthesizes row-major strides.
            // Check the suffix products before Kokkos stores them in index_t.
            (void)detail::checked_size<index_t, stdex::layout_right, false>(
                extents_type{});
            return checked(mapping_t{});
        } else {
            return checked(extents_type{});
        }
    }

    // Preserve the original default constructor (including noexcept) when
    // the implied shape passes the same checks as explicit construction.
    static constexpr bool valid_default = [] {
        if constexpr (dense || padded ||
                      std::same_as<LayoutPolicy, stdex::layout_stride>) {
            return requires {
                typename std::bool_constant<(checked_default(), true)>;
            };
        }
        return true;
    }();

    template <class A, class Element, class Pointer>
    static constexpr bool usable_accessor =
        requires(const mapping_t &map, const A &a) {
            requires std::same_as<typename A::element_type, Element>;
            typename A::reference;
            typename A::data_handle_type;
            typename A::offset_policy;
            mdspan<Element, Extents, LayoutPolicy, A>(std::declval<Pointer>(),
                                                      map, a);
        };

  public:
    constexpr mdarray()
        requires(valid_default)
    = default;
    constexpr mdarray()
        requires(!valid_default)
        : mdarray(checked_default()) {}
    constexpr mdarray(const mdarray &) = default;
    constexpr mdarray(mdarray &&) = default;

    constexpr mdarray &operator=(const mdarray &) = default;
    constexpr mdarray &operator=(mdarray &&) = default;

    // Kokkos permits a temporary owner to convert to a view. Cover both
    // member calls and conversions to compatible extents or layouts.
    // A deleted const && overload blocks the const & fallback on rvalues.
    template <class T, class E, class L, class A>
        requires std::is_convertible_v<typename base_type::mdspan_type,
                                       mdspan<T, E, L, A>>
    constexpr operator mdspan<T, E, L, A>() & {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires std::is_convertible_v<typename base_type::const_mdspan_type,
                                       mdspan<T, E, L, A>>
    constexpr operator mdspan<T, E, L, A>() const & {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires(borrowed_storage &&
                 std::is_convertible_v<typename base_type::mdspan_type,
                                       mdspan<T, E, L, A>>)
    constexpr operator mdspan<T, E, L, A>() && {
        return this->to_mdspan();
    }

    template <class T, class E, class L, class A>
        requires(!borrowed_storage)
    operator mdspan<T, E, L, A>() const && = delete;

    template <class A = stdex::default_accessor<ElementType>>
        requires usable_accessor<A, ElementType, typename base_type::pointer>
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) & {
        return mdspan<ElementType, Extents, LayoutPolicy, A>(
            this->data(), this->mapping(), a);
    }

    template <class A = stdex::default_accessor<const ElementType>>
        requires usable_accessor<A, const ElementType,
                                 typename base_type::const_pointer>
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) const & {
        return mdspan<const ElementType, Extents, LayoutPolicy, A>(
            this->data(), this->mapping(), a);
    }

    template <class A = stdex::default_accessor<ElementType>>
        requires(borrowed_storage &&
                 usable_accessor<A, ElementType, typename base_type::pointer>)
    [[nodiscard]] constexpr auto to_mdspan(const A &a = {}) && {
        return this->to_mdspan(a);
    }

    template <class A = stdex::default_accessor<const ElementType>>
        requires(!borrowed_storage)
    void to_mdspan(const A & = {}) const && = delete;

    // ADL must see the same lifetime rules as the member functions. In
    // particular, a const lvalue reference by itself also binds temporaries.
    [[nodiscard]] friend constexpr auto to_mdspan(mdarray &a) {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_mdspan(const mdarray &a) {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_mdspan(mdarray &&a)
        requires(borrowed_storage)
    {
        return a.to_mdspan();
    }
    friend void to_mdspan(const mdarray &&)
        requires(!borrowed_storage)
    = delete;

    [[nodiscard]] friend constexpr auto to_const_mdspan(const mdarray &a) {
        return a.to_mdspan();
    }
    friend void to_const_mdspan(const mdarray &&)
        requires(!borrowed_storage)
    = delete;

    [[nodiscard]] friend constexpr auto to_output_mdspan(mdarray &a)
        requires(!std::is_const_v<ElementType>)
    {
        return a.to_mdspan();
    }
    [[nodiscard]] friend constexpr auto to_output_mdspan(mdarray &&a)
        requires(borrowed_storage && !std::is_const_v<ElementType>)
    {
        return a.to_mdspan();
    }

    // An inherited base assignment can implicitly convert the source mapping
    // before validation. Check the original axes and span before any move.
    template <typename Other>
        requires(!same_owner<Other> &&
                 std::is_assignable_v<base_type &, Other &&> &&
                 (!owner<Other> || can_transfer_storage<Other> ||
                  std::is_constructible_v<mdarray, Other &&>))
    constexpr mdarray &operator=(Other &&src) {
        if constexpr (can_transfer_storage<Other>) {
            // Kokkos's converting constructor takes const&, even for rvalues.
            const mapping_t map(checked(src.mapping(), src.container()));
            base_type::operator=(base_type(map, std::move(src.container())));
        } else if constexpr (owner<Other>) {
            base_type::operator=(mdarray(src));
        } else {
            // Includes assignment from an extents or mapping object.
            base_type::operator=(checked(std::forward<Other>(src)));
        }
        return *this;
    }

    // Storage may include padding or a caller-supplied spare tail. Its length
    // need not even fit index_t, whereas the logical size was checked above.
    [[nodiscard]] constexpr index_t size() const noexcept {
        std::size_t count = 1;
        for (std::size_t i = 0; i < extents_type::rank(); ++i) {
            count *= static_cast<std::size_t>(this->extent(i));
        }
        return static_cast<index_t>(count);
    }

    // List initialization sequences mapping validation before storage
    // conversion. The original mapping can have zero strides on empty axes.
    template <typename Shape, typename... Args>
        requires(owner<Shape> && !(sizeof...(Args) == 0 && same_owner<Shape>) &&
                 (std::is_lvalue_reference_v<Shape> ||
                  safe_storage<
                      typename std::remove_cvref_t<Shape>::container_type>) &&
                 (allocator_arg<Args> && ...) &&
                 std::is_constructible_v<base_type, Shape &&, Args && ...> &&
                 requires(const std::remove_reference_t<Shape> &s,
                          const Args &...args) {
                     container_type(s.container(), args...);
                 })
    constexpr explicit mdarray(Shape &&shape, Args &&...args)
        : base_type{mapping_t(checked(shape.mapping(), shape.container())),
                    converted_storage(shape, args...)} {}

    template <typename Shape, typename... Args>
        requires(
            !owner<Shape> && (safe_storage<Args> && ...) &&
            // A fixed span can also encode extents. Don't let the
            // borrowed_values conversion reverse the arguments. Keep
            // shape first if both are exact (including delegation).
            !(exact_borrowed_values<Shape> && sizeof...(Args) == 1 &&
              (!exact_borrowed_values<Args> && ...) &&
              std::is_constructible_v<base_type, Args && ..., Shape &&>) &&
            (sizeof...(Args) != 2 ||
             allocator_arg<std::tuple_element_t<1, std::tuple<Args...>>>) &&
            !(sizeof...(Args) == 0 && same_owner<Shape>) &&
            !(std::is_convertible_v<Shape, index_t> &&
              (std::is_convertible_v<Args, index_t> && ...)) &&
            std::is_constructible_v<base_type, Shape &&, Args && ...>)
    constexpr explicit mdarray(Shape &&shape, Args &&...args)
        : mdarray(normalized_args{}, std::forward<Shape>(shape),
                  storage_arg(std::forward<Args>(args))...) {}

    template <typename... Sizes>
        requires(sizeof...(Sizes) > 0 &&
                 (std::is_convertible_v<Sizes, index_t> && ...) &&
                 std::is_constructible_v<base_type, Sizes...> &&
                 std::is_constructible_v<extents_type, Sizes...> &&
                 std::is_constructible_v<base_type, extents_type>)
    constexpr explicit mdarray(Sizes... sizes)
        : mdarray(dimensions(sizes...)) {}

    // Keep mdtensor's values-first syntax. mdspan 5.3 takes the shape
    // before the container and no longer accepts trailing dimensions.
    template <typename Shape, typename... Alloc>
        requires((allocator_arg<Alloc> && ...) &&
                 std::is_constructible_v<base_type, Shape &&,
                                         const container_type &, Alloc && ...>)
    constexpr explicit mdarray(const values_arg &values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), unwrap_values(values),
                  std::forward<Alloc>(alloc)...) {}

    template <typename Shape, typename... Alloc>
        requires((allocator_arg<Alloc> && ...) &&
                 std::is_constructible_v<base_type, Shape &&, container_type &&,
                                         Alloc && ...>)
    constexpr explicit mdarray(values_arg &&values, Shape &&shape,
                               Alloc &&...alloc)
        : mdarray(std::forward<Shape>(shape), unwrap_values(std::move(values)),
                  std::forward<Alloc>(alloc)...) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type,
                                    const container_type &>)
    constexpr explicit mdarray(const values_arg &values, Sizes... sizes)
        : mdarray(dimensions(sizes...), unwrap_values(values)) {}

    template <typename... Sizes>
        requires(
            (std::is_convertible_v<Sizes, typename base_type::index_type> &&
             ...) &&
            std::is_constructible_v<extents_type, Sizes...> &&
            std::is_constructible_v<base_type, extents_type, container_type &&>)
    constexpr explicit mdarray(values_arg &&values, Sizes... sizes)
        : mdarray(dimensions(sizes...), unwrap_values(std::move(values))) {}
};

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/core/base/type/kokkos.hpp

namespace mdtensor::core {

///////////////////////////////////////////////////////////////////////
///////// arithmetic concepts /////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

template <typename T>
concept bool_c = std::is_same_v<std::remove_cvref_t<T>, bool>;

template <typename T>
concept integral_c = std::is_integral_v<std::remove_cvref_t<T>>;

template <typename T>
concept floating_c = std::is_floating_point_v<std::remove_cvref_t<T>>;

template <typename T>
concept arithmetic = std::is_arithmetic_v<T>;

template <typename T>
concept arithmetic_c = arithmetic<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// nullopt_t concept ///////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_nullopt_impl : std::false_type {};

template <> struct is_nullopt_impl<std::nullopt_t> : std::true_type {};

template <typename T> struct is_nullopt_t : is_nullopt_impl<T> {};

template <typename T> constexpr bool is_nullopt_t_v = is_nullopt_t<T>::value;

} // namespace detail

template <typename T>
concept nullopt_t_c = detail::is_nullopt_t_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// integer_sequence concept ////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_integer_sequence_impl : std::false_type {};

template <typename T, T... Ints>
struct is_integer_sequence_impl<std::integer_sequence<T, Ints...>>
    : std::true_type {};

template <typename T>
struct is_integer_sequence : is_integer_sequence_impl<T> {};

template <typename T>
constexpr bool is_integer_sequence_v = is_integer_sequence<T>::value;

} // namespace detail

template <typename T>
concept integer_sequence_c =
    detail::is_integer_sequence_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// extents concept /////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_extents_impl : std::false_type {};

template <typename IndexType, std::size_t... Extents>
struct is_extents_impl<extents<IndexType, Extents...>> : std::true_type {};

// NOTE: stdex::detail::__is_extents is not used for godbolt test compatibility
template <typename T> struct is_extents : is_extents_impl<T> {};

template <typename T> constexpr bool is_extents_v = is_extents<T>::value;

} // namespace detail

template <typename T>
concept extents_c = detail::is_extents_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// mdspan concept //////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_mdspan_impl : std::false_type {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename AccessorType>
struct is_mdspan_impl<
    mdspan<ElementType, ExtentsType, LayoutType, AccessorType>>
    : std::true_type {};

template <typename T> struct is_mdspan : is_mdspan_impl<T> {};

template <typename T> constexpr bool is_mdspan_v = is_mdspan<T>::value;

} // namespace detail

template <typename T>
concept mdspan_c = detail::is_mdspan_v<std::remove_cvref_t<T>>;

///////////////////////////////////////////////////////////////////////
///////// mdarray concept //////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

namespace detail {

template <typename T> struct is_mdarray_impl : std::false_type {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename ContainerType>
struct is_mdarray_impl<
    mdarray<ElementType, ExtentsType, LayoutType, ContainerType>>
    : std::true_type {};

template <typename T> struct is_mdarray : is_mdarray_impl<T> {};

template <typename T> constexpr bool is_mdarray_v = is_mdarray<T>::value;

} // namespace detail

template <typename T>
concept mdarray_c = detail::is_mdarray_v<std::remove_cvref_t<T>>;

template <typename T>
concept md_c = mdarray_c<T> || mdspan_c<T>;

template <typename T>
concept integral_md_c =
    md_c<T> && integral_c<typename std::remove_cvref_t<T>::value_type>;

template <typename T>
concept floating_md_c =
    md_c<T> && floating_c<typename std::remove_cvref_t<T>::value_type>;

template <typename T>
concept arithmetic_md_c =
    md_c<T> && arithmetic_c<typename std::remove_cvref_t<T>::value_type>;

///////////////////////////////////////////////////////////////////////
///////// mixed concept ///////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////

template <typename T>
concept arithmetic_or_nullopt_t_c = arithmetic_c<T> || nullopt_t_c<T>;

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/type/concept.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/type/promote_type.hpp
/**
 * @file
 * @brief Numpy-like type promotion for arithmetic types
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <type_traits>

namespace mdtensor::core {
namespace detail {

template <typename T> constexpr bool is_bool_v = std::is_same_v<T, bool>;

template <typename T>
constexpr bool is_non_bool_integral_v = std::is_integral_v<T> && !is_bool_v<T>;

template <typename T>
constexpr bool is_non_bool_unsigned_integral_v =
    is_non_bool_integral_v<T> && std::is_unsigned_v<T>;

template <typename T>
constexpr bool is_non_bool_signed_integral_v =
    is_non_bool_integral_v<T> && std::is_signed_v<T>;

template <std::size_t size> struct signed_by_size;

template <> struct signed_by_size<1> {
    using type = std::int8_t;
};

template <> struct signed_by_size<2> {
    using type = std::int16_t;
};

template <> struct signed_by_size<4> {
    using type = std::int32_t;
};

template <> struct signed_by_size<8> {
    using type = std::int64_t;
};

template <typename... Ts> struct promote_type_impl;

template <typename T>
    requires(std::is_arithmetic_v<T>)
struct promote_type_impl<T> {
    using type = T;
};

template <typename B1, typename B2>
    requires(is_bool_v<B1> && is_bool_v<B2>)
struct promote_type_impl<B1, B2> {
    // bool + bool -> bool
    using type = bool;
};

template <typename B, typename I>
    requires(is_bool_v<B> && is_non_bool_integral_v<I>)
struct promote_type_impl<B, I> {
    using type = I;
};

template <typename I, typename B>
    requires(is_non_bool_integral_v<I> && is_bool_v<B>)
struct promote_type_impl<I, B> : promote_type_impl<B, I> {};

template <typename I1, typename I2>
    requires(is_non_bool_integral_v<I1> && is_non_bool_integral_v<I2> &&
             std::is_signed_v<I1> == std::is_signed_v<I2>)
struct promote_type_impl<I1, I2> {
    // Preserve the wider dtype for same-sign integer pairs such as
    // uint8 + uint16, which C++ would otherwise promote to int.
    using common_t = std::common_type_t<I1, I2>;
    using wider_t = std::conditional_t<(sizeof(I1) > sizeof(I2)), I1, I2>;
    using type = std::conditional_t<(sizeof(I1) != sizeof(I2) &&
                                     sizeof(common_t) > sizeof(wider_t)),
                                    wider_t, common_t>;
};

template <typename S, typename U>
    requires(is_non_bool_signed_integral_v<S> &&
             is_non_bool_unsigned_integral_v<U> && sizeof(U) <= 4)
struct promote_type_impl<S, U> {
    // when one signed and one unsigned type are provided,
    // use a signed type with size at least twice the size of the unsigned type
    using type =
        std::conditional_t<(sizeof(S) >= sizeof(U) * 2), S,
                           typename signed_by_size<sizeof(U) * 2>::type>;
};

template <typename S, typename U>
    requires(is_non_bool_signed_integral_v<S> &&
             is_non_bool_unsigned_integral_v<U> && sizeof(U) > 4)
struct promote_type_impl<S, U> {
    // No wider signed integer is available for a 64-bit unsigned input.
    using type = double;
};

template <typename U, typename S>
    requires(is_non_bool_unsigned_integral_v<U> &&
             is_non_bool_signed_integral_v<S>)
struct promote_type_impl<U, S> : promote_type_impl<S, U> {};

template <typename I, typename F>
    requires(std::is_integral_v<I> && std::is_floating_point_v<F>)
struct promote_type_impl<I, F> {
    // bool/int8/uint8/int16/uint16 + float       -> float
    // int32/uint32/int64/uint64    + float       -> double
    // any integral                 + double      -> double
    // any integral                 + long double -> long double
    static constexpr bool promote_float_to_double =
        std::is_same_v<F, float> &&
        (std::numeric_limits<I>::digits > std::numeric_limits<float>::digits);

  public:
    using type = std::conditional_t<promote_float_to_double, double, F>;
};

template <typename F, typename I>
    requires(std::is_floating_point_v<F> && std::is_integral_v<I>)
struct promote_type_impl<F, I> : promote_type_impl<I, F> {};

template <typename F1, typename F2>
    requires(std::is_floating_point_v<F1> && std::is_floating_point_v<F2>)
struct promote_type_impl<F1, F2> {
    using type = std::common_type_t<F1, F2>;
};

// NumPy evaluates each original operand against the floating loop. Folding
// int16 and uint16 first would manufacture an int32 and widen float to double.
template <typename T1, typename T2, typename... Ts>
    requires(sizeof...(Ts) > 0 &&
             (std::is_floating_point_v<T1> || std::is_floating_point_v<T2> ||
              (std::is_floating_point_v<Ts> || ...)))
struct promote_type_impl<T1, T2, Ts...> {
    template <typename T>
    using real_t = typename promote_type_impl<float, T>::type;

    using type = std::common_type_t<real_t<T1>, real_t<T2>, real_t<Ts>...>;
};

template <typename T1, typename T2, typename... Ts>
    requires(sizeof...(Ts) > 0 && std::is_integral_v<T1> &&
             std::is_integral_v<T2> && (std::is_integral_v<Ts> && ...))
struct promote_type_impl<T1, T2, Ts...> {
    using type =
        typename promote_type_impl<typename promote_type_impl<T1, T2>::type,
                                   Ts...>::type;
};

} // namespace detail

// NOTE: promote_type_t follows numpy's type promotion rules
template <typename... Ts>
    requires(sizeof...(Ts) > 0 &&
             (std::is_arithmetic_v<std::remove_cvref_t<Ts>> && ...))
using promote_type_t =
    typename detail::promote_type_impl<std::remove_cvref_t<Ts>...>::type;

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/type/promote_type.hpp

namespace mdtensor::core {

enum class Backend {
    AUTO,   // Automatically select backend based on input types and sizes
    NATIVE, // Native mdtensor implementation
    SIMD,   // SIMD parallelization

#ifdef MDTENSOR_USE_OPENMP
    OPENMP, // CPU multi-processing with OpenMP
#endif
};

enum class Accuracy { FAST, BALANCED, ACCURATE };

// Only algorithm and dispatch choices travel with a computation. The caller
// can promise disjoint storage for a particular output, never for a policy.
template <Accuracy A = Accuracy::BALANCED, Backend B = Backend::AUTO>
struct Policy final {
    static_assert(A == Accuracy::FAST || A == Accuracy::BALANCED ||
                  A == Accuracy::ACCURATE);
    static_assert(B == Backend::AUTO || B == Backend::NATIVE ||
                  B == Backend::SIMD
#ifdef MDTENSOR_USE_OPENMP
                  || B == Backend::OPENMP
#endif
    );
    static constexpr Accuracy accuracy = A;
    static constexpr Backend backend = B;

    template <Backend Next> [[nodiscard]] constexpr auto on() const noexcept {
        return Policy<A, Next>{};
    }

    template <Accuracy Next>
    [[nodiscard]] constexpr auto with_accuracy() const noexcept {
        return Policy<Next, B>{};
    }
};

namespace detail {
template <class> inline constexpr bool is_policy = false;
template <Accuracy A, Backend B>
inline constexpr bool is_policy<Policy<A, B>> = true;
} // namespace detail

template <typename T>
concept policy_c = detail::is_policy<std::remove_cvref_t<T>>;

enum class AliasMode {
    AUTO,        // Preserve inputs when a write could change a later read.
    NO_ALIAS,    // Skip alias checks and input snapshots.
    ALWAYS_COPY, // Snapshot all arithmetic inputs before broadcasting.
};

enum class CopyMode {
    TRUE,  // CopyMode the input tensor to a new tensor
    FALSE, // Do not copy the input tensor; return a view of the input tensor
    AUTO,  // Automatically determine whether to copy or not based on input
};

} // namespace mdtensor::core

namespace mdtensor {

using core::Accuracy;
using core::Policy;

namespace exec {
inline constexpr Policy<> default_policy{};
inline constexpr Policy<Accuracy::ACCURATE> accurate{};
inline constexpr Policy<Accuracy::BALANCED> balanced{};
inline constexpr Policy<Accuracy::FAST> fast{};
inline constexpr auto native = default_policy.on<core::Backend::NATIVE>();
inline constexpr auto simd = default_policy.on<core::Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
inline constexpr auto openmp = default_policy.on<core::Backend::OPENMP>();
#endif
} // namespace exec

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/core/base/type/type.hpp

//BEGIN_FILE_INCLUDE: mdtensor/core/base/alias.hpp
/**
 * @file
 * @brief Compile-time input/output overlap policies for a single operation.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/base/extents.hpp
/**
 * @file
 * @brief Extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/base/comparison.hpp
/**
 * @file
 * @brief Comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <utility>


namespace mdtensor::core {

namespace detail {

// Signed magnitude ordering preserves subnormals even when comparisons
// are folded into a hardware min/max instruction. Both zeros share a
// key, and unordered operands fail all three ordered predicates.
template <class T, class Compare>
constexpr bool fp_compare(T a, T b, Compare compare) noexcept {
    if constexpr (binary_float<T>) {
        constexpr auto infinity =
            fp_magnitude(std::numeric_limits<T>::infinity());
        const auto key = [](T x) {
            using S = std::make_signed_t<fp_uint<T>>;
            const auto n = static_cast<S>(fp_magnitude(x));
            return fp_negative(x) ? -n : n;
        };
        return fp_magnitude(a) <= infinity && fp_magnitude(b) <= infinity &&
               compare(key(a), key(b));
    } else {
        return compare(a, b);
    }
}

} // namespace detail

// NumPy compares integer pairs without losing signedness or precision.
// A floating operand selects the promoted floating dtype for both inputs,
// including its rounding of large integers.
[[nodiscard]] constexpr bool cmp_equal(const arithmetic_c auto &in1,
                                       const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a == b; });
    }
}

[[nodiscard]] constexpr bool
cmp_not_equal(const arithmetic_c auto &in1,
              const arithmetic_c auto &in2) noexcept {
    return !cmp_equal(in1, in2);
}

[[nodiscard]] constexpr bool cmp_less(const arithmetic_c auto &in1,
                                      const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a < b; });
    }
}

[[nodiscard]] constexpr bool
cmp_less_equal(const arithmetic_c auto &in1,
               const arithmetic_c auto &in2) noexcept {
    if constexpr (integral_c<decltype(in1)> && integral_c<decltype(in2)>) {
        return std::cmp_less_equal(+in1, +in2);

    } else {
        using real_t = promote_type_t<decltype(in1), decltype(in2)>;
        return detail::fp_compare(detail::fp_cast<real_t>(in1),
                                  detail::fp_cast<real_t>(in2),
                                  [](auto a, auto b) { return a <= b; });
    }
}

[[nodiscard]] constexpr bool
cmp_greater(const arithmetic_c auto &in1,
            const arithmetic_c auto &in2) noexcept {
    return cmp_less(in2, in1);
}

[[nodiscard]] constexpr bool
cmp_greater_equal(const arithmetic_c auto &in1,
                  const arithmetic_c auto &in2) noexcept {
    return cmp_less_equal(in2, in1);
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/comparison.hpp

namespace mdtensor::core {

[[nodiscard]] constexpr auto to_extents(const extents_c auto &shape) noexcept {
    return shape;
}

template <std::integral value_t>
    requires(!bool_c<value_t>)
[[nodiscard]] constexpr auto to_extents(const value_t &shape) {
    if constexpr (std::is_signed_v<value_t>) {
        if (shape < 0) {
            throw std::invalid_argument("shape must be non-negative");
        }
    }

    using index_t = std::make_unsigned_t<value_t>;

    return dextents<index_t, 1>{static_cast<index_t>(shape)};
}

template <class T>
concept shape_c = requires(const T &shape) { core::to_extents(shape); };

// A derived shape can combine individually small axes into a much larger
// dense result. Keep its static dimensions, widening only the index type.
template <std::size_t Rank, typename... Indices>
using derived_index_t = std::conditional_t<
    (Rank > 1 && std::numeric_limits<std::common_type_t<Indices...>>::digits <
                     std::numeric_limits<std::size_t>::digits),
    std::size_t, std::common_type_t<Indices...>>;

template <extents_c in_t>
[[nodiscard]] constexpr std::size_t extents_size(const in_t &in) {
    return detail::checked_size<std::size_t>(in);
}

template <extents_c first_t, extents_c... rest_t>
[[nodiscard]] consteval bool is_always_different_extents() noexcept {
    using base_t = std::remove_cvref_t<first_t>;

    if constexpr (((base_t::rank() != std::remove_cvref_t<rest_t>::rank()) ||
                   ...)) {
        return true;

    } else {
        for (std::size_t i = 0; i < base_t::rank(); i++) {
            std::size_t known = dyn;

            for (auto n : {base_t::static_extent(i),
                           std::remove_cvref_t<rest_t>::static_extent(i)...}) {
                if (n == dyn) {
                    continue;

                } else if (known != dyn && known != n) {
                    return true;
                }

                known = n;
            }
        }

        return false;
    }
}

template <extents_c... ins_t>
    requires(sizeof...(ins_t) > 0)
[[nodiscard]] consteval bool is_always_same_extents() noexcept {
    constexpr bool all_static =
        ((std::remove_cvref_t<ins_t>::rank_dynamic() == 0) && ...);

    return sizeof...(ins_t) == 1 ||
           (all_static && !is_always_different_extents<ins_t...>());
}

template <extents_c first_t, extents_c... rest_t>
[[nodiscard]] constexpr bool is_same_extents(const first_t &first,
                                             const rest_t &...rest) noexcept {
    if constexpr (((first_t::rank() != rest_t::rank()) || ...)) {
        return false;

    } else {
        for (std::size_t i = 0; i < first_t::rank(); i++) {
            if (!(cmp_equal(first.extent(i), rest.extent(i)) && ...)) {
                return false;
            }
        }

        return true;
    }
}

template <extents_c... ins_t>
    requires(sizeof...(ins_t) > 0)
constexpr void assert_same_extents(const ins_t &...ins) noexcept(
    is_always_same_extents<ins_t...>()) {
    static_assert(!is_always_different_extents<ins_t...>());

    if constexpr (!is_always_same_extents<ins_t...>()) {
        if (!is_same_extents(ins...)) {
            throw std::invalid_argument("Extents must match.");
        }
    }
}

template <std::size_t offset, std::size_t rank, extents_c in_t>
    requires(offset <= in_t::rank() && rank <= in_t::rank() - offset)
[[nodiscard]] constexpr auto slice_extents(const in_t &in) noexcept {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return extents<typename in_t::index_type,
                       in_t::static_extent(offset + Is)...>{
            in.extent(offset + Is)...};
    }(std::make_index_sequence<rank>{});
}

template <std::size_t rank, extents_c in_t>
    requires(rank <= in_t::rank())
[[nodiscard]] constexpr auto slice_extents_from_left(const in_t &in) noexcept {
    return slice_extents<0, rank>(in);
}

template <std::size_t rank, extents_c in_t>
    requires(rank <= in_t::rank())
[[nodiscard]] constexpr auto slice_extents_from_right(const in_t &in) noexcept {
    return slice_extents<in_t::rank() - rank, rank>(in);
}

template <std::size_t offset, std::size_t rank, extents_c in_t>
using slice_extents_type_t =
    decltype(slice_extents<offset, rank>(std::declval<in_t>()));

template <std::size_t rank, extents_c in_t>
using slice_extents_from_left_t =
    decltype(slice_extents_from_left<rank>(std::declval<in_t>()));

template <std::size_t rank, extents_c in_t>
using slice_extents_from_right_t =
    decltype(slice_extents_from_right<rank>(std::declval<in_t>()));

template <extents_c in1_t, extents_c in2_t, extents_c... rest_t>
[[nodiscard]] constexpr auto compose_extents(const in1_t &in1, const in2_t &in2,
                                             const rest_t &...rest) noexcept {
    using index_t =
        derived_index_t<in1_t::rank() + in2_t::rank(),
                        typename in1_t::index_type, typename in2_t::index_type>;

    const auto cexts =
        [&]<std::size_t... Is, std::size_t... Js>(std::index_sequence<Is...>,
                                                  std::index_sequence<Js...>) {
            return extents<index_t, in1_t::static_extent(Is)...,
                           in2_t::static_extent(Js)...>{
                static_cast<index_t>(in1.extent(Is))...,
                static_cast<index_t>(in2.extent(Js))...};
        }(std::make_index_sequence<in1_t::rank()>{},
          std::make_index_sequence<in2_t::rank()>{});

    if constexpr (sizeof...(rest_t) == 0) {
        return cexts;

    } else {
        return compose_extents(cexts, rest...);
    }
}

namespace detail {

template <extents_c in_t>
[[nodiscard]] constexpr auto
expand_extents_dims_impl(const in_t &in, std::index_sequence<>) noexcept {
    return in;
}

template <extents_c in_t, std::size_t axis, std::size_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims_impl(const in_t &in,
                         std::index_sequence<axis, axes...>) noexcept {
    using unit_t = extents<typename in_t::index_type, 1>;

    const auto expanded =
        compose_extents(slice_extents_from_left<axis>(in), unit_t{},
                        slice_extents_from_right<in_t::rank() - axis>(in));

    return expand_extents_dims_impl(expanded, std::index_sequence<axes...>{});
}

template <std::integral index_t>
[[nodiscard]] constexpr std::size_t normalize_index(const index_t &index,
                                                    const std::size_t &bound) {
    if (index >= 0 && cmp_less_equal(index, bound)) {
        return static_cast<std::size_t>(index);
    }

    if constexpr (std::is_signed_v<index_t>) {
        if (index < 0) {
            const auto distance = -(index + 1);

            if (cmp_less_equal(distance, bound)) {
                return bound - static_cast<std::size_t>(distance);
            }
        }
    }

    throw std::out_of_range("Index " + std::to_string(index) +
                            " is out of range for inclusive bound " +
                            std::to_string(bound) + ".");
}

} // namespace detail

template <std::integral index_t>
[[nodiscard]] constexpr index_t bounding_index(const index_t &index,
                                               const std::size_t &bound) {
    const auto normalized = detail::normalize_index(index, bound);

    if (cmp_greater(normalized, std::numeric_limits<index_t>::max())) {
        throw std::out_of_range("Normalized index does not fit in index_t.");
    }

    return static_cast<index_t>(normalized);
}

template <std::integral value_t, value_t... values, typename compare_t>
[[nodiscard]] consteval auto
get_sorted_array(std::integer_sequence<value_t, values...>,
                 compare_t compare) noexcept {
    auto arr = std::array<value_t, sizeof...(values)>{values...};
    std::sort(arr.begin(), arr.end(), compare);
    return arr;
}

template <std::size_t rank, std::integral value_t, value_t... axes,
          typename compare_t>
[[nodiscard]] consteval auto
get_sorted_axes(std::integer_sequence<value_t, axes...>,
                compare_t compare) noexcept {
    static_assert(rank > 0 || sizeof...(axes) == 0);

    constexpr auto normalized =
        std::index_sequence<detail::normalize_index(axes, rank - 1)...>{};

    constexpr auto ordered = get_sorted_array(normalized, std::less<>{});

    static_assert(std::adjacent_find(ordered.begin(), ordered.end()) ==
                      ordered.end(),
                  "Duplicate axes are not allowed.");

    if constexpr (std::same_as<compare_t, std::less<>>) {
        return ordered;

    } else {
        return get_sorted_array(normalized, compare);
    }
}

template <extents_c in_t, std::integral value_t, value_t... axes>
[[nodiscard]] constexpr auto
expand_extents_dims(const in_t &in,
                    std::integer_sequence<value_t, axes...> dims) noexcept {
    constexpr auto sorted =
        get_sorted_axes<in_t::rank() + sizeof...(axes)>(dims, std::less<>{});

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return detail::expand_extents_dims_impl(
            in, std::index_sequence<sorted[Is]...>{});
    }(std::make_index_sequence<sizeof...(axes)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/extents.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/mdspan.hpp
/**
 * @file
 * @brief Mdspan utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

namespace detail {

// A view can outlive a temporary wrapper only if its elements have an
// independent lifetime. Match the storage rule of mdarray::to_mdspan() &&.
template <typename T> inline constexpr bool borrowed_wrapper = false;

template <typename T, typename E, typename L, typename C>
inline constexpr bool borrowed_wrapper<mdarray<T, E, L, C>> =
    std::ranges::enable_borrowed_range<C>;

// A selector is never a scalar. An adapter returning an owner instead of
// a view can leave a dangling input or redirect writes to a temporary.
template <class T>
concept view_source =
    !policy_c<T> && (!requires(T &x) { x.to_mdspan(); } ||
                     requires(T &x) { { x.to_mdspan() } -> mdspan_c; });

template <typename T>
concept borrowed_source =
    view_source<T> && (std::is_lvalue_reference_v<T> || mdspan_c<T> ||
                       borrowed_wrapper<std::remove_cvref_t<T>>);

// Eager operations may use views of temporaries until the call returns.
// Function objects keep these helpers out of argument-dependent lookup,
// so unqualified calls cannot bypass the public lifetime constraints.
struct to_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&io) const;
};
struct to_const_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&in) const;
};
struct to_output_mdspan_fn {
    [[nodiscard]] constexpr auto operator()(auto &&out) const;
};

} // namespace detail

// Keep eager callables separate from the hidden friends of mdarray.
// Qualified core calls still see these objects, while ADL ignores them.
inline namespace eager {
inline constexpr detail::to_mdspan_fn to_mdspan{};
inline constexpr detail::to_const_mdspan_fn to_const_mdspan{};
inline constexpr detail::to_output_mdspan_fn to_output_mdspan{};
} // namespace eager

constexpr auto detail::to_mdspan_fn::operator()(auto &&io) const {
    if constexpr (mdspan_c<decltype(io)>) {
        // If the input is already an mdspan, just return it as-is
        return std::forward<decltype(io)>(io);

    } else if constexpr (requires { io.to_mdspan(); }) {
        // If the input has a to_mdspan() member function, call it
        return io.to_mdspan();

    } else {
        // If the input is not an mdspan,
        // create a new mdspan that points to the input data
        using element_t = std::remove_reference_t<decltype(io)>;
        using extents_t = extents<std::uint8_t>;

        return mdspan<element_t, extents_t>{std::addressof(io), extents_t{}};
    }
}

namespace detail {

// Identify a proxy's implicit arithmetic conversion without evaluating it,
// invoking an overloaded unary + or rounding integral proxies through double.
// Narrow integral types take the usual integral promotions.
struct proxy_result {
    static int type(int);
    static unsigned type(unsigned);
    static long type(long);
    static unsigned long type(unsigned long);
    static long long type(long long);
    static unsigned long long type(unsigned long long);
    static float type(float);
    static double type(double);
    static long double type(long double);
};

// A declared integer element must already be representable. Explicit copy
// conversions to a different destination dtype have a separate modulo policy.
template <typename T, typename Ref>
[[nodiscard]] constexpr T declared_value(Ref &&x) {
    if constexpr (!arithmetic_c<Ref> && arithmetic_c<T> &&
                  requires { proxy_result::type(std::forward<Ref>(x)); }) {
        using source = decltype(proxy_result::type(std::forward<Ref>(x)));
        const source value = std::forward<Ref>(x);
        return declared_value<T>(value);
    } else if constexpr (floating_c<Ref> && arithmetic_c<T>) {
        if constexpr (bool_c<T>)
            return truth(x);
        else if constexpr (integral_c<T>)
            return checked_integer_cast<T>(x);
        else
            return fp_cast<T>(x);
    } else {
        return std::forward<Ref>(x);
    }
}

template <class A>
inline constexpr bool stable_offset =
    std::same_as<typename A::offset_policy, A> ||
    std::same_as<typename A::offset_policy,
                 stdex::default_accessor<typename A::element_type>>;

// Accessors need not provide a const rebind. Delegate indexing and handle
// offsets to the original policy, including its state on sliced views.
template <typename Accessor> struct read_only_accessor {
    using element_type = const typename Accessor::element_type;
    using data_handle_type = typename Accessor::data_handle_type;
    using offset_policy = read_only_accessor<typename Accessor::offset_policy>;
    // Materialize proxy results instead of returning a dangling reference.
    using reference =
        std::conditional_t<std::same_as<typename Accessor::reference,
                                        typename Accessor::element_type &>,
                           element_type &, std::remove_cv_t<element_type>>;

    // A slice can introduce a floating proxy even if the original accessor
    // returns an integer. An unknown chain of offset policies needs the same
    // preflight as a checked read on the original view.
    static constexpr bool checks_integer =
        integral_c<element_type> && !bool_c<element_type> &&
        (!stable_offset<Accessor> || requires {
            {
                proxy_result::type(std::declval<typename Accessor::reference>())
            } -> std::floating_point;
        });

    [[no_unique_address]] Accessor base;

    constexpr explicit read_only_accessor(const Accessor &a) : base(a) {}

    template <typename Other>
        requires std::constructible_from<Accessor, const Other &>
    constexpr read_only_accessor(const read_only_accessor<Other> &a)
        : base(a.base) {}

    constexpr reference access(data_handle_type p, std::size_t i) const {
        if constexpr (std::is_reference_v<reference>)
            return base.access(p, i);
        else
            return declared_value<reference>(base.access(p, i));
    }

    constexpr auto offset(data_handle_type p, std::size_t i) const {
        return base.offset(p, i);
    }
};

template <class A> inline constexpr bool is_read_only_accessor = false;
template <class A>
inline constexpr bool is_read_only_accessor<read_only_accessor<A>> = true;

template <class V>
concept checked_integer_input =
    requires { requires V::accessor_type::checks_integer; };

// Public borrowed views and arbitrary batch callbacks retain the reference
// type of an already const view. Built-ins normalize proxies and wider reads
// before promotion or overlap staging, but only on a selected access.
template <bool Kernel = false>
[[nodiscard]] constexpr auto const_view(auto &&in) {
    const auto view = to_mdspan(std::forward<decltype(in)>(in));
    using view_t = std::remove_cvref_t<decltype(view)>;
    using element_t = typename view_t::element_type;
    using accessor_t = typename view_t::accessor_type;

    using source_t = std::remove_cvref_t<typename view_t::reference>;
    // A matching top-level reference alone says nothing about a subview.
    // Wrap changing policies once so every slice normalizes its own reads.
    constexpr bool stable =
        std::same_as<source_t, typename view_t::value_type> &&
        stable_offset<accessor_t>;
    if constexpr (std::is_const_v<element_t> &&
                  (!Kernel || !arithmetic_c<element_t> || stable ||
                   is_read_only_accessor<accessor_t>)) {
        return view;

    } else {
        using const_accessor_t = std::conditional_t<
            std::same_as<accessor_t, stdex::default_accessor<element_t>>,
            stdex::default_accessor<const element_t>,
            detail::read_only_accessor<accessor_t>>;

        return mdspan<const element_t, typename view_t::extents_type,
                      typename view_t::layout_type, const_accessor_t>{
            view.data_handle(), view.mapping(),
            const_accessor_t{view.accessor()}};
    }
}

} // namespace detail

constexpr auto detail::to_const_mdspan_fn::operator()(auto &&in) const {
    return detail::const_view<true>(std::forward<decltype(in)>(in));
}

// Arithmetic kernels write through a real mutable reference. A read-by-value
// accessor can have a non-const element_type but has no writable destination.
template <typename T>
concept writable_reference_c =
    std::same_as<typename std::remove_cvref_t<T>::reference,
                 typename std::remove_cvref_t<T>::value_type &>;

constexpr auto detail::to_output_mdspan_fn::operator()(auto &&out) const {
    using view_t = decltype(to_mdspan(out));
    static_assert(writable_reference_c<view_t>,
                  "Output requires a mutable element reference.");
    if constexpr (mdspan_c<decltype(out)>) {

        // If the output is already an mdspan, just return it as-is
        return std::forward<decltype(out)>(out);

    } else {
        static_assert(detail::borrowed_source<decltype(out)>,
                      "Output owners and scalars must be passed as lvalues.");

        return to_mdspan(std::forward<decltype(out)>(out));
    }
}

template <mdspan_c io_t>
[[nodiscard]] constexpr decltype(auto) unwrap_scalar(io_t &&io) {
    using base_t = std::remove_cvref_t<io_t>;

    if constexpr (base_t::rank() == 0) {
        return std::forward<io_t>(io)();

    } else {
        return std::forward<io_t>(io);
    }
}

template <mdspan_c in_t>
[[nodiscard]] consteval bool is_always_c_contiguous() noexcept {
    return std::same_as<typename std::remove_cvref_t<in_t>::layout_type,
                        stdex::layout_right>;
}

template <mdspan_c in_t>
[[nodiscard]] constexpr bool is_c_contiguous(in_t &&in) {
    using base_t = std::remove_cvref_t<in_t>;

    if constexpr (base_t::rank() == 0) {
        return true;

    } else {
        // Empty tensors have no observable element ordering.
        const auto size = extents_size(in.extents());
        if (size == 0) {
            return true;
        }

        if (!in.is_unique() || !in.is_strided()) {
            return false;
        }

        if constexpr (requires { base_t::mapping_type::padding_value; }) {
            // Kokkos can report unused padding on a singleton axis as a
            // gap. Check the actual span, then the observable strides.
            if (static_cast<std::size_t>(in.mapping().required_span_size()) !=
                size) {
                return false;
            }
        } else if (!in.is_exhaustive()) {
            return false;
        }

        std::size_t expected_stride = 1;

        for (std::size_t i = base_t::rank(); i-- > 0;) {
            const std::size_t extent = static_cast<std::size_t>(in.extent(i));

            if (extent > 1 &&
                static_cast<std::size_t>(in.stride(i)) != expected_stride) {
                return false;
            }

            expected_stride *= extent;
        }

        return true;
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/mdspan.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/tensor.hpp
/**
 * @file
 * @brief Make tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

// TODO: develop tensor to wrapping class and support operations, iostream, etc.
template <typename value_t, extents_c extent_t>
using tensor = std::conditional_t<
    extent_t::rank() == 0, value_t,
    std::conditional_t<
        extent_t::rank_dynamic() == 0,
        core::mdarray<value_t, extent_t, stdex::layout_right,
                      std::array<value_t, core::extents_size(extent_t{})>>,
        core::mdarray<value_t, extent_t>>>;

template <typename value_t = double, extents_c exts_t>
[[nodiscard]] constexpr auto make_tensor(exts_t &&exts) {
    using base_t = std::remove_cvref_t<decltype(exts)>;

    if constexpr (base_t::rank() == 0) {
        return tensor<value_t, base_t>{};

    } else {
        return tensor<value_t, base_t>{std::forward<exts_t>(exts)};
    }
}

template <typename T>
concept integral_tensor_c = integral_c<T> || integral_md_c<T>;

template <typename T>
concept floating_tensor_c = floating_c<T> || floating_md_c<T>;

template <typename T>
concept arithmetic_tensor_c = arithmetic_c<T> || arithmetic_md_c<T>;

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/tensor.hpp

namespace mdtensor::core {

template <AliasMode Mode, mdspan_c View> struct alias_output {
    static_assert(Mode == AliasMode::AUTO || Mode == AliasMode::NO_ALIAS ||
                  Mode == AliasMode::ALWAYS_COPY);
    View view;

    constexpr alias_output() = default;

    constexpr explicit alias_output(const View &v) noexcept(
        std::is_nothrow_copy_constructible_v<View>)
        : view(v) {}

    constexpr alias_output(const alias_output &) = default;

    [[nodiscard]] constexpr View to_mdspan() const { return view; }

    [[nodiscard]] friend constexpr View to_mdspan(const alias_output &out) {
        return out.view;
    }
    [[nodiscard]] friend constexpr auto
    to_const_mdspan(const alias_output &out) {
        return core::to_const_mdspan(out.view);
    }
    [[nodiscard]] friend constexpr View
    to_output_mdspan(const alias_output &out)
        requires writable_reference_c<View>
    {
        return out.view;
    }

    template <arithmetic_tensor_c Src>
    constexpr View operator=(const Src &src) const;

    constexpr alias_output &operator=(const alias_output &) = delete;
};

namespace detail {

// An alias tag stores only a view of a previously validated destination.
template <AliasMode Mode, mdspan_c View>
inline constexpr bool borrowed_wrapper<alias_output<Mode, View>> = true;

template <typename T> struct output_policy {
    static constexpr bool tagged = false;
    static constexpr AliasMode mode = AliasMode::AUTO;
};

template <AliasMode Mode, mdspan_c View>
struct output_policy<alias_output<Mode, View>> {
    static constexpr bool tagged = true;
    static constexpr AliasMode mode = Mode;
};

} // namespace detail

template <typename T>
concept alias_output_c = detail::output_policy<std::remove_cvref_t<T>>::tagged;

namespace detail {

// Shape-only and view operations also accept non-arithmetic elements. Keep
// those types and adapters, but never interpret a selector as scalar data
// or silently strip an output policy. Explicit view extraction is separate.
template <class T>
concept data_operand = view_source<T> && !alias_output_c<T>;

template <class T>
concept borrowed_input = borrowed_source<T> && data_operand<T>;

} // namespace detail

template <AliasMode Mode, typename... Ts>
inline constexpr AliasMode combined_alias_mode_v = [] {
    static_assert(Mode == AliasMode::AUTO || Mode == AliasMode::NO_ALIAS ||
                  Mode == AliasMode::ALWAYS_COPY);
    constexpr auto has = [](AliasMode policy) {
        return Mode == policy ||
               ((detail::output_policy<std::remove_cvref_t<Ts>>::mode ==
                 policy) ||
                ...);
    };

    static_assert(!(has(AliasMode::NO_ALIAS) && has(AliasMode::ALWAYS_COPY)),
                  "Conflicting alias modes on the operation or its outputs.");

    if constexpr (has(AliasMode::NO_ALIAS)) {
        return AliasMode::NO_ALIAS;

    } else if constexpr (has(AliasMode::ALWAYS_COPY)) {
        return AliasMode::ALWAYS_COPY;

    } else {
        return AliasMode::AUTO;
    }
}();

template <typename T, AliasMode Mode = AliasMode::AUTO>
inline constexpr AliasMode alias_mode_v =
    nullopt_t_c<T> && Mode == AliasMode::AUTO ? AliasMode::NO_ALIAS
                                              : combined_alias_mode_v<Mode, T>;

template <typename T>
[[nodiscard]] constexpr decltype(auto)
forward_output(std::remove_reference_t<T> &out) {
    if constexpr (alias_output_c<T>) {
        return out.to_mdspan();

    } else {
        return std::forward<T>(out);
    }
}

template <typename T>
concept writable_view_source_c =
    detail::borrowed_source<T> &&
    (md_c<T> || arithmetic_c<T> || alias_output_c<T>) &&
    writable_reference_c<decltype(to_mdspan(std::declval<T>()))>;

// Extracting a writable view from a tag is fine. Retagging it could silently
// discard an explicitly requested alias policy.
template <typename T>
concept writable_output_c = !alias_output_c<T> && writable_view_source_c<T>;

} // namespace mdtensor::core

namespace mdtensor {

using AliasMode = core::AliasMode;

template <AliasMode Mode, typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto with_alias_mode(T &&out) {
    auto view = core::to_output_mdspan(std::forward<T>(out));
    return core::alias_output<Mode, decltype(view)>{view};
}

template <typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto noalias(T &&out) {
    return mdtensor::with_alias_mode<AliasMode::NO_ALIAS>(std::forward<T>(out));
}

template <typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto always_copy(T &&out) {
    return mdtensor::with_alias_mode<AliasMode::ALWAYS_COPY>(
        std::forward<T>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/core/base/alias.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/base/submdspan.hpp
/**
 * @file
 * @brief Submdspan utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <std::size_t start, std::size_t end>
using slice =
    stdex::extent_slice<std::integral_constant<std::size_t, start>,
                        std::integral_constant<std::size_t, end - start>,
                        std::integral_constant<std::size_t, 1>>;

[[nodiscard]] constexpr auto submdspan(detail::borrowed_source auto &&io,
                                       auto &&...slices) {
    return stdex::submdspan(to_mdspan(std::forward<decltype(io)>(io)),
                            std::forward<decltype(slices)>(slices)...);
}

template <std::size_t lspace = 0, std::size_t rspace = 0>
[[nodiscard]] constexpr auto
submdspan_with_space(detail::borrowed_source auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    return [&]<std::size_t... Is, std::size_t... Js>(
               std::index_sequence<Is...>, std::index_sequence<Js...>) {
        return submdspan(io_mds, ((void)Is, full_extent)...,
                         std::forward<decltype(slices)>(slices)...,
                         ((void)Js, full_extent)...);
    }(std::make_index_sequence<lspace>{}, std::make_index_sequence<rspace>{});
}

template <std::size_t lspace = 0>
[[nodiscard]] constexpr auto
submdspan_from_left(detail::borrowed_source auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    constexpr std::size_t rspace =
        decltype(io_mds)::rank() - (lspace + sizeof...(slices));

    return submdspan_with_space<lspace, rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

template <std::size_t rspace = 0>
[[nodiscard]] constexpr auto
submdspan_from_right(detail::borrowed_source auto &&io, auto &&...slices) {
    const auto io_mds = to_mdspan(std::forward<decltype(io)>(io));

    constexpr std::size_t lspace =
        decltype(io_mds)::rank() - (rspace + sizeof...(slices));

    return submdspan_with_space<lspace, rspace>(
        std::forward<decltype(io)>(io),
        std::forward<decltype(slices)>(slices)...);
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/base/submdspan.hpp
//END_FILE_INCLUDE: mdtensor/core/base/base.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/broadcast/broadcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/broadcast/bcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <array>

//BEGIN_FILE_INCLUDE: mdtensor/core/broadcast/bcast_extents.hpp
/**
 * @file
 * @brief Broadcast extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

template <std::size_t I, std::size_t brank, extents_c in_t>
[[nodiscard]] consteval std::size_t aligned_static_extent() noexcept {
    using base_t = std::remove_cvref_t<in_t>;

    constexpr std::size_t rank = base_t::rank();

    static_assert(I < brank, "Index I must be less than broadcast rank brank.");
    static_assert(rank <= brank,
                  "Input rank must be less than or equal to broadcast rank.");

    if constexpr (I < brank - rank) {
        return 1;

    } else {
        return base_t::static_extent(I - (brank - rank));
    }
}

template <std::size_t... Extents>
[[nodiscard]] consteval bool always_cannot_broadcast_static_extent() noexcept {
    static_assert(sizeof...(Extents) > 0,
                  "At least one extent must be provided for broadcasting.");

    if constexpr (((Extents == 1 || Extents == dyn) && ...)) {
        return false;

    } else {
        // select the broadcast extent candidate that is not 1 or dyn
        constexpr std::size_t bext_cand =
            std::max({((Extents != 1 && Extents != dyn) ? Extents : 0)...});

        return (!(Extents == bext_cand || Extents == 1 || Extents == dyn) ||
                ...);
    }
}

template <std::size_t... Extents>
[[nodiscard]] consteval std::size_t broadcast_static_extent() noexcept {
    static_assert(!always_cannot_broadcast_static_extent<Extents...>(),
                  "Incompatible static extents for broadcasting.");

    if constexpr (((Extents == 1 || Extents == dyn) && ...)) {
        // return dyn if any extent is dyn, else return 1
        return std::max({Extents...});

    } else {
        // select the broadcast extent candidate that is not 1 or dyn
        constexpr std::size_t bext =
            std::max({((Extents != 1 && Extents != dyn) ? Extents : 0)...});

        return bext;
    }
}

template <std::size_t I, std::size_t brank, extents_c in_t>
[[nodiscard]] constexpr auto aligned_extent(in_t &&in) noexcept {
    using base_t = std::remove_cvref_t<in_t>;
    using index_t = typename base_t::index_type;

    constexpr std::size_t rank = base_t::rank();

    static_assert(I < brank, "Index I must be less than broadcast rank brank.");
    static_assert(rank <= brank,
                  "Input rank must be less than or equal to broadcast rank.");

    if constexpr (I < brank - rank) {
        return index_t{1};

    } else {
        return in.extent(I - (brank - rank));
    }
}

template <typename index_t, std::convertible_to<index_t>... exts_t>
[[nodiscard]] constexpr index_t broadcast_extent(exts_t &&...exts) {
    static_assert(sizeof...(exts) > 0,
                  "At least one extent must be provided for broadcasting.");

    index_t bext = 1;

    for (const index_t &ext : {static_cast<index_t>(exts)...}) {
        if (ext == 1) {
            continue;

        } else if (bext == 1) {
            bext = ext;

        } else if (ext != bext) {
            throw std::invalid_argument(
                "Incompatible extents for broadcasting.");
        }
    }

    return bext;
}

} // namespace detail

template <extents_c... ins_t>
[[nodiscard]] consteval bool always_cannot_broadcast_extents() noexcept {
    if constexpr (sizeof...(ins_t) == 0) {
        return false;

    } else if constexpr (((std::remove_cvref_t<ins_t>::rank() == 0) && ...)) {
        return false;

    } else {
        constexpr std::size_t brank =
            std::max({std::remove_cvref_t<ins_t>::rank()...});

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto check_at = [&]<std::size_t I>() {
                return detail::always_cannot_broadcast_static_extent<
                    detail::aligned_static_extent<I, brank, ins_t>()...>();
            };

            return (check_at.template operator()<Is>() || ...);
        }(std::make_index_sequence<brank>{});
    }
}

template <extents_c... ins_t>
[[nodiscard]] constexpr auto broadcast_extents(ins_t &&...ins) {
    static_assert(sizeof...(ins) > 0,
                  "At least one extents must be provided for broadcasting.");

    constexpr std::size_t brank =
        std::max({std::remove_cvref_t<ins_t>::rank()...});
    using index_t =
        derived_index_t<brank,
                        typename std::remove_cvref_t<ins_t>::index_type...>;

    if constexpr (brank == 0) {
        return extents<index_t>{};

    } else {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto static_extent_at = [&]<std::size_t I>() {
                return detail::broadcast_static_extent<
                    detail::aligned_static_extent<I, brank, ins_t>()...>();
            };

            const auto extent_at = [&]<std::size_t I>() {
                return detail::broadcast_extent<index_t>(
                    detail::aligned_extent<I, brank>(
                        std::forward<ins_t>(ins))...);
            };

            return extents<index_t,
                           static_extent_at.template operator()<Is>()...> {
                extent_at.template operator()<Is>()...
            };
        }(std::make_index_sequence<brank>{});
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/broadcast/bcast_extents.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/broadcast/bcast_to.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/broadcast/layout_broadcast.hpp
/**
 * @file
 * @brief Read-only views with repeated axes.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>


namespace mdtensor::core::detail {

// layout_stride requires positive strides and promises uniqueness. In a
// broadcast view, zero strides repeat a unique (possibly padded) source.
// Only the remaining axes contribute to the physical span.
struct layout_broadcast {
    template <class Extents> class mapping {
      public:
        using extents_type = Extents;
        using index_type = typename Extents::index_type;
        using size_type = typename Extents::size_type;
        using rank_type = typename Extents::rank_type;
        using layout_type = layout_broadcast;
        using strides_type = std::array<index_type, Extents::rank()>;

        constexpr mapping() = default;
        constexpr mapping(const Extents &shape, const strides_type &strides)
            : shape_(shape), strides_(strides) {}

        // Alias snapshots retain the view type but own a packed copy.
        constexpr explicit mapping(
            const stdex::layout_right::mapping<Extents> &m)
            : shape_(m.extents()) {
            if constexpr (Extents::rank() > 0) {
                for (rank_type i = 0; i < Extents::rank(); ++i) {
                    strides_[i] = m.stride(i);
                }
            }
        }

        constexpr const Extents &extents() const noexcept { return shape_; }
        constexpr index_type stride(rank_type i) const noexcept {
            return strides_[i];
        }
        constexpr strides_type strides() const noexcept { return strides_; }

        template <class... I>
            requires(sizeof...(I) == Extents::rank())
        constexpr index_type operator()(I... indices) const noexcept {
            const strides_type coords{static_cast<index_type>(indices)...};
            index_type offset = 0;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                offset += coords[i] * strides_[i];
            }
            return offset;
        }

        constexpr index_type required_span_size() const noexcept {
            index_type n = 1;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (shape_.extent(i) == 0) {
                    return 0;
                }
                n += (shape_.extent(i) - 1) * strides_[i];
            }
            return n;
        }

        static constexpr bool is_always_unique() noexcept {
            return Extents::rank() == 0;
        }
        static constexpr bool is_always_exhaustive() noexcept {
            return Extents::rank() == 0;
        }
        static constexpr bool is_always_strided() noexcept { return true; }
        static constexpr bool is_strided() noexcept { return true; }

        constexpr bool is_unique() const noexcept {
            bool unique = true;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (shape_.extent(i) == 0) {
                    return true;
                }
                if (shape_.extent(i) > 1 && strides_[i] == 0) {
                    unique = false;
                }
            }
            return unique;
        }

        constexpr bool is_exhaustive() const noexcept {
            const auto span = required_span_size();
            if (span == 0) {
                return true;
            }
            index_type distinct = 1;
            for (rank_type i = 0; i < Extents::rank(); ++i) {
                if (strides_[i] != 0) {
                    distinct *= shape_.extent(i);
                }
            }
            return distinct == span;
        }

        constexpr bool operator==(const mapping &) const = default;

        // Kokkos submdspan passes canonical indices, full extents and
        // extent_slice objects. Keep static extents, including on subviews.
        template <class... Slice>
        friend constexpr auto submdspan_mapping(const mapping &m,
                                                Slice... slices) {
            auto shape = stdex::subextents(m.extents(), slices...);
            using result_t = mapping<decltype(shape)>;
            typename result_t::strides_type strides{};
            std::size_t offset = 0;

            if constexpr (sizeof...(Slice) > 0) {
                rank_type src = 0, dst = 0;
                bool at_end = false;
                const auto slice_axis = [&](const auto &s) {
                    using S = std::remove_cvref_t<decltype(s)>;
                    const auto pitch = static_cast<std::size_t>(m.stride(src));
                    index_type start = 0;
                    if constexpr (std::is_convertible_v<S, index_type>) {
                        start = static_cast<index_type>(s);
                    } else if constexpr (std::same_as<S,
                                                      stdex::full_extent_t>) {
                        strides[dst++] = m.stride(src);
                    } else {
                        start = static_cast<index_type>(s.offset);
                        strides[dst++] = static_cast<index_type>(
                            pitch * static_cast<std::size_t>(s.stride));
                    }
                    at_end |= start == m.extents().extent(src++);
                    offset += pitch * static_cast<std::size_t>(start);
                };
                (slice_axis(slices), ...);
                if (at_end) {
                    offset = static_cast<std::size_t>(m.required_span_size());
                }
            }

            return stdex::submdspan_mapping_result<result_t>{
                result_t{shape, strides}, offset};
        }

      private:
        [[no_unique_address]] Extents shape_{};
        strides_type strides_{};
    };
};

// A contiguous range along the innermost axis can yield a padded submdspan.
template <typename Layout> inline constexpr bool is_padded_layout_v = false;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_left_padded<P>> = true;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_right_padded<P>> = true;

template <typename Layout>
concept zero_origin_layout =
    std::same_as<Layout, stdex::layout_right> ||
    std::same_as<Layout, stdex::layout_left> ||
    std::same_as<Layout, stdex::layout_stride> ||
    std::same_as<Layout, layout_broadcast> || is_padded_layout_v<Layout>;

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/core/broadcast/layout_broadcast.hpp

namespace mdtensor::core {
namespace detail {

// Both reshape and broadcast_to use an unqualified call so user-defined
// shape adapters can supply to_extents by argument-dependent lookup.
template <class T>
concept view_shape = !policy_c<T> && !alias_output_c<T> && requires(T &&shape) {
    { to_extents(std::forward<T>(shape)) } -> extents_c;
};

// Strides and offsets must fit the index type of the broadcast view.
// A small target shape can still refer to a view with a large row pitch.
template <mdspan_c View, typename Index, std::size_t... Dims>
[[nodiscard]] constexpr auto
broadcast_mapping(const View &in, const extents<Index, Dims...> &shape) {
    constexpr auto rank = sizeof...(Dims);
    constexpr auto leading = rank - View::rank();
    using source_t =
        std::conditional_t<View::rank() == 0, Index, typename View::index_type>;
    using index_t = derived_index_t<rank, source_t, Index>;
    using shape_t = extents<index_t, Dims...>;
    (void)checked_size<index_t>(shape);

    // New leading axes and expanded singleton axes repeat the same element.
    std::array<index_t, rank> strides{};
    if constexpr (View::rank() > 0) {
        if constexpr (!std::same_as<typename View::layout_type,
                                    layout_broadcast>) {
            if (!in.is_strided() || !in.is_unique()) {
                throw std::invalid_argument(
                    "Broadcast source must have unique, strided storage.");
            }
        }
        static_assert(
            [] {
                for (std::size_t i = 0; i < View::rank(); i++) {
                    const auto src = View::static_extent(i);
                    const auto dst = shape_t::static_extent(leading + i);
                    if (src != dyn && dst != dyn && src != dst && src != 1) {
                        return false;
                    }
                }
                return true;
            }(),
            "Incompatible extents for broadcasting.");

        for (std::size_t i = 0; i < View::rank(); i++) {
            if (cmp_equal(in.extent(i), shape.extent(leading + i))) {
                strides[leading + i] = static_cast<index_t>(in.stride(i));
            } else if (in.extent(i) != 1) {
                throw std::invalid_argument(
                    "Incompatible extents for broadcasting.");
            }
        }
    }

    return layout_broadcast::mapping<shape_t>{shape_t{shape}, strides};
}

// A custom strided mapping can start at a nonzero offset. Fold it into the
// handle once, using the accessor's offset policy as submdspan does.
template <mdspan_c View, extents_c Shape>
[[nodiscard]] constexpr auto broadcast_handle(const View &in,
                                              const Shape &shape) {
    using index_t = typename View::index_type;
    using offset_t = typename View::accessor_type::offset_policy;
    using handle_t = typename offset_t::data_handle_type;

    // An empty view has no valid all-zero coordinate.
    for (std::size_t i = 0; i < Shape::rank(); i++) {
        if (shape.extent(i) == 0) {
            if constexpr (std::same_as<handle_t,
                                       typename View::data_handle_type>) {
                return in.data_handle();
            } else if constexpr (std::is_default_constructible_v<handle_t>) {
                return handle_t{};
            } else {
                return in.accessor().offset(in.data_handle(), 0);
            }
        }
    }

    const auto origin = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return in.mapping()((static_cast<void>(I), index_t{})...);
    }(std::make_index_sequence<View::rank()>{});
    return in.accessor().offset(in.data_handle(), origin);
}

// Replace the mapping while preserving the location of the first element.
// A custom mapping's origin must be consumed through the accessor exactly
// once, including when its offset policy has a different handle type.
template <mdspan_c View, typename Mapping>
[[nodiscard]] constexpr auto remap_view(const View &view,
                                        const Mapping &mapping) {
    using source_t = typename View::layout_type;
    using layout_t = typename Mapping::layout_type;
    using shape_t = typename Mapping::extents_type;
    using element_t = typename View::element_type;
    using accessor_t = typename View::accessor_type;

    if constexpr (zero_origin_layout<source_t>) {
        return mdspan<element_t, shape_t, layout_t, accessor_t>{
            view.data_handle(), mapping, view.accessor()};
    } else {
        using offset_t = typename accessor_t::offset_policy;
        return mdspan<element_t, shape_t, layout_t, offset_t>{
            broadcast_handle(view, mapping.extents()), mapping,
            offset_t{view.accessor()}};
    }
}

} // namespace detail

[[nodiscard]] constexpr auto broadcast_to(detail::borrowed_input auto &&in,
                                          detail::view_shape auto &&shape) {
    const auto in_mds = detail::const_view(std::forward<decltype(in)>(in));
    const auto exts = to_extents(std::forward<decltype(shape)>(shape));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    constexpr std::size_t org_rank = in_mds_t::rank();
    constexpr std::size_t new_rank = exts_t::rank();

    static_assert(org_rank <= new_rank, "Incompatible ranks for broadcasting.");

    if constexpr (is_always_same_extents<typename in_mds_t::extents_type,
                                         exts_t>()) {
        return in_mds; // change to const mdspan

    } else {
        return detail::remap_view(in_mds,
                                  detail::broadcast_mapping(in_mds, exts));
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/broadcast/bcast_to.hpp

namespace mdtensor::core {

template <std::size_t... uranks, extents_c... ios_t>
[[nodiscard]] consteval bool
always_cannot_get_broadcast_extents(std::index_sequence<uranks...>,
                                    std::type_identity<ios_t>...) noexcept {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");

    if constexpr (((std::remove_cvref_t<ios_t>::rank() < uranks) || ...)) {
        return true;

    } else {
        return always_cannot_broadcast_extents<slice_extents_from_left_t<
            std::remove_cvref_t<ios_t>::rank() - uranks, ios_t>...>();
    }
}

template <std::size_t... uranks, extents_c... ios_t>
[[nodiscard]] constexpr auto
get_broadcast_extents(std::index_sequence<uranks...>, ios_t &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");
    static_assert(((std::remove_cvref_t<ios_t>::rank() >= uranks) && ...),
                  "Input rank must be greater than or equal to urank.");

    return broadcast_extents(
        slice_extents_from_left<std::remove_cvref_t<ios_t>::rank() - uranks>(
            std::forward<ios_t>(ios))...);
}

template <std::size_t... uranks, mdspan_c... ios_t>
[[nodiscard]] constexpr auto
get_broadcast_extents(std::index_sequence<uranks...>, ios_t &&...ios) {
    return get_broadcast_extents(std::index_sequence<uranks...>{},
                                 ios.extents()...);
}

template <std::size_t... uranks, bool... bcast, typename... ios_t>
[[nodiscard]] consteval bool
always_cannot_broadcast(std::index_sequence<uranks...>,
                        std::integer_sequence<bool, bcast...>,
                        std::type_identity<ios_t>...) noexcept {
    static_assert(sizeof...(uranks) == sizeof...(ios_t),
                  "Number of uranks must match number of inputs.");

    static_assert(sizeof...(bcast) == sizeof...(ios_t),
                  "Number of bcast flags must match number of inputs.");

    return always_cannot_get_broadcast_extents(
        std::index_sequence<uranks...>{},
        std::type_identity<typename std::remove_cvref_t<decltype(to_mdspan(
            std::declval<ios_t>()))>::extents_type>{}...);
}

namespace detail {

// Merge trailing dimensions without constructing a mapping or reading any
// elements. A missing axis is a singleton, and 0 can broadcast with 1.
// Unknown lengths in a static check are validated again with actual shapes.
template <bool Static = false, bool... Input, extents_c... E>
[[nodiscard]] constexpr bool
compatible_shapes(std::integer_sequence<bool, Input...>, const E &...shapes) {
    constexpr auto rank = std::max({E::rank()...});
    if constexpr (((!Input && E::rank() != rank) || ...))
        return false;
    std::array<std::size_t, rank> merged{};
    std::array<bool, rank> fixed{};
    const auto merge = [&]<bool Read, class Shape>(const Shape &shape) {
        for (std::size_t i = 0; i < Shape::rank(); ++i) {
            const auto n = Static ? Shape::static_extent(i)
                                  : static_cast<std::size_t>(shape.extent(i));
            // Only readable lanes can expand from a singleton.
            if ((Static && n == dyn) || (Read && n == 1))
                continue;
            const auto axis = rank - Shape::rank() + i;
            if (fixed[axis] && merged[axis] != n)
                return false;
            merged[axis] = n;
            fixed[axis] = true;
        }
        return true;
    };
    return (merge.template operator()<Input>(shapes) && ...);
}

} // namespace detail

// ADL can expose this overload directly. Every returned view must also
// be safe to retain after the call, including writable output lanes.
template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr auto broadcast(std::index_sequence<uranks...>,
                                       std::integer_sequence<bool, bcast...>,
                                       detail::borrowed_source auto &&...ios)
    requires((!bcast || !alias_output_c<decltype(ios)>) && ...)
{
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(bcast) == sizeof...(ios));

    // calculate mdspans for inputs and outputs
    const auto ios_mds =
        std::make_tuple(to_mdspan(std::forward<decltype(ios)>(ios))...);

    // calculate broadcasted extents
    constexpr auto ur = std::array{uranks...};

    const auto bexts = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return get_broadcast_extents(std::index_sequence<ur[Is]...>{},
                                     std::get<Is>(ios_mds)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
    using bexts_t = std::remove_cvref_t<decltype(bexts)>;

    // calculate broadcasted mdspans
    constexpr auto bc = std::array{bcast...};

    return std::make_tuple(
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto get_broadcasted = [&]<std::size_t I>() {
                if constexpr (!bc[I]) {
                    // A writable view cannot expand to the batch shape.
                    // Its trailing kernel dimensions do not participate.
                    const auto &out = std::get<I>(ios_mds);
                    constexpr auto rank =
                        std::remove_cvref_t<decltype(out)>::rank() - ur[I];
                    assert_same_extents(
                        bexts, slice_extents_from_left<rank>(out.extents()));
                    return out;

                } else if constexpr (bexts_t::rank() == 0) {
                    // change to const mdspan without broadcasting
                    return detail::const_view(std::get<I>(ios_mds));

                } else {
                    // broadcast to const mdspan
                    return broadcast_to(
                        std::get<I>(ios_mds),
                        compose_extents(bexts,
                                        slice_extents_from_right<ur[I]>(
                                            std::get<I>(ios_mds).extents())));
                }
            };

            return std::make_tuple(
                get_broadcasted.template operator()<Is>()...);
        }(std::make_index_sequence<sizeof...(ios)>{}),
        bexts);
}

template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr bool
can_broadcast(std::index_sequence<uranks...>,
              std::integer_sequence<bool, bcast...>, auto &&...ios) {
    if constexpr (((decltype(to_mdspan(ios))::rank() < uranks) || ...)) {
        return false;
    } else {
        return detail::compatible_shapes(
            std::integer_sequence<bool, bcast...>{},
            slice_extents_from_left<decltype(to_mdspan(ios))::rank() - uranks>(
                to_mdspan(ios).extents())...);
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/broadcast/bcast.hpp
//END_FILE_INCLUDE: mdtensor/core/broadcast/broadcast.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/manipulation/manipulation.hpp
/**
 * @file
 * @brief Manipulation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/manipulation/expand_dims.hpp
/**
 * @file
 * @brief Expand dimensions utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/manipulation/view.hpp
/**
 * @file
 * @brief Lifetime and origin handling for non-owning tensor views.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core::detail {

template <auto Axes = std::array<std::size_t, 0>{}, mdspan_c View,
          extents_c Shape>
[[nodiscard]] constexpr auto
remap_strides(const View &view, const Shape &shape,
              std::array<typename Shape::index_type, Shape::rank()> strides) {
    // A permutation or singleton insertion must retain any repeated axes.
    using layout_t = std::conditional_t<
        std::same_as<typename View::layout_type, layout_broadcast>,
        layout_broadcast, stdex::layout_stride>;
    if constexpr (std::same_as<layout_t, stdex::layout_stride>) {
        if (!view.is_unique()) {
            throw std::invalid_argument(
                "A non-unique source cannot use layout_stride.");
        }
        if (view.empty())
            complete_empty_strides<typename View::layout_type, Axes>(shape,
                                                                     strides);
    }
    using mapping_t = typename layout_t::template mapping<Shape>;
    return remap_view(view, mapping_t{shape, strides});
}

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/core/manipulation/view.hpp

namespace mdtensor::core {
namespace detail {

template <mdspan_c View, extents_c Shape, typename Axes>
[[nodiscard]] constexpr auto
expand_strided_view(const View &view, const Shape &shape, Axes positions) {
    if (!view.is_strided()) {
        throw std::invalid_argument("expand_dims requires a strided view.");
    }

    constexpr auto inserted =
        get_sorted_axes<Shape::rank()>(positions, std::less<>{});
    std::array<typename Shape::index_type, Shape::rank()> strides{};
    std::size_t added = 0;
    for (std::size_t i = 0; i < strides.size(); ++i) {
        if (added < inserted.size() && inserted[added] == i) {
            // A singleton axis contributes no offset.
            strides[i] = 1;
            ++added;
        } else if constexpr (View::rank() > 0) {
            strides[i] = view.stride(i - added);
        }
    }

    return remap_strides(view, shape, strides);
}

} // namespace detail

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto
expand_dims(detail::borrowed_input auto &&in,
            std::integer_sequence<axes_t, axes...> positions) {
    const auto view = to_mdspan(std::forward<decltype(in)>(in));
    using view_t = decltype(view);
    using layout_t = typename view_t::layout_type;

    if constexpr (sizeof...(axes) == 0) {
        return view;
    } else {
        const auto shape = expand_extents_dims(view.extents(), positions);
        if constexpr (std::same_as<layout_t, stdex::layout_right> ||
                      std::same_as<layout_t, stdex::layout_left>) {
            using result_t = mdspan<typename view_t::element_type,
                                    std::remove_cv_t<decltype(shape)>, layout_t,
                                    typename view_t::accessor_type>;
            return result_t{view.data_handle(),
                            typename result_t::mapping_type{shape},
                            view.accessor()};
        } else {
            return detail::expand_strided_view(view, shape, positions);
        }
    }
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto expand_dims(detail::borrowed_input auto &&in) {
    return core::expand_dims(std::forward<decltype(in)>(in),
                             std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/manipulation/expand_dims.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/manipulation/reshape.hpp
/**
 * @file
 * @brief Reshape utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/tensor.hpp
/**
 * @file
 * @brief Tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/make_broadcasted_tensor.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/calc_type.hpp
/**
 * @file
 * @brief Calculation type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/common_value_type.hpp
/**
 * @file
 * @brief Numpy-like common type promotion for md-like types (mdspan, mdarray,
 * etc.)
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {
namespace detail {

//////////////////////////////////////////////////////////////////////
///////// unwrap_all /////////////////////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename T> struct unwrap_all;

template <typename T> struct unwrap_all_impl {
    using type = T;
};

template <typename T>
struct unwrap_all_impl<std::optional<T>> : unwrap_all<T> {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename AccessorType>
struct unwrap_all_impl<
    mdspan<ElementType, ExtentsType, LayoutType, AccessorType>>
    : unwrap_all<typename mdspan<ElementType, ExtentsType, LayoutType,
                                 AccessorType>::value_type> {};

template <typename ElementType, typename ExtentsType, typename LayoutType,
          typename ContainerType>
struct unwrap_all_impl<
    mdarray<ElementType, ExtentsType, LayoutType, ContainerType>>
    : unwrap_all<typename mdarray<ElementType, ExtentsType, LayoutType,
                                  ContainerType>::value_type> {};

template <typename T>
struct unwrap_all : unwrap_all_impl<std::remove_cvref_t<T>> {};

//////////////////////////////////////////////////////////////////////
/////////////// value_type_filter ////////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename... Ts> struct value_type_filter {};

template <> struct value_type_filter<> {
    using type = std::tuple<>;
};

template <typename T, typename... Ts> struct value_type_filter<T, Ts...> {
  private:
    using arg_t = typename unwrap_all<T>::type;
    using tail_t = typename value_type_filter<Ts...>::type;

  public:
    using type = std::conditional_t<nullopt_t_c<arg_t>, tail_t,
                                    decltype(std::tuple_cat(
                                        std::declval<std::tuple<arg_t>>(),
                                        std::declval<tail_t>()))>;
};

//////////////////////////////////////////////////////////////////////
/////////////// get_value_from_filter ////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename Tuple> struct get_value_from_filter {};

template <typename... Ts> struct get_value_from_filter<std::tuple<Ts...>> {
    using type = core::promote_type_t<std::remove_cvref_t<Ts>...>;
};

} // namespace detail

//////////////////////////////////////////////////////////////////////
/////////////// common_value_type_t //////////////////////////////////
//////////////////////////////////////////////////////////////////////

template <typename... Ts>
using common_value_type_t = typename detail::get_value_from_filter<
    typename detail::value_type_filter<Ts...>::type>::type;

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/ufunc/common_value_type.hpp

namespace mdtensor::core {
namespace detail {

template <typename dtype, typename... Ts> struct calc_type_impl;

template <typename dtype, typename... Ts>
    requires(!std::is_void_v<std::remove_cvref_t<dtype>>)
struct calc_type_impl<dtype, Ts...> {
    using type = std::remove_cvref_t<dtype>;
};

template <typename... Ts>
    requires(sizeof...(Ts) > 0)
struct calc_type_impl<void, Ts...> {
    using type = core::common_value_type_t<Ts...>;
};

} // namespace detail

template <typename dtype, typename... Ts>
using calc_type_t = detail::calc_type_impl<dtype, Ts...>::type;

template <typename dtype, typename... Ts>
using linalg_calc_type_t =
    std::conditional_t<bool_c<calc_type_t<dtype, Ts...>> ||
                           (std::is_void_v<dtype> &&
                            integral_c<calc_type_t<void, Ts...>> &&
                            (bool_c<calc_type_t<void, Ts>> || ...)),
                       double, calc_type_t<dtype, Ts...>>;

// True division uses double for integral input pairs, including small types.
template <typename dtype, typename L, typename R>
using divide_calc_type_t =
    std::conditional_t<integral_c<calc_type_t<dtype, L, R>>, double,
                       calc_type_t<dtype, L, R>>;

// Shift operations use an int8 loop for a pair of Boolean operands.
template <typename L, typename R>
using shift_calc_type_t =
    std::conditional_t<bool_c<calc_type_t<void, L, R>>, std::int8_t,
                       calc_type_t<void, L, R>>;

template <typename dtype, typename... Ts>
using signed_calc_type_t =
    promote_type_t<calc_type_t<dtype, Ts...>, std::int8_t>;

// Combine the original inputs with float. An explicit dtype bypasses those
// inputs, so the outer promotion also enforces the minimum floating type.
template <typename dtype, typename... Ts>
using floating_calc_type_t =
    promote_type_t<calc_type_t<dtype, float, Ts...>, float>;

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/calc_type.hpp

namespace mdtensor::core {

template <std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_broadcasted_extents(std::index_sequence<uranks...>,
                         uout_exts_t &&uout_exts, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);

    if constexpr (ins_num == 0) {
        return std::forward<uout_exts_t>(uout_exts);

    } else {
        // calculate broadcasted extents
        const auto bexts = get_broadcast_extents(
            std::index_sequence<uranks...>{},
            to_const_mdspan(std::forward<decltype(ins)>(ins))...);

        return compose_extents(bexts, std::forward<uout_exts_t>(uout_exts));
    }
}

template <typename dtype = void, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_broadcasted_tensor(std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                        auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);

    if constexpr (ins_num == 0) {
        return make_tensor<dtype>(std::forward<uout_exts_t>(uout_exts));

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts =
            make_broadcasted_extents(std::index_sequence<uranks...>{},
                                     std::forward<uout_exts_t>(uout_exts),
                                     std::forward<decltype(ins)>(ins)...);

        return make_tensor<value_t>(out_exts);
    }
}

template <typename dtype = void, extents_c uout_exts_t>
[[nodiscard]] constexpr auto make_broadcasted_tensor(uout_exts_t &&uout_exts,
                                                     auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_broadcasted_tensor<dtype>(
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, std::size_t... uranks>
[[nodiscard]] constexpr auto
make_broadcasted_tensors(std::index_sequence<uranks...>, auto &&uout_exts_tuple,
                         auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);
    constexpr std::size_t outs_num =
        std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

    if constexpr (ins_num == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<dtype>(std::get<Is>(uout_exts_tuple))...};
        }(std::make_index_sequence<outs_num>{});

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        // calculate broadcasted extents
        const auto bexts = get_broadcast_extents(
            std::index_sequence<uranks...>{},
            to_const_mdspan(std::forward<decltype(ins)>(ins))...);

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{make_tensor<value_t>(
                compose_extents(bexts, std::get<Is>(uout_exts_tuple)))...};
        }(std::make_index_sequence<outs_num>{});
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto make_broadcasted_tensors(auto &&uout_exts_tuple,
                                                      auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_broadcasted_tensors<dtype>(
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/make_broadcasted_tensor.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/make_reduced_tensor.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/ufunc.hpp
/**
 * @file
 * @brief Ufunc utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <concepts>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/batch.hpp
/**
 * @file
 * @brief Batch utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/overlap.hpp
/**
 * @file
 * @brief Preserve inputs that overlap a batch destination.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>


namespace mdtensor::core::detail {

// Only known strided layouts with ordinary accessors permit reasoning
// about the addresses from the data handle alone.
template <typename View>
concept direct_view =
    !std::is_volatile_v<typename View::element_type> &&
    std::same_as<typename View::accessor_type,
                 stdex::default_accessor<typename View::element_type>> &&
    zero_origin_layout<typename View::layout_type>;

enum class overlap_status { disjoint, overlap, unknown };

// Every reachable element lies in a block of width contiguous elements
// starting at a multiple of pitch. Ignore singleton and broadcast axes.
template <direct_view V>
[[nodiscard]] constexpr auto stride_blocks(const V &view) {
    std::size_t pitch = 0, width = 1;
    if constexpr (V::rank() > 0) {
        for (std::size_t i = 0; i < V::rank(); i++) {
            if (view.extent(i) <= 1 || view.stride(i) == 0) {
                continue;
            }
            const auto stride = static_cast<std::size_t>(view.stride(i));
            if (stride == 1) {
                width += static_cast<std::size_t>(view.extent(i)) - 1;
            } else {
                pitch = pitch == 0 ? stride : std::gcd(pitch, stride);
            }
        }
    }
    return std::pair{pitch, width};
}

// The second view starts delta elements inside the first view's span.
template <direct_view A, direct_view B>
[[nodiscard]] constexpr overlap_status strided_relation(const A &a, const B &b,
                                                        std::size_t delta) {
    if (delta == 0 || A::is_always_exhaustive()) {
        return overlap_status::overlap;
    }
    if constexpr (A::rank() == 1 && B::rank() == 1) {
        if (a.stride(0) > 0 && cmp_equal(a.stride(0), b.stride(0))) {
            return delta % static_cast<std::size_t>(a.stride(0)) == 0
                       ? overlap_status::overlap
                       : overlap_status::disjoint;
        }
    }

    // Test the two blocks modulo their common pitch. An intersection
    // modulo pitch is only a possibility for finite views.
    const auto [sa, wa] = stride_blocks(a);
    if (sa == 0) {
        // A single contiguous block, possibly repeated by broadcasting.
        return overlap_status::overlap;
    }
    const auto [sb, wb] = stride_blocks(b);
    const auto pitch = sa == sb ? sa : std::gcd(sa, sb);
    if (pitch > 1) {
        const auto offset = delta % pitch;
        if (offset >= wa && pitch - offset >= wb) {
            return overlap_status::disjoint;
        }
    }
    return overlap_status::unknown;
}

template <direct_view A, direct_view B>
[[nodiscard]] constexpr overlap_status span_relation(const A &a, const B &b) {
    const auto n = a.mapping().required_span_size();
    const auto m = b.mapping().required_span_size();
    if (n == 0 || m == 0) {
        return overlap_status::disjoint;
    }

    constexpr bool same_type =
        std::same_as<typename A::value_type, typename B::value_type>;
    const auto *p = a.data_handle();
    const auto *q = b.data_handle();
    if (std::is_constant_evaluated()) {
        // Only equality is defined for unrelated arrays at compile time.
        if constexpr (same_type) {
            for (typename A::index_type i = 0; i < n; i++) {
                if (p + i == q) {
                    return strided_relation(a, b, i);
                }
            }
            for (typename B::index_type i = 0; i < m; i++) {
                if (q + i == p) {
                    return strided_relation(b, a, i);
                }
            }
        }
        return overlap_status::disjoint;
    }

    const std::less<const void *> before;
    if (!before(p, q + m) || !before(q, p + n)) {
        return overlap_status::disjoint;
    }
    if constexpr (A::is_always_exhaustive() && B::is_always_exhaustive()) {
        return overlap_status::overlap;
    } else if constexpr (same_type) {
        // Avoid pointer subtraction across unrelated arrays. Verify the
        // candidate distance using the actual pointers before relying on it.
        const auto x = reinterpret_cast<std::uintptr_t>(p);
        const auto y = reinterpret_cast<std::uintptr_t>(q);
        const auto d = (x <= y ? y - x : x - y) / sizeof(*p);
        if (x <= y && cmp_less(d, n) && p + d == q) {
            return strided_relation(a, b, d);
        }
        if (y < x && cmp_less(d, m) && q + d == p) {
            return strided_relation(b, a, d);
        }
    }
    return overlap_status::unknown;
}

// Compare mappings, not just handles. A transpose can start at exactly the
// same address while a broadcast row can be read after its first update.
template <bool Elementwise, direct_view In, direct_view Out>
[[nodiscard]] constexpr bool needs_snapshot(const In &in, const Out &out) {
    constexpr bool same_type =
        std::same_as<typename In::value_type, typename Out::value_type>;
    // Only scalar kernels finish reading a position before overwriting it.
    // A matrix or vector kernel can reuse that position for another result.
    if constexpr (Elementwise && In::rank() == 0 && Out::rank() == 0) {
        return false;
    } else if constexpr (Elementwise && same_type &&
                         In::rank() == Out::rank()) {
        if (in.data_handle() == out.data_handle() &&
            is_same_extents(in.extents(), out.extents())) {
            if (in.mapping().required_span_size() == 0) {
                return false;
            }
            for (std::size_t i = 0; i < In::rank(); i++) {
                if (in.extent(i) > 1 &&
                    !cmp_equal(in.stride(i), out.stride(i))) {
                    return true;
                }
            }
            return false;
        }
    }

    return span_relation(in, out) != overlap_status::disjoint;
}

// Avoid an lvalue-to-rvalue conversion of a masked-off, uninitialized
// arithmetic element. Custom accessors may instead return a proxy.
template <typename Src, typename T>
constexpr void snapshot_element(const Src &src, T &dst) {
    if constexpr (std::same_as<Src, T>) {
        if (!std::is_constant_evaluated()) {
            std::memcpy(&dst, &src, sizeof(T));
            return;
        }
    }
    dst = declared_value<T>(src);
}

// Use real T storage, including for mdspan<bool> (vector<bool> has no data()).
// Keep small fixed-size temporaries local without placing large views on the
// stack. The callback finishes, including any OpenMP work, before release.
template <typename T, bool Partial = false, extents_c E>
constexpr auto with_snapshot_storage(const E &exts, auto &&run) {
    constexpr std::size_t stack_bytes = 4096;
    constexpr auto local_size = E::rank_dynamic() == 0 ? extents_size(E{}) : 0;
    // Include statically empty inputs. Instantiating new T[0] can trip
    // -Walloc-size even when dispatch skips an empty result at runtime.
    if constexpr (E::rank_dynamic() == 0 &&
                  local_size <= stack_bytes / sizeof(T)) {
        std::array<T, local_size> buffer;
        // A masked accessor snapshot can leave holes. Initialize only
        // those stack buffers, never reading a skipped source element.
        if constexpr (Partial)
            buffer.fill(T{});
        return run(buffer.data());
    } else {
        const auto size = extents_size(exts);
        if (std::is_constant_evaluated()) {
            // unique_ptr is not constexpr until C++23.
            struct storage {
                T *data;
                constexpr ~storage() { delete[] data; }
            } buffer{new T[size]};
            return run(buffer.data);
        } else {
            return run(std::make_unique_for_overwrite<T[]>(size).get());
        }
    }
}

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/core/ufunc/overlap.hpp

#ifdef MDTENSOR_USE_OPENMP
#include <omp.h>
#endif

namespace mdtensor::core {
namespace detail {

// A custom accessor may perform a read when it is invoked. Inspect the
// last lane first and reuse its value when calling a selected scalar kernel.
template <bool has_escape, mdspan_c... Views>
constexpr std::conditional_t<has_escape, bool, void>
apply_selected(auto &op, const Views &...views) {
    constexpr auto last = sizeof...(Views) - 1;
    const auto args = std::tie(views...);
    const auto &mask = std::get<last>(args);
    using mask_t = typename std::remove_cvref_t<decltype(mask)>::value_type;
    const auto use = static_cast<mask_t>(mask());
    if constexpr (!nullopt_t_c<mask_t>) {
        if (!truth(use)) {
            if constexpr (has_escape) {
                return true;
            } else {
                return;
            }
        }
    }
    return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
        return op(std::get<I>(args)()..., use);
    }(std::make_index_sequence<last>{});
}

template <std::size_t brank, bool has_escape, bool mask_first = false,
          mdspan_c io_t, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_impl_native(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    if constexpr (brank == 0) {
        if constexpr (mask_first) {
            return apply_selected<has_escape>(ufunc, io, ios...);
        } else if constexpr (has_escape) {
            return ufunc(unwrap_scalar(std::forward<io_t>(io)),
                         unwrap_scalar(std::forward<ios_t>(ios))...);

        } else {
            ufunc(unwrap_scalar(std::forward<io_t>(io)),
                  unwrap_scalar(std::forward<ios_t>(ios))...);
            return;
        }

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

        if constexpr (has_escape) {
            for (index_t i = 0; i < io.extent(0); i++) {
                if (!batch_impl_native<brank - 1, has_escape, mask_first>(
                        std::forward<decltype(ufunc)>(ufunc),
                        submdspan_from_left(std::forward<io_t>(io), i),
                        submdspan_from_left(std::forward<ios_t>(ios), i)...)) {
                    return false;
                }
            }
            return true;

        } else {
            for (index_t i = 0; i < io.extent(0); i++) {
                batch_impl_native<brank - 1, has_escape, mask_first>(
                    std::forward<decltype(ufunc)>(ufunc),
                    submdspan_from_left(std::forward<io_t>(io), i),
                    submdspan_from_left(std::forward<ios_t>(ios), i)...);
            }
            return;
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

template <std::size_t brank, bool mask_first, mdspan_c io_t, mdspan_c... ios_t>
constexpr void batch_impl_openmp(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    // NOTE: OpenMP does not support return value from parallel region.
    // NOTE: Parallelize only the outermost batch axis.

    if constexpr (brank == 0) {
        batch_impl_native<0, false, mask_first>(
            std::forward<decltype(ufunc)>(ufunc), std::forward<io_t>(io),
            std::forward<ios_t>(ios)...);

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

#pragma omp parallel for
        for (index_t i = 0; i < io.extent(0); i++) {
            batch_impl_native<brank - 1, false, mask_first>(
                std::forward<decltype(ufunc)>(ufunc),
                submdspan_from_left(std::forward<io_t>(io), i),
                submdspan_from_left(std::forward<ios_t>(ios), i)...);
        }
    }
}

#endif

template <Backend backend, std::size_t brank, bool has_escape = false,
          bool mask_first = false>
[[nodiscard]] constexpr decltype(auto) batch_impl(auto &&ufunc, auto &&...ios) {
#ifdef MDTENSOR_USE_OPENMP
    if constexpr (backend == Backend::OPENMP) {
        static_assert(!has_escape, "OpenMP cannot stop a batch early.");
        if (!std::is_constant_evaluated()) {
            batch_impl_openmp<brank, mask_first>(
                std::forward<decltype(ufunc)>(ufunc),
                to_mdspan(std::forward<decltype(ios)>(ios))...);
            return;
        }
    }
#endif
    return batch_impl_native<brank, has_escape, mask_first>(
        std::forward<decltype(ufunc)>(ufunc),
        to_mdspan(std::forward<decltype(ios)>(ios))...);
}

// For built-in kernels with independent output elements or rows. Callers
// handle aliasing before dispatch and preserve the order within each reduction.
// Do not parallelize stateful callbacks or random engines with this selector.
[[nodiscard]] inline Backend select_elementwise_backend(Backend requested,
                                                        std::size_t outer,
                                                        std::size_t inner,
                                                        std::size_t count) {
    if (requested != Backend::AUTO) {
        return requested;
    }
#ifdef MDTENSOR_USE_OPENMP
    // Avoid forming a team for small batches or inside an existing team.
    if (count >= 131072 && !omp_in_parallel()) {
        const auto workers = static_cast<std::size_t>(omp_get_max_threads());
        if (workers > 1 && outer >= workers && count / workers >= 32768) {
            return Backend::OPENMP;
        }
    }
#else
    static_cast<void>(outer);
    static_cast<void>(count);
#endif
    return inner >= 32 ? Backend::SIMD : Backend::NATIVE;
}

template <std::size_t Rank>
inline void simd_loop(auto &op, const auto &first, const auto &...rest) {
    const auto n = first.extent(0);
    using index_t = std::remove_cv_t<decltype(n)>;
    if constexpr (Rank == 1) {
// Clang defines _OPENMP but diagnoses mandatory SIMD for kernels such
// as sin that it cannot vectorize. Let it auto-vectorize this loop.
#ifdef MDTENSOR_USE_OPENMP
#pragma omp simd
#elif defined(REAL_GCC)
#pragma GCC ivdep
#endif
        for (index_t i = 0; i < n; ++i) {
            op(first(i), rest(i)...);
        }
    } else {
        for (index_t i = 0; i < n; ++i) {
            simd_loop<Rank - 1>(op, submdspan_from_left(first, i),
                                submdspan_from_left(rest, i)...);
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP
// The first workers each own one extra item when n is not divisible by
// the team size. This is also used for splitting independent batch axes.
inline auto worker_interval(std::size_t n, std::size_t workers) {
    const std::size_t id = omp_get_thread_num();
    const auto chunk = n / workers;
    const auto extra = n % workers;
    const auto begin = id * chunk + std::min(id, extra);
    return std::pair{begin, begin + chunk + (id < extra)};
}

// Keep the innermost loop available for vectorization on each worker.
// The general batch loop also supports stateful callbacks and cannot do so.
template <std::size_t Rank>
inline void parallel_elementwise_loop(auto &op, const auto &first,
                                      const auto &...rest) {
    // A reused OpenMP worker can have a different mode from its caller.
    // Split once and choose the loop on each worker, outside the SIMD loop.
    const auto n = static_cast<std::size_t>(first.extent(0));
#pragma omp parallel
    {
        const auto [begin, end] = worker_interval(n, omp_get_num_threads());
        const auto run = [&](auto &kernel) {
            if constexpr (Rank == 1) {
#pragma omp simd
                for (auto i = begin; i < end; ++i)
                    kernel(first(i), rest(i)...);
            } else {
                for (auto i = begin; i < end; ++i)
                    simd_loop<Rank - 1>(kernel, submdspan_from_left(first, i),
                                        submdspan_from_left(rest, i)...);
            }
        };
        if constexpr (requires { op.gradual; }) {
            if (protect_subnormals())
                run(op);
            else
                run(op.gradual);
        } else {
            run(op);
        }
    }
}
#endif

// Keep a branch-free SIMD loop when the calling thread already supports
// gradual underflow. OpenMP workers can have different floating modes.
template <class Guarded, class Native> struct fp_kernel : Guarded {
    Native gradual;
};

template <class T, class Op> constexpr auto arithmetic_kernel(Op op) {
    auto guarded = [op](auto &&...xs) { op.template operator()<true>(xs...); };
    if constexpr (binary_float<T>) {
        auto native = [op](auto &&...xs) {
            op.template operator()<false>(xs...);
        };
        return fp_kernel{guarded, native};
    } else {
        return guarded;
    }
}

template <Backend backend, typename Shape, bool... input, typename... Views>
constexpr void run_builtin(auto &op, const Shape &shape,
                           std::integer_sequence<bool, input...>,
                           const Views &...views) {
    constexpr auto rank = Shape::rank();
    if constexpr (rank > 0 && backend != Backend::NATIVE &&
                  (direct_view<Views> && ...)) {
        if (!std::is_constant_evaluated() &&
            ((input || views.is_unique()) && ...)) {
            const auto selected = select_elementwise_backend(
                backend, shape.extent(0), shape.extent(rank - 1),
                extents_size(shape));
#ifdef MDTENSOR_USE_OPENMP
            if (selected == Backend::OPENMP) {
                return parallel_elementwise_loop<rank>(op, views...);
            }
#endif
            if (selected == Backend::SIMD) {
                if constexpr (requires { op.gradual; }) {
                    if (!protect_subnormals())
                        return simd_loop<rank>(op.gradual, views...);
                }
                return simd_loop<rank>(op, views...);
            }
        }
    }
    if constexpr (rank > 0 && (direct_view<Views> && ...) &&
                  requires { op.gradual; }) {
        if (!std::is_constant_evaluated() && !protect_subnormals())
            return batch_impl_native<rank, false>(op.gradual, views...);
    }
    // In particular, do not assume that custom accessors are thread-safe.
    batch_impl_native<rank, false, !(direct_view<Views> && ...)>(op, views...);
}

template <typename A, typename B>
[[nodiscard]] constexpr bool strided_outputs_overlap(const A &a, const B &b) {
    if (a.empty() || b.empty())
        return false;
    // In constant expressions only same-type object identity is needed.
    // Ordering pointers into different arrays is not a constant expression.
    if (std::is_constant_evaluated()) {
        if constexpr (std::same_as<typename A::value_type,
                                   typename B::value_type>) {
            return !batch_impl_native<A::rank(), true>(
                [&](const auto &x) {
                    return batch_impl_native<B::rank(), true>(
                        [&](const auto &y) {
                            return std::addressof(x) != std::addressof(y);
                        },
                        b);
                },
                a);
        }
        return false;
    }

    const std::less<const void *> before;
    std::vector<const typename A::value_type *> starts;

    starts.reserve(extents_size(a.extents()));

    batch_impl_native<A::rank(), false>(
        [&](const auto &x) { starts.push_back(std::addressof(x)); }, a);

    std::sort(starts.begin(), starts.end(), before);

    return !batch_impl_native<B::rank(), true>(
        [&](const auto &x) {
            const auto *p = std::addressof(x);
            const auto it = std::lower_bound(
                starts.begin(), starts.end(), p,
                [&](auto q, auto key) { return !before(key, q + 1); });
            return it == starts.end() || !before(*it, p + 1);
        },
        b);
}

template <typename A, typename B>
[[nodiscard]] constexpr bool outputs_overlap(const A &a, const B &b) {
    if constexpr (direct_view<A> && direct_view<B>) {
        const auto status = span_relation(a, b);
        if (status != overlap_status::unknown) {
            return status == overlap_status::overlap;
        }
    }

    if constexpr (direct_view<A> && direct_view<B> &&
                  A::is_always_exhaustive() && B::is_always_exhaustive()) {
        return true;
    } else if constexpr (std::same_as<typename A::reference,
                                      typename A::value_type &> &&
                         std::same_as<typename B::reference,
                                      typename B::value_type &>) {
        // Stateful accessors can still reveal actual writable addresses.
        return extents_size(a.extents()) <= extents_size(b.extents())
                   ? strided_outputs_overlap(a, b)
                   : strided_outputs_overlap(b, a);
    } else {
        // Opaque proxy references cannot establish disjointness.
        return extents_size(a.extents()) && extents_size(b.extents());
    }
}

constexpr void check_outputs(const auto &out, const auto &...rest) {
    if constexpr (sizeof...(rest) > 0) {
        if ((outputs_overlap(out, rest) || ...)) {
            throw std::invalid_argument("mdtensor: outputs must be disjoint.");
        }

        check_outputs(rest...);
    }
}

template <bool Elementwise, typename In, typename Out>
[[nodiscard]] constexpr bool may_alias(const In &in, const Out &out) {
    if constexpr (direct_view<In> && direct_view<Out>) {
        return needs_snapshot<Elementwise>(in, out);

    } else {
        return true;
    }
}

// Visit each original coordinate once. For a repeated input, search only
// the mask axes along which that coordinate broadcasts. Stop on the first
// selected use, without allocating an expanded input or a second bitmap.
template <class In, class Tmp, class Mask>
constexpr void snapshot_selected(const In &in, const Tmp &tmp,
                                 const Mask &mask) {
    const auto shape = broadcast_extents(in.extents(), mask.extents());
    constexpr auto rank = decltype(shape)::rank();
    constexpr auto lead = rank - In::rank();
    std::array<typename In::index_type, In::rank()> index{};

    const auto selected = [&](auto &self, const auto &where) -> bool {
        constexpr auto remaining = std::remove_cvref_t<decltype(where)>::rank();
        if constexpr (remaining == 0) {
            using mask_t =
                typename std::remove_cvref_t<decltype(where)>::value_type;
            return truth(static_cast<mask_t>(where()));
        } else {
            constexpr auto axis = rank - remaining;
            if constexpr (axis >= lead) {
                if (in.extent(axis - lead) != 1) {
                    const auto i = index[axis - lead];
                    return self(self, submdspan_from_left(where, i));
                }
            }
            for (decltype(where.extent(0)) i = 0; i < where.extent(0); ++i) {
                if (self(self, submdspan_from_left(where, i)))
                    return true;
            }
            return false;
        }
    };

    // Follow the same offset_policy chain as batch_impl_native. A single
    // in(i...) can bypass a checked conversion introduced by a slice.
    // Delay even the offsets until the mask selects this coordinate.
    const auto read = [&]<class V>(auto &self, const V &view,
                                   auto &dst) -> void {
        if constexpr (V::rank() == 0) {
            snapshot_element(view(), dst);
        } else {
            const auto i = index[In::rank() - V::rank()];
            self(self, submdspan_from_left(view, i), dst);
        }
    };

    const auto expanded = broadcast_to(mask, shape);
    if (expanded.empty())
        return;
    const auto copy = [&](auto &self, std::size_t axis) -> void {
        if (axis == In::rank()) {
            if (selected(selected, expanded)) {
                std::apply([&](auto... i) { read(read, in, tmp(i...)); },
                           index);
            }
            return;
        }
        auto &i = index[axis];
        for (i = 0; i < in.extent(axis); ++i)
            self(self, axis + 1);
    };
    copy(copy, 0);
}

template <bool Masked, bool Full, typename In, typename Tmp, typename Mask>
constexpr void snapshot_input(const In &in, const Tmp &tmp, const Mask &mask) {
    // The temporary is fresh and packed. Copy representations, including
    // masked-off elements that must not be read as values.
    if constexpr (direct_view<In> &&
                  std::same_as<typename In::layout_type,
                               typename Tmp::layout_type> &&
                  std::is_trivially_copyable_v<typename In::value_type>) {
        if (!std::is_constant_evaluated()) {
            const auto n = extents_size(tmp.extents());
            if (n != 0) {
                std::memcpy(tmp.data_handle(), in.data_handle(),
                            n * sizeof(typename In::value_type));
            }
            return;
        }
    }

    if constexpr (Masked && arithmetic_md_c<Mask> &&
                  (!Full || direct_view<In>)) {
        // C++20 cannot memcpy an indeterminate element at compile time.
        // A broadcast input is needed if any corresponding mask entry is true.
        // Explicit elementwise ALWAYS_COPY still stages all custom reads.
        if (std::is_constant_evaluated() || !direct_view<In>) {
            snapshot_selected(in, tmp, mask);
            return;
        }
    }

    if (!in.empty())
        batch_impl_native<In::rank(), false>(
            [](const auto &src, auto &dst) { snapshot_element(src, dst); }, in,
            tmp);
}

// A selected proxy read can throw even if the operation itself is total.
// For caller storage, reuse AUTO's mask-first staging when the accessor
// must check a floating-to-integer conversion. Direct views stay unchanged.
template <AliasMode Mode, bool Fresh, class... Args>
inline constexpr auto checked_input_policy =
    !Fresh && Mode == AliasMode::NO_ALIAS &&
            (checked_integer_input<std::remove_cvref_t<Args>> || ...)
        ? AliasMode::AUTO
        : Mode;

// Validation and execution must observe the same values. NO_ALIAS alone
// does not make a volatile view or a custom accessor repeatable. Stage only
// the original shape and only selected coordinates. The optional mask must
// itself be stable. A returned value may not borrow the temporary.
template <mdspan_c In, typename Mask = std::nullopt_t>
constexpr auto with_stable_input(const In &in, auto &&run,
                                 const Mask &mask = std::nullopt) {
    if constexpr (direct_view<In>) {
        return run(in);
    } else {
        using T = typename In::value_type;
        using E = typename In::extents_type;
        constexpr bool masked = arithmetic_md_c<Mask>;
        return with_snapshot_storage<T, masked>(in.extents(), [&](T *data) {
            const mdspan<T, E> tmp(data, in.extents());
            snapshot_input<masked, false>(in, tmp, mask);
            return run(to_const_mdspan(tmp));
        });
    }
}

constexpr auto with_stable_inputs(const auto &a, const auto &b, auto &&run) {
    return with_stable_input(a, [&](const auto &x) {
        return with_stable_input(b, [&](const auto &y) { return run(x, y); });
    });
}

template <auto Inputs, bool Elementwise, AliasMode Mode, bool Masked,
          typename Views, typename... Ready>
constexpr void with_safe_inputs(const Views &views, const auto &outputs,
                                auto &run, const Ready &...ready) {
    constexpr auto count = sizeof...(Ready);
    constexpr auto last = std::tuple_size_v<Views> - 1;
    using mask_t = std::tuple_element_t<last, Views>;
    // A custom mask can be stateful. Stage it first and use the same
    // selection for every input snapshot and the final kernel.
    constexpr bool mask_first = Masked && !direct_view<mask_t>;
    if constexpr (count == std::tuple_size_v<Views>) {
        if constexpr (mask_first) {
            [&](const auto &mask, const auto &...args) {
                run(args..., mask);
            }(ready...);
        } else {
            run(ready...);
        }
    } else {
        constexpr auto i = mask_first ? (count == 0 ? last : count - 1) : count;
        using in_t = std::tuple_element_t<i, Views>;
        const auto &in = std::get<i>(views);

        if constexpr (Inputs[i] && arithmetic_md_c<in_t> &&
                      (Mode != AliasMode::NO_ALIAS || !direct_view<in_t>)) {
            if constexpr (Mode == AliasMode::NO_ALIAS &&
                          !arithmetic_md_c<mask_t> &&
                          !checked_integer_input<in_t> &&
                          zero_origin_layout<typename in_t::layout_type>) {
                // A single unmasked pass at the original shape already
                // reads each element once (e.g. a concatenation slice).
                if (is_same_extents(in.extents(),
                                    std::get<0>(outputs).extents())) {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., in);
                    return;
                }
            } else if constexpr (Mode == AliasMode::AUTO) {
                const bool copy = std::apply(
                    [&](const auto &...out) {
                        return (may_alias<Elementwise>(in, out) || ...);
                    },
                    outputs);

                if (!copy) {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., in);

                    return;
                }
            }

            using value_t = typename in_t::value_type;
            using exts_t = typename in_t::extents_type;

            constexpr bool full = Elementwise && Mode == AliasMode::ALWAYS_COPY;
            const auto stage = [&](const auto &src, const auto &tmp) {
                if constexpr (mask_first && i != last) {
                    snapshot_input<true, full>(src, tmp,
                                               std::get<0>(std::tie(ready...)));
                } else {
                    snapshot_input<Masked && i != last, full>(
                        src, tmp, std::get<last>(views));
                }
            };

            // A scalar explicitly broadcast over its own destination still
            // needs only one saved value. Preserve the zero-stride mapping.
            if constexpr (Elementwise && Mode == AliasMode::AUTO &&
                          direct_view<in_t> &&
                          std::same_as<typename in_t::layout_type,
                                       layout_broadcast>) {
                if (in.mapping().required_span_size() == 1) {
                    using scalar = extents<std::uint8_t>;
                    value_t value{};
                    stage(mdspan<const value_t, scalar>(in.data_handle()),
                          mdspan<value_t, scalar>(&value));
                    const in_t saved(&value, in.mapping());
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., saved);
                    return;
                }
            }

            constexpr bool partial = Masked && i != last && !full &&
                                     !direct_view<in_t> &&
                                     arithmetic_md_c<mask_t>;
            with_snapshot_storage<value_t,
                                  partial>(in.extents(), [&](auto *data) {
                using layout_t =
                    std::conditional_t<std::same_as<typename in_t::layout_type,
                                                    stdex::layout_left>,
                                       stdex::layout_left, stdex::layout_right>;

                const mdspan<value_t, exts_t, layout_t> tmp(data, in.extents());

                stage(in, tmp);

                if constexpr (direct_view<in_t> &&
                              !is_padded_layout_v<typename in_t::layout_type>) {
                    using mapping_t = typename in_t::mapping_type;
                    const in_t packed(data, mapping_t(tmp.mapping()));
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., packed);
                } else {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., to_const_mdspan(tmp));
                }
            });

        } else {
            with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                views, outputs, run, ready..., in);
        }
    }
}

// An internal initialization or validity buffer is freshly allocated and
// cannot alias any caller-supplied argument. It is still a writable lane.
template <typename T> struct scratch_output {
    T &value;
    constexpr auto to_mdspan() const { return core::to_mdspan(value); }
};

template <bool Input, typename T>
constexpr auto output_ref(const auto &, const scratch_output<T> &) {
    static_assert(!Input);
    return std::tuple{};
}

template <bool Input>
constexpr auto output_ref(const auto &view, const auto &) {
    if constexpr (Input) {
        return std::tuple{};
    } else {
        return std::tie(view);
    }
}

template <bool Elementwise, AliasMode Mode, bool Masked = false,
          bool Builtin = false, bool... input>
constexpr void with_safe_ios(std::integer_sequence<bool, input...>, auto &run,
                             auto &&...ios) {
    static_assert(sizeof...(input) == sizeof...(ios));
    static_assert(((!input || !alias_output_c<decltype(ios)>) && ...),
                  "An alias policy must be attached to the output.");

    constexpr auto policy = combined_alias_mode_v<Mode, decltype(ios)...>;
    constexpr auto count = (0 + ... + !input);

    // NO_ALIAS excludes overlap only. A built-in kernel must still
    // select before taking offsets and reuse a custom read when even
    // a same-rank singleton axis expands. Keep direct lanes in place
    // and preserve arbitrary callback references and early exits.
    constexpr bool stabilize =
        Builtin && ((input && !direct_view<decltype(to_mdspan(ios))>) || ...);
    if constexpr ((policy == AliasMode::NO_ALIAS && !stabilize) ||
                  (count < 2 && !(input || ...)) ||
                  (policy == AliasMode::AUTO && count == 0)) {
        run(std::forward<decltype(ios)>(ios)...);

    } else {
        const auto views = std::make_tuple(to_mdspan(ios)...);
        const auto outputs = std::apply(
            [&](const auto &...view) {
                return std::tuple_cat(output_ref<input>(view, ios)...);
            },
            views);

        if constexpr (std::tuple_size_v<decltype(outputs)> > 1) {
            std::apply([](const auto &...out) { check_outputs(out...); },
                       outputs);
        }

        with_safe_inputs<std::array{input...}, Elementwise && count == 1,
                         policy, Masked>(views, outputs, run);
    }
}

// User callbacks may read an input after writing the corresponding output.
// Only library kernels with a read-before-write contract can omit that copy.
template <Backend backend, AliasMode mode, bool Escape, bool Elementwise,
          bool Masked, bool Builtin = false, std::size_t... uranks,
          bool... input>
constexpr auto
dispatch_batch(auto &&ufunc, std::index_sequence<uranks...> ranks,
               std::integer_sequence<bool, input...> flags, auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    bool completed = true;
    const auto run = [&](auto &&...args) {
        // Dispatch consumes the views while temporary arguments are alive.
        const auto result = broadcast(ranks, flags, args...);
        const auto &views = std::get<0>(result);
        const auto &bexts = std::get<1>(result);
        // Check only the validated batch axes. Empty kernel axes still
        // receive one call per batch, e.g. for a reduction identity.
        for (std::size_t i = 0; i < bexts.rank(); ++i)
            if (bexts.extent(i) == 0)
                return;
        const auto apply = [&](const auto &...items) {
            if constexpr (Builtin) {
                static_assert(Elementwise && !Escape);
                return run_builtin<backend>(ufunc, bexts, flags, items...);
            } else {
                constexpr bool custom =
                    !(direct_view<std::remove_cvref_t<decltype(items)>> && ...);
                constexpr auto rank =
                    std::remove_cvref_t<decltype(bexts)>::rank();
                // Even unmasked comparisons and vector or matrix batches
                // can invoke a throwing accessor. Keep any custom views
                // remaining after alias staging on the calling thread.
                constexpr auto selected = custom ? Backend::NATIVE : backend;
                constexpr bool mask_first = Masked && (Escape || custom);
                return batch_impl<selected, rank, Escape, mask_first>(
                    std::forward<decltype(ufunc)>(ufunc), items...);
            }
        };
        if constexpr (Escape) {
            completed = std::apply(apply, views);
        } else {
            std::apply(apply, views);
        }
    };

    with_safe_ios<Elementwise, mode, Masked, Builtin>(
        flags, run, std::forward<decltype(ios)>(ios)...);
    if constexpr (Escape) {
        return completed;
    }
}

template <bool... input>
using scalar_ranks = std::index_sequence<(static_cast<void>(input), 0)...>;

// Keep user-supplied elementwise_batch callbacks on the ordered path.
template <Backend backend, AliasMode mode, bool... input>
constexpr void builtin_elementwise_batch(
    auto &kernel, std::integer_sequence<bool, input...> flags, auto &&...ios) {
    dispatch_batch<backend, mode, false, true, true, true>(
        kernel, scalar_ranks<input...>{}, flags,
        std::forward<decltype(ios)>(ios)...);
}

// Without role flags only const elements are known to be inputs. Reject
// overlapping writable arguments rather than guessing which one to copy.
template <typename... Ts>
using inferred_roles =
    std::integer_sequence<bool, std::is_const_v<typename decltype(to_mdspan(
                                    std::declval<Ts>()))::element_type>...>;

} // namespace detail

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          std::size_t... uranks, bool... input>
constexpr void batch(auto &&ufunc, std::index_sequence<uranks...> ranks,
                     std::integer_sequence<bool, input...> flags,
                     auto &&...ios) {
    detail::dispatch_batch<backend, mode, false, false, false>(
        std::forward<decltype(ufunc)>(ufunc), ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          bool... input>
constexpr void batch(auto &&ufunc, std::integer_sequence<bool, input...> flags,
                     auto &&...ios) {
    batch<backend, mode>(std::forward<decltype(ufunc)>(ufunc),
                         detail::scalar_ranks<input...>{}, flags,
                         std::forward<decltype(ios)>(ios)...);
}

// Built-in scalar kernels read before writing. With HasWhere, the last
// argument is a mask, never an ordinary input inferred from its position.
template <Backend backend, AliasMode mode, bool HasWhere = false, bool... input>
constexpr void elementwise_batch(auto &&ufunc,
                                 std::integer_sequence<bool, input...> flags,
                                 auto &&...ios) {
    detail::dispatch_batch<backend, mode, false, true, HasWhere>(
        std::forward<decltype(ufunc)>(ufunc), detail::scalar_ranks<input...>{},
        flags, std::forward<decltype(ios)>(ios)...);
}

template <AliasMode Mode, mdspan_c View>
template <arithmetic_tensor_c Src>
constexpr View alias_output<Mode, View>::operator=(const Src &src) const {
    const auto in = to_const_mdspan(src);

    assert_same_extents(
        view.extents(),
        get_broadcast_extents(std::index_sequence<0, 0>{}, view, in));

    if (view.empty())
        return view;

    // A tagged assignment follows the explicit copy conversion policy.
    // Validate each original source value, not each broadcast use. A custom
    // integer reader can itself throw while narrowing to its declared dtype.
    using T = typename View::value_type;
    constexpr bool convert =
        integral_c<T> && !bool_c<T> && floating_md_c<decltype(in)>;
    constexpr bool stage =
        !detail::direct_view<decltype(in)> &&
        (convert || detail::checked_integer_input<decltype(in)>);
    const auto assign = [&](const auto &values) {
        if constexpr (convert) {
            if (!detail::batch_impl_native<decltype(in)::rank(), true>(
                    [](auto v) { return is_finite_value(v); }, values))
                throw std::invalid_argument("Nonfinite integer conversion");
        }
        constexpr auto policy = stage ? AliasMode::NO_ALIAS : Mode;
        elementwise_batch<Backend::NATIVE, policy>(
            [&](auto &dst, const auto &value) {
                if constexpr (bool_c<T>)
                    dst = detail::truth(value);
                else if constexpr (convert)
                    dst = modular_integer_cast<T>(value);
                else
                    dst = detail::fp_cast<T>(value);
            },
            std::integer_sequence<bool, false, true>{}, view, values);
    };
    if constexpr (stage) {
        detail::with_stable_input(in, assign);
    } else if constexpr (!detail::direct_view<decltype(in)> &&
                         Mode == AliasMode::NO_ALIAS) {
        if (is_same_extents(in.extents(), view.extents()))
            assign(in);
        else
            detail::with_stable_input(in, assign);
    } else {
        assign(in);
    }

    return view;
}

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO>
constexpr void batch(auto &&ufunc, auto &&...ios) {
    batch<backend, mode>(std::forward<decltype(ufunc)>(ufunc),
                         detail::inferred_roles<decltype(ios)...>{},
                         std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode, bool... input>
[[nodiscard]] constexpr bool
masked_batch_while(auto &&ufunc, std::integer_sequence<bool, input...> flags,
                   auto &&...ios) {
    return detail::dispatch_batch<Backend::NATIVE, mode, true, true, true>(
        std::forward<decltype(ufunc)>(ufunc), detail::scalar_ranks<input...>{},
        flags, std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO, std::size_t... uranks,
          bool... input>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::index_sequence<uranks...> ranks,
            std::integer_sequence<bool, input...> flags, auto &&...ios) {
    return detail::dispatch_batch<Backend::NATIVE, mode, true, false, false>(
        std::forward<decltype(ufunc)>(ufunc), ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO, bool... input>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::integer_sequence<bool, input...> flags,
            auto &&...ios) {
    return batch_while<mode>(std::forward<decltype(ufunc)>(ufunc),
                             detail::scalar_ranks<input...>{}, flags,
                             std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO>
[[nodiscard]] constexpr bool batch_while(auto &&ufunc, auto &&...ios) {
    return batch_while<mode>(std::forward<decltype(ufunc)>(ufunc),
                             detail::inferred_roles<decltype(ios)...>{},
                             std::forward<decltype(ios)>(ios)...);
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/ufunc/batch.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/reduce.hpp
/**
 * @file
 * @brief Reduce utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

// A sequence on a rank-zero input must be empty. The empty sequence is
// mdtensor's all-axes spelling for every rank.
template <typename Input, std::size_t Axes>
concept reduction_input_c =
    arithmetic_tensor_c<Input> &&
    (Axes == 0 || (md_c<Input> && std::remove_cvref_t<Input>::rank() != 0));

namespace detail {

// Probe normalization as a constant template argument before asking
// get_sorted_axes to instantiate its duplicate-axis assertion.
template <std::size_t Rank, std::integral T, T... axes>
[[nodiscard]] consteval bool
valid_reduction_axes(std::integer_sequence<T, axes...>) {
    if constexpr (sizeof...(axes) > Rank) {
        return false;
    } else if constexpr (requires {
                             typename std::index_sequence<normalize_index(
                                 axes, Rank - 1)...>;
                         }) {
        std::array<bool, Rank> seen{};
        for (const auto i : std::array<std::size_t, sizeof...(axes)>{
                 normalize_index(axes, Rank - 1)...}) {
            if (seen[i])
                return false;
            seen[i] = true;
        }
        return true;
    } else {
        return false;
    }
}

// Built-in reductions visit the last reduced axis in the innermost loop.
// Keep the established descending-axis traversal for user callbacks.
template <std::size_t Rank, bool row_major, typename Axes>
[[nodiscard]] consteval auto reduction_axes(Axes axes) {
    if constexpr (Axes::size() == 0) {
        std::array<std::size_t, Rank> result{};
        for (std::size_t i = 0; i < Rank; ++i) {
            result[i] = row_major ? i : Rank - 1 - i;
        }
        return result;
    } else if constexpr (row_major) {
        return get_sorted_axes<Rank>(axes, std::less<>{});
    } else {
        return get_sorted_axes<Rank>(axes, std::greater<>{});
    }
}

template <bool is_input, std::size_t axis, bool keepdims, mdspan_c io_t,
          typename index_t>
[[nodiscard]] constexpr auto reduce_input(io_t &&io, index_t i) {
    if constexpr (is_input) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), i);

    } else if constexpr (keepdims) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), 0);

    } else {
        return std::forward<io_t>(io);
    }
}

template <bool keepdims, bool has_escape, bool row_major, std::size_t removed,
          extents_c bext_t, bool... is_input, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&, std::index_sequence<>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    if constexpr (row_major) {
        // The built-in slice loop must see the mask before any scalar read,
        // even when reducing every axis or processing a rank-zero input.
        return func(std::forward<ios_t>(ios)...);
    } else if constexpr (has_escape) {
        return func(unwrap_scalar(std::forward<ios_t>(ios))...);

    } else {
        func(unwrap_scalar(std::forward<ios_t>(ios))...);
        return;
    }
}

template <bool keepdims, bool has_escape, bool row_major, std::size_t removed,
          extents_c bext_t, std::size_t axis, std::size_t... axes,
          bool... is_input, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&bext, std::index_sequence<axis, axes...>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios_t));
    // Extents use original axes. The view has lost one dimension for
    // each earlier axis removed on its left, including kept output axes.
    constexpr auto current = row_major ? axis - removed : axis;

    using index_t = typename std::remove_cvref_t<bext_t>::index_type;

    if constexpr (has_escape) {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            if (!batch_reduced<keepdims, has_escape, row_major, removed + 1>(
                    std::forward<decltype(func)>(func),
                    std::forward<decltype(bext)>(bext),
                    std::index_sequence<axes...>{},
                    std::integer_sequence<bool, is_input...>{},
                    reduce_input<is_input, current, keepdims>(
                        std::forward<ios_t>(ios), i)...)) {
                return false;
            }
        }
        return true;

    } else {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            batch_reduced<keepdims, has_escape, row_major, removed + 1>(
                std::forward<decltype(func)>(func),
                std::forward<decltype(bext)>(bext),
                std::index_sequence<axes...>{},
                std::integer_sequence<bool, is_input...>{},
                reduce_input<is_input, current, keepdims>(
                    std::forward<ios_t>(ios), i)...);
        }
        return;
    }
}

template <std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr auto
broadcast_only_input(std::index_sequence<uranks...>,
                     std::integer_sequence<bool, is_input...>, auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(is_input) == sizeof...(ios));

    // make helpers
    constexpr auto bin = std::array{is_input...};
    const auto ios_org =
        std::tuple{to_mdspan(std::forward<decltype(ios)>(ios))...};
    constexpr auto ios_num = std::tuple_size_v<decltype(ios_org)>;
    constexpr auto ios_uranks = std::array{uranks...};

    // separate inputs
    const auto ins_tuple = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        const auto get_input = [&]<std::size_t I>() {
            if constexpr (bin[I]) {
                return std::forward_as_tuple(std::get<I>(ios_org));

            } else {
                return std::forward_as_tuple();
            }
        };

        return std::tuple_cat(get_input.template operator()<Is>()...);
    }(std::make_index_sequence<sizeof...(ios)>{});

    constexpr auto ins_num = std::tuple_size_v<decltype(ins_tuple)>;

    static_assert(ins_num > 0, "At least one input must be provided.");

    constexpr auto ins_uranks = [&]() {
        auto ins_uranks = std::array<std::size_t, ins_num>{};
        std::size_t ins_idx = 0;
        for (std::size_t i = 0; i < ios_num; i++) {
            if (bin[i]) {
                ins_uranks[ins_idx++] = ios_uranks[i];
            }
        }
        return ins_uranks;
    }();

    // broadcast inputs only
    const auto broadcasted =
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return broadcast(std::index_sequence<ins_uranks[Is]...>{},
                             std::integer_sequence<bool, (void(Is), true)...>{},
                             std::get<Is>(ins_tuple)...);
        }(std::make_index_sequence<ins_num>{});
    const auto &ins_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);

    // return broadcasted inputs and outputs in same order as original inputs
    return std::make_tuple(
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto get_io = [&]<std::size_t I>() {
                constexpr std::size_t J =
                    [&]<std::size_t... Js>(std::index_sequence<Js...>) {
                        return (std::size_t{0} + ... +
                                static_cast<std::size_t>(bin[Js]));
                    }(std::make_index_sequence<I>{});

                if constexpr (bin[I]) {
                    // pass broadcasted input
                    return std::get<J>(ins_bcast);

                } else {
                    // pass through outputs
                    return std::get<I>(ios_org);
                }
            };

            return std::make_tuple(get_io.template operator()<Is>()...);
        }(std::make_index_sequence<sizeof...(ios)>{}),
        ins_bexts);
}

template <bool keepdims, bool has_escape, bool row_major, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce_impl(auto &&prepare, auto &&func,
            std::integer_sequence<axes_t, axes...> dims,
            std::index_sequence<uranks...>,
            std::integer_sequence<bool, is_input...>, auto &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios));

    const auto broadcasted =
        detail::broadcast_only_input(std::index_sequence<uranks...>{},
                                     std::integer_sequence<bool, is_input...>{},
                                     std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);
    using ins_bexts_t = std::remove_cvref_t<decltype(ins_bexts)>;

    constexpr auto axes_sorted =
        reduction_axes<ins_bexts_t::rank(), row_major>(dims);

    prepare();

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            return detail::batch_reduced<keepdims, has_escape, row_major, 0>(
                std::forward<decltype(func)>(func), ins_bexts,
                std::index_sequence<axes_sorted[Js]...>{},
                std::integer_sequence<bool, is_input...>{},
                std::get<Is>(ios_bcast)...);
        }(std::make_index_sequence<axes_sorted.size()>{});
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <bool keepdims, bool has_escape, AliasMode mode, bool masked = false,
          typename Axes, typename Ranks, bool... input>
constexpr auto
reduce_with_init(auto &&prepare, auto &&func, Axes axes, Ranks ranks,
                 std::integer_sequence<bool, input...> flags, auto &&...ios) {
    bool completed = true;
    const auto run = [&](auto &&...args) {
        if constexpr (has_escape) {
            completed = reduce_impl<keepdims, true, masked>(
                prepare, std::forward<decltype(func)>(func), axes, ranks, flags,
                std::forward<decltype(args)>(args)...);
        } else {
            reduce_impl<keepdims, false, masked>(
                prepare, std::forward<decltype(func)>(func), axes, ranks, flags,
                std::forward<decltype(args)>(args)...);
        }
    };

    with_safe_ios<false, mode, masked>(flags, run,
                                       std::forward<decltype(ios)>(ios)...);
    if constexpr (has_escape) {
        return completed;
    }
}

// Built-in reductions have already protected the inputs and broadcast the
// mask. Each remaining slice and the output have the same shape.
template <Backend backend>
constexpr void batch_slice(auto &&func, auto &&first, auto &&...rest) {
    constexpr auto rank = decltype(to_mdspan(first))::rank();
    batch_impl<backend, rank, false, true>(std::forward<decltype(func)>(func),
                                           first, rest...);
}

template <bool keepdims, Backend backend, AliasMode mode, typename Axes,
          bool... input>
constexpr void reduce_masked(auto &&prepare, auto &&func, Axes axes,
                             std::integer_sequence<bool, input...> flags,
                             auto &&...ios) {
    reduce_with_init<keepdims, false, mode, true>(
        std::forward<decltype(prepare)>(prepare),
        [&](auto &&...elems) { batch_slice<backend>(func, elems...); }, axes,
        scalar_ranks<input...>{}, flags, std::forward<decltype(ios)>(ios)...);
}

} // namespace detail

template <bool keepdims = false, bool has_escape = false,
          AliasMode mode = AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...> dims,
       std::index_sequence<uranks...> ranks,
       std::integer_sequence<bool, is_input...> flags, auto &&...ios) {
    return detail::reduce_with_init<keepdims, has_escape, mode>(
        [] {}, std::forward<decltype(func)>(func), dims, ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <bool keepdims = false, bool has_escape = false,
          AliasMode mode = AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...> dims,
       std::integer_sequence<bool, is_input...> flags, auto &&...ios) {
    using ranks_t = std::index_sequence<(static_cast<void>(is_input), 0)...>;
    return reduce<keepdims, has_escape, mode>(
        std::forward<decltype(func)>(func), dims, ranks_t{}, flags,
        std::forward<decltype(ios)>(ios)...);
}

[[nodiscard]] constexpr bool initialize_ufunc(auto &&init, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!detail::truth(where)) {
            return false;
        }
    }

    if (init) {
        // already initialized
        return false;
    }

    init = true;
    return true;
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/ufunc/reduce.hpp

namespace mdtensor::core {

// Snapshot scalar operands before any output writes (e.g. x += x(0)).
// Higher-rank tensors are read through non-owning, const mdspan views.
[[nodiscard]] constexpr auto ufunc_input(const auto &in) {
    const auto view = to_const_mdspan(in);
    return unwrap_scalar(view);
}

template <typename T>
concept ufunc_dtype_c = std::same_as<T, void> || std::is_arithmetic_v<T>;

template <typename T>
concept ufunc_optional_input_c = nullopt_t_c<T> || arithmetic_tensor_c<T>;

// Some APIs also accept adapters. Output tags provide a view for writes
// but must never bind as an input, shape prototype or tolerance.
template <class T>
concept readable_operand_c =
    arithmetic_tensor_c<T> || (!alias_output_c<T> && requires(T &operand) {
        { operand.to_mdspan() } -> mdspan_c;
        requires arithmetic_md_c<decltype(operand.to_mdspan())>;
    });

// NumPy same_kind for the real arithmetic types supported here. Width can
// decrease within a kind. This is separate from the ufunc out constraint.
template <typename From, typename To>
concept same_kind_cast_c =
    arithmetic_c<From> && arithmetic_c<To> &&
    (bool_c<From> || floating_c<To> ||
     (integral_c<From> && !bool_c<To> &&
      (std::is_unsigned_v<From> || std::is_signed_v<To>)));

template <typename T>
concept floating_ufunc_dtype_c =
    ufunc_dtype_c<T> && (std::is_void_v<T> || floating_c<T>);

// Check each operand separately. A missing clip bound has no element type.
template <typename In, typename D>
concept ufunc_castable_input_c =
    nullopt_t_c<In> || same_kind_cast_c<calc_type_t<void, In>, D>;

template <typename D, typename... In>
concept ufunc_inputs_c =
    std::is_void_v<D> || (ufunc_castable_input_c<In, D> && ...);

// Compound assignment must satisfy the same precision rule as resolve_output.
template <typename out_t, typename result_t>
concept ufunc_assignable_c =
    arithmetic_md_c<out_t> && !std::is_const_v<out_t> &&
    writable_reference_c<out_t> &&
    std::same_as<promote_type_t<result_t, typename out_t::value_type>,
                 typename out_t::value_type>;

// Inspect the underlying view so a tagged destination has exactly the same
// element and precision requirements as an untagged one.
template <typename T>
using output_view_t = decltype(core::to_mdspan(std::declval<T>()));

template <typename T>
concept ufunc_destination_c =
    (writable_output_c<T &&> || alias_output_c<T>) &&
    arithmetic_md_c<output_view_t<T>> && writable_reference_c<output_view_t<T>>;

template <typename out_t, typename result_t>
concept ufunc_output_c =
    nullopt_t_c<out_t> || (ufunc_destination_c<out_t> &&
                           ufunc_assignable_c<output_view_t<out_t>, result_t>);

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/ufunc/ufunc.hpp

namespace mdtensor::core {
namespace detail {

template <typename value_t, std::size_t size>
[[nodiscard]] constexpr bool contains(const std::array<value_t, size> &array,
                                      const value_t &value) noexcept {
    for (const auto element : array) {
        if (element == value) {
            return true;
        }
    }

    return false;
}

} // namespace detail

template <bool keepdims = false, std::integral axes_t, axes_t... axes,
          std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_extents(std::integer_sequence<axes_t, axes...> dims,
                     std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                     auto &&...ins) {
    static_assert(sizeof...(ins) > 0, "At least one input must be provided.");
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    // calculate input broadcasted extents
    const auto ins_bexts = get_broadcast_extents(
        std::index_sequence<uranks...>{},
        to_const_mdspan(std::forward<decltype(ins)>(ins))...);

    using ins_bexts_t = decltype(ins_bexts);

    constexpr auto axes_sorted =
        detail::reduction_axes<ins_bexts_t::rank(), true>(dims);

    // generate out_bexts
    constexpr auto not_axes_size = ins_bexts_t::rank() - axes_sorted.size();

    const auto out_bexts = [&]() {
        using index_t = typename ins_bexts_t::index_type;

        if constexpr (keepdims) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return extents<index_t,
                               (detail::contains(axes_sorted, Is)
                                    ? std::size_t{1}
                                    : ins_bexts_t::static_extent(Is))...>{
                    (detail::contains(axes_sorted, Is)
                         ? index_t{1}
                         : static_cast<index_t>(ins_bexts.extent(Is)))...};
            }(std::make_index_sequence<ins_bexts_t::rank()>{});

        } else {
            // generate unselected axes sequence
            constexpr auto not_axes_arr = [&]() {
                auto not_axes_arr = std::array<std::size_t, not_axes_size>{};

                std::size_t not_axes_idx = 0;
                for (std::size_t i = 0; i < ins_bexts_t::rank(); i++) {
                    if (!detail::contains(axes_sorted, i)) {
                        not_axes_arr[not_axes_idx++] = i;
                    }
                }

                return not_axes_arr;
            }();

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return extents<index_t,
                               ins_bexts_t::static_extent(not_axes_arr[Is])...>{
                    ins_bexts.extent(not_axes_arr[Is])...};
            }(std::make_index_sequence<not_axes_arr.size()>{});
        }
    }();

    return compose_extents(out_bexts, std::forward<uout_exts_t>(uout_exts));
}

namespace detail {

// Static shapes follow the same two broadcasts as the runtime checks.
// The mask expands to the input. The seed expands to the reduced shape,
// and a supplied destination must match that shape without expanding.
template <class Input, class Axes, bool Keep, class Out, class Mask, class Seed>
[[nodiscard]] consteval bool valid_reduction_shapes() {
    using input = typename output_view_t<Input &>::extents_type;
    using mask = typename output_view_t<Mask &>::extents_type;
    using roles = std::integer_sequence<bool, false, true>;
    if constexpr (!ufunc_optional_input_c<Seed> ||
                  !valid_reduction_axes<input::rank()>(Axes{}) ||
                  !compatible_shapes<true>(roles{}, input{}, mask{})) {
        return false;
    } else if constexpr (nullopt_t_c<Out> && nullopt_t_c<Seed>) {
        return true;
    } else {
        using shape = decltype(make_reduced_extents<Keep>(
            Axes{}, std::index_sequence<0>{}, extents<std::uint8_t>{},
            std::declval<Input &>()));
        using seed = typename output_view_t<Seed &>::extents_type;
        if constexpr (nullopt_t_c<Out>) {
            return compatible_shapes<true>(roles{}, shape{}, seed{});
        } else {
            using dest = typename output_view_t<Out>::extents_type;
            return compatible_shapes<true>(
                std::integer_sequence<bool, false, false, true>{}, shape{},
                dest{}, seed{});
        }
    }
}

} // namespace detail

template <class Input, class Axes, bool Keep, class Out, class Mask,
          class Seed = std::nullopt_t>
concept reduction_shape_c =
    reduction_input_c<Input, Axes::size()> && ufunc_optional_input_c<Mask> &&
    detail::valid_reduction_shapes<Input, Axes, Keep, Out, Mask, Seed>();

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_tensor(std::integer_sequence<axes_t, axes...> dims,
                    std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                    auto &&...ins) {
    using value_t = calc_type_t<dtype, decltype(ins)...>;

    const auto out_exts =
        make_reduced_extents<keepdims>(dims, std::index_sequence<uranks...>{},
                                       std::forward<uout_exts_t>(uout_exts),
                                       std::forward<decltype(ins)>(ins)...);

    return make_tensor<value_t>(out_exts);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
make_reduced_tensor(std::integer_sequence<axes_t, axes...> dims,
                    uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_reduced_tensor<dtype, keepdims>(
            dims, std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks>
[[nodiscard]] constexpr auto
make_reduced_tensors(std::integer_sequence<axes_t, axes...> dims,
                     std::index_sequence<uranks...>, auto &&uout_exts_tuple,
                     auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    constexpr std::size_t ins_num = sizeof...(uranks);
    constexpr std::size_t outs_num =
        std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

    if constexpr (ins_num == 0) {
        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<dtype>(std::get<Is>(uout_exts_tuple))...};
        }(std::make_index_sequence<outs_num>{});

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return std::tuple{
                make_tensor<value_t>(make_reduced_extents<keepdims>(
                    dims, std::index_sequence<uranks...>{},
                    std::get<Is>(uout_exts_tuple),
                    std::forward<decltype(ins)>(ins)...))...};
        }(std::make_index_sequence<outs_num>{});
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes>
[[nodiscard]] constexpr auto
make_reduced_tensors(std::integer_sequence<axes_t, axes...> dims,
                     auto &&uout_exts_tuple, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return make_reduced_tensors<dtype, keepdims>(
            dims, std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/make_reduced_tensor.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/resolve_broadcasted_output.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/resolve_output.hpp
/**
 * @file
 * @brief Make tensor utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <typename value_t, extents_c exts_t>
[[nodiscard]] constexpr auto resolve_output(auto &&out, exts_t &&exts) {
    static_assert(!alias_output_c<decltype(out)>,
                  "This operation does not support an explicit alias policy.");

    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_tensor<value_t>(std::forward<exts_t>(exts));

    } else {
        const auto out_mds = to_output_mdspan(std::forward<decltype(out)>(out));

        using out_value_t = typename decltype(out_mds)::value_type;

        static_assert(std::same_as<core::promote_type_t<value_t, out_value_t>,
                                   out_value_t>,
                      "Resolved output must not be less precise than desired.");

        assert_same_extents(out_mds.extents(), exts);

        return out_mds;
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto resolve_output_like(auto &&out, auto &&in) {
    const auto in_mds = to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                   in_mds.extents());
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/resolve_output.hpp

namespace mdtensor::core {

template <typename dtype = void, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_broadcasted_output(auto &&out, std::index_sequence<uranks...>,
                           uout_exts_t &&uout_exts, auto &&...ins) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_broadcasted_tensor<dtype>(
            std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts =
            make_broadcasted_extents(std::index_sequence<uranks...>{},
                                     std::forward<uout_exts_t>(uout_exts),
                                     std::forward<decltype(ins)>(ins)...);

        return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                       out_exts);
    }
}

template <typename dtype = void, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_broadcasted_output(auto &&out, uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_broadcasted_output<dtype>(
            std::forward<decltype(out)>(out),
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, std::size_t... uranks>
[[nodiscard]] constexpr auto
resolve_broadcasted_outputs(auto &&out_tuple, std::index_sequence<uranks...>,
                            auto &&uout_exts_tuple, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    if constexpr (core::nullopt_t_c<decltype(out_tuple)>) {
        return make_broadcasted_tensors<dtype>(
            std::index_sequence<uranks...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);

    } else {
        constexpr std::size_t ins_num = sizeof...(uranks);
        constexpr std::size_t outs_num =
            std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

        if constexpr (ins_num == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<dtype>(
                    std::get<Is>(out_tuple), std::get<Is>(uout_exts_tuple))...};
            }(std::make_index_sequence<outs_num>{});

        } else {
            using value_t = calc_type_t<dtype, decltype(ins)...>;

            // calculate broadcasted extents
            const auto bexts = get_broadcast_extents(
                std::index_sequence<uranks...>{},
                to_const_mdspan(std::forward<decltype(ins)>(ins))...);

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<value_t>(
                    std::get<Is>(out_tuple),
                    compose_extents(bexts, std::get<Is>(uout_exts_tuple)))...};
            }(std::make_index_sequence<outs_num>{});
        }
    }
}

template <typename dtype = void>
[[nodiscard]] constexpr auto resolve_broadcasted_outputs(auto &&out_tuple,
                                                         auto &&uout_exts_tuple,
                                                         auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_broadcasted_outputs<dtype>(
            std::forward<decltype(out_tuple)>(out_tuple),
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_tuple>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/resolve_broadcasted_output.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/tensor/resolve_reduced_output.hpp
/**
 * @file
 * @brief Output utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::core {

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_reduced_output(auto &&out, std::integer_sequence<axes_t, axes...> dims,
                       std::index_sequence<uranks...>, uout_exts_t &&uout_exts,
                       auto &&...ins) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return make_reduced_tensor<dtype, keepdims>(
            dims, std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

    } else {
        using value_t = calc_type_t<dtype, decltype(ins)...>;

        const auto out_exts = make_reduced_extents<keepdims>(
            dims, std::index_sequence<uranks...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);

        return resolve_output<value_t>(std::forward<decltype(out)>(out),
                                       out_exts);
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, extents_c uout_exts_t>
[[nodiscard]] constexpr auto
resolve_reduced_output(auto &&out, std::integer_sequence<axes_t, axes...> dims,
                       uout_exts_t &&uout_exts, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_reduced_output<dtype, keepdims>(
            std::forward<decltype(out)>(out), dims,
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<uout_exts_t>(uout_exts),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, std::size_t... uranks>
[[nodiscard]] constexpr auto resolve_reduced_outputs(
    auto &&out_tuple, std::integer_sequence<axes_t, axes...> dims,
    std::index_sequence<uranks...>, auto &&uout_exts_tuple, auto &&...ins) {
    static_assert(sizeof...(uranks) == sizeof...(ins),
                  "Number of uranks must match number of inputs.");

    if constexpr (core::nullopt_t_c<decltype(out_tuple)>) {
        return make_reduced_tensors<dtype, keepdims>(
            dims, std::index_sequence<uranks...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);

    } else {
        constexpr std::size_t ins_num = sizeof...(uranks);
        constexpr std::size_t outs_num =
            std::tuple_size_v<std::remove_cvref_t<decltype(uout_exts_tuple)>>;

        if constexpr (ins_num == 0) {
            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<dtype>(
                    std::get<Is>(out_tuple), std::get<Is>(uout_exts_tuple))...};
            }(std::make_index_sequence<outs_num>{});

        } else {
            using value_t = calc_type_t<dtype, decltype(ins)...>;

            return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::tuple{resolve_output<value_t>(
                    std::get<Is>(out_tuple),
                    make_reduced_extents<keepdims>(
                        dims, std::index_sequence<uranks...>{},
                        std::get<Is>(uout_exts_tuple),
                        std::forward<decltype(ins)>(ins)...))...};
            }(std::make_index_sequence<outs_num>{});
        }
    }
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes>
[[nodiscard]] constexpr auto
resolve_reduced_outputs(auto &&out_tuple,
                        std::integer_sequence<axes_t, axes...> dims,
                        auto &&uout_exts_tuple, auto &&...ins) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return resolve_reduced_outputs<dtype, keepdims>(
            std::forward<decltype(out_tuple)>(out_tuple), dims,
            std::index_sequence<((void)Is, 0)...>{},
            std::forward<decltype(uout_exts_tuple)>(uout_exts_tuple),
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{});
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/tensor/resolve_reduced_output.hpp
//END_FILE_INCLUDE: mdtensor/core/tensor/tensor.hpp

namespace mdtensor::core {
namespace detail {

template <extents_c exts_t>
[[nodiscard]] constexpr auto make_reshape_view(auto &&in, exts_t &&exts) {
    const auto in_mds = to_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using new_exts_t = std::remove_cvref_t<exts_t>;

    if constexpr (is_always_same_extents<typename in_mds_t::extents_type,
                                         new_exts_t>()) {
        return in_mds;

    } else {
        using mapping_t = stdex::layout_right::mapping<new_exts_t>;
        return remap_view(in_mds, mapping_t{exts});
    }
}

template <extents_c exts_t>
[[nodiscard]] constexpr auto make_reshape_copy(auto &&in, exts_t &&exts) {
    const auto in_mds = to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using value_t = typename in_mds_t::value_type;

    auto out = make_tensor<value_t>(std::forward<exts_t>(exts));

    // The destination owns fresh storage. Even an opaque input accessor
    // can be read directly without staging a second copy of the tensor.
    batch<Backend::NATIVE, AliasMode::NO_ALIAS>(
        [](auto &&in, auto &&out) { out = in; }, in_mds,
        make_reshape_view(out, in_mds.extents()));

    return out;
}

} // namespace detail

template <CopyMode copy = CopyMode::AUTO>
[[nodiscard]] constexpr auto reshape(detail::data_operand auto &&in,
                                     detail::view_shape auto &&shape)
    requires(copy != CopyMode::FALSE || detail::borrowed_source<decltype(in)>)
{
    const auto in_mds = to_mdspan(std::forward<decltype(in)>(in));
    const auto exts = to_extents(std::forward<decltype(shape)>(shape));

    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;
    using in_exts_t = typename in_mds_t::extents_type;
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    if constexpr (in_exts_t::rank_dynamic() == 0 &&
                  exts_t::rank_dynamic() == 0) {
        static_assert(
            extents_size(in_exts_t{}) ==
                detail::checked_size<typename exts_t::index_type>(exts_t{}),
            "Reshape error: input and output extents "
            "must have the same size.");

    } else if (extents_size(in_mds.extents()) !=
               detail::checked_size<typename exts_t::index_type>(exts)) {
        throw std::invalid_argument("Reshape error: input and output "
                                    "extents must have the same size.");
    }

    constexpr bool can_borrow = detail::borrowed_source<decltype(in)>;

    if constexpr (copy == CopyMode::AUTO) {
        if constexpr (can_borrow && is_always_c_contiguous<in_mds_t>()) {
            return reshape<CopyMode::FALSE>(in_mds, exts);

        } else {
            return reshape<CopyMode::TRUE>(in_mds, exts);
        }

    } else if constexpr (copy == CopyMode::TRUE) {
        return detail::make_reshape_copy(in_mds, exts);

    } else if constexpr (copy == CopyMode::FALSE) {
        if (!is_c_contiguous(in_mds)) {
            throw std::invalid_argument("Reshape error: zero-copy reshape "
                                        "requires a C-contiguous input.");
        }

        return detail::make_reshape_view(in_mds, exts);
    }
}

} // namespace mdtensor::core
//END_FILE_INCLUDE: mdtensor/core/manipulation/reshape.hpp
//END_FILE_INCLUDE: mdtensor/core/manipulation/manipulation.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/elementwise.hpp
/**
 * @file
 * @brief Shared execution of built-in masked, single-output scalar kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>


namespace mdtensor::core::detail {

[[nodiscard]] constexpr bool where_enabled(const auto &mask) noexcept(
    arithmetic_or_nullopt_t_c<decltype(mask)>) {
    if constexpr (nullopt_t_c<decltype(mask)>) {
        return true;
    } else {
        return truth(mask);
    }
}

// A const view may still return a proxy or a wider arithmetic type.
// Normalize built-in inputs lazily, at the selected read. User callbacks
// and writable references keep their original accessor semantics.
[[nodiscard]] constexpr auto kernel_input(auto &arg) {
    return core::to_const_mdspan(arg);
}

// Only floating operands can use ordinary promoted comparisons. In
// particular, signed/unsigned integer pairs must keep std::cmp_* semantics.
// run_builtin selects the loop once per worker, including reused teams.
template <class A, class B>
[[nodiscard]] constexpr auto comparison_kernel(auto guarded, auto compare) {
    using T = common_value_type_t<A, B>;
    if constexpr (binary_float<T> &&
                  (floating_tensor_c<A> || floating_tensor_c<B>)) {
        const auto native = [compare](const auto &x, const auto &y, auto &out,
                                      const auto &mask) {
            if (where_enabled(mask))
                out = compare(static_cast<T>(x), static_cast<T>(y));
        };
        return fp_kernel{guarded, native};
    } else {
        return guarded;
    }
}

// Bind a direct scalar by reference until all shapes have been checked.
// Under an array mask, keep even a direct scalar as a view so an entirely
// excluded input never needs a value. Batch staging protects any overlap.
template <bool Defer>
[[nodiscard]] constexpr decltype(auto) kernel_operand(const auto &arg) {
    const auto view = kernel_input(arg);
    if constexpr (direct_view<decltype(view)> && decltype(view)::rank() == 0 &&
                  (!Defer || !arithmetic_md_c<decltype(view)>))
        return view();
    else
        return view;
}

// Only built-in kernels that read their inputs before writing the result
// may use elementwise_batch's same-mapping alias optimization.
template <typename Result, Backend backend, AliasMode mode = AliasMode::AUTO,
          typename Kernel, typename Out, typename Where, typename... In>
[[nodiscard]] constexpr auto apply_elementwise(Kernel kernel, Out &&out,
                                               const Where &where,
                                               const In &...in) {
    constexpr auto policy = alias_mode_v<Out, mode>;
    const auto &mask = kernel_operand<false>(where);
    const auto run = [&](const auto &...xs) {
        auto result = resolve_broadcasted_output<Result>(
            forward_output<Out>(out), extents<std::uint8_t>{}, xs..., mask,
            out);

        if constexpr (policy != AliasMode::ALWAYS_COPY &&
                      md_c<decltype(result)>) {
            if (core::to_mdspan(result).empty())
                return result;
        }

        // Snapshot direct scalars (e.g. x += x(0)) before any writes.
        // ALWAYS_COPY already stages all inputs, including custom reads.
        const auto snapshot = [&](const auto &x) -> decltype(auto) {
            if constexpr (policy != AliasMode::ALWAYS_COPY &&
                          arithmetic_c<decltype(x)>)
                return std::remove_cvref_t<decltype(x)>{x};
            else
                return (x);
        };
        const auto &use = snapshot(mask);
        if constexpr (policy != AliasMode::ALWAYS_COPY &&
                      arithmetic_c<decltype(use)>) {
            if (!where_enabled(use))
                return result;
        }

        using roles = std::integer_sequence<
            bool, (static_cast<void>(sizeof(In)), true)..., false, true>;
        builtin_elementwise_batch<backend, policy>(
            kernel, roles{}, snapshot(xs)..., result, use);
        return result;
    };
    return run(kernel_operand<arithmetic_md_c<decltype(mask)>>(in)...);
}

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/core/ufunc/elementwise.hpp
//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/operators.hpp
/**
 * @file
 * @brief Shared constraints and in-place dispatch for element-wise operators.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::operators::detail {

// At least one operand must be a tensor, even with the operators in scope.
template <typename L, typename R>
concept binary_operands_c =
    core::arithmetic_tensor_c<L> && core::arithmetic_tensor_c<R> &&
    (core::md_c<L> || core::md_c<R>);

template <typename L, typename R>
concept bitwise_operands_c =
    binary_operands_c<L, R> && core::integral_tensor_c<L> &&
    core::integral_tensor_c<R> &&
    core::integral_c<core::calc_type_t<void, L, R>>;

template <typename T>
concept unary_numeric_c =
    core::arithmetic_md_c<T> && !core::bool_c<typename T::value_type>;

template <typename L, typename R>
concept compound_assignable_c =
    core::arithmetic_md_c<L> && core::arithmetic_tensor_c<R> &&
    core::ufunc_assignable_c<L, core::calc_type_t<void, L, R>>;

// Each adapter invokes its named operation directly with an explicit output.
// Ordinary lvalues return the original object by reference. A temporary policy
// wrapper must return the operation's view by value, keeping its alias policy.
template <typename Operation> constexpr auto compound_assignment(Operation op) {
    return [op](auto &lhs, const auto &rhs) -> decltype(auto) {
        if constexpr (core::alias_output_c<decltype(lhs)>) {
            return op(lhs.view, rhs, lhs);
        } else {
            static_cast<void>(op(lhs, rhs, lhs));
            return (lhs);
        }
    };
}

} // namespace mdtensor::operators::detail
//END_FILE_INCLUDE: mdtensor/core/ufunc/operators.hpp

namespace mdtensor {

constexpr auto dyn = core::dyn;

template <typename T>
concept bool_c = core::bool_c<T>;

template <typename T>
concept integral_c = core::integral_c<T>;

template <typename T>
concept floating_c = core::floating_c<T>;

template <typename T>
concept arithmetic_c = core::arithmetic_c<T>;

template <typename T>
concept nullopt_t_c = core::nullopt_t_c<T>;

template <typename T>
concept arithmetic_or_nullopt_t_c = core::arithmetic_or_nullopt_t_c<T>;

template <typename T>
concept extents_c = core::extents_c<T>;

template <typename T>
concept mdspan_c = core::mdspan_c<T>;

template <typename T>
concept mdarray_c = core::mdarray_c<T>;

template <typename T>
concept md_c = core::md_c<T>;

template <typename T>
concept integral_md_c = core::integral_md_c<T>;

template <typename T>
concept floating_md_c = core::floating_md_c<T>;

template <typename T>
concept arithmetic_md_c = core::arithmetic_md_c<T>;

template <typename T>
concept integral_tensor_c = core::integral_tensor_c<T>;

template <typename T>
concept floating_tensor_c = core::floating_tensor_c<T>;

template <typename T>
concept arithmetic_tensor_c = core::arithmetic_tensor_c<T>;

template <std::size_t start, std::size_t end>
using slice = core::slice<start, end>;

template <typename IndexType, std::size_t... Extents>
using extents = core::extents<IndexType, Extents...>;

template <typename IndexType, std::size_t Rank>
using dextents = core::dextents<IndexType, Rank>;

template <std::size_t Rank, class IndexType = std::size_t>
using dims = core::dims<Rank, IndexType>;

template <int... Is> using axes = std::integer_sequence<int, Is...>;

template <typename ElementType, typename Extents,
          typename LayoutPolicy = core::stdex::layout_right,
          typename AccessorPolicy = core::stdex::default_accessor<ElementType>>
using mdspan = core::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>;

constexpr auto full_extent = core::full_extent;

template <typename value_t, extents_c extent_t>
using tensor = core::tensor<value_t, extent_t>;

using Backend = core::Backend;

template <extents_c... ins_t>
[[nodiscard]] constexpr bool is_always_same_extents() noexcept {
    return core::is_always_same_extents<ins_t...>();
}

template <extents_c... ins_t>
[[nodiscard]] constexpr bool is_same_extents(ins_t &&...ins) noexcept {
    return core::is_same_extents(std::forward<ins_t>(ins)...);
}

[[nodiscard]] constexpr auto
to_mdspan(core::detail::borrowed_source auto &&io) {
    return core::to_mdspan(std::forward<decltype(io)>(io));
}

[[nodiscard]] constexpr auto
to_const_mdspan(core::detail::borrowed_source auto &&in) {
    return core::detail::const_view(std::forward<decltype(in)>(in));
}

[[nodiscard]] constexpr auto
to_output_mdspan(core::writable_view_source_c auto &&out) {
    return core::to_output_mdspan(std::forward<decltype(out)>(out));
}

using core::submdspan;
using core::submdspan_from_left;
using core::submdspan_from_right;
using core::submdspan_with_space;

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/core/core.hpp

namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
bitwise_and_ufunc(const core::integral_c auto &in1,
                  const core::integral_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::bit_and<calc_t>{}(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
bitwise_and(P, const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<void, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::bitwise_and_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
bitwise_and(const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    return mdtensor::bitwise_and(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto bitwise_and_assign = compound_assignment(
    [](auto &...args) { return mdtensor::bitwise_and(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator&(const in1_t &in1, const in2_t &in2) {
    return mdtensor::bitwise_and(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator&=(in1_t &in1, const in2_t &in2) {
    return detail::bitwise_and_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator&=(v, r); }
constexpr auto operator&=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::bitwise_and_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/bitwise_and.hpp
//BEGIN_FILE_INCLUDE: mdtensor/bitwise/bitwise_or.hpp
/**
 * @file
 * @brief Bit-wise OR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
bitwise_or_ufunc(const core::integral_c auto &in1,
                 const core::integral_c auto &in2, core::arithmetic_c auto &out,
                 const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::bit_or<calc_t>{}(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto bitwise_or(P,
                                        const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<void, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::bitwise_or_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto bitwise_or(const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    return mdtensor::bitwise_or(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto bitwise_or_assign = compound_assignment(
    [](auto &...args) { return mdtensor::bitwise_or(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator|(const in1_t &in1, const in2_t &in2) {
    return mdtensor::bitwise_or(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator|=(in1_t &in1, const in2_t &in2) {
    return detail::bitwise_or_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator|=(v, r); }
constexpr auto operator|=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::bitwise_or_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/bitwise_or.hpp
//BEGIN_FILE_INCLUDE: mdtensor/bitwise/bitwise_xor.hpp
/**
 * @file
 * @brief Bit-wise XOR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
bitwise_xor_ufunc(const core::integral_c auto &in1,
                  const core::integral_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::bit_xor<calc_t>{}(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
bitwise_xor(P, const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<void, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::bitwise_xor_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
bitwise_xor(const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<void, decltype(in1), decltype(in2)>>
{
    return mdtensor::bitwise_xor(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto bitwise_xor_assign = compound_assignment(
    [](auto &...args) { return mdtensor::bitwise_xor(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator^(const in1_t &in1, const in2_t &in2) {
    return mdtensor::bitwise_xor(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator^=(in1_t &in1, const in2_t &in2) {
    return detail::bitwise_xor_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator^=(v, r); }
constexpr auto operator^=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::bitwise_xor_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/bitwise_xor.hpp
//BEGIN_FILE_INCLUDE: mdtensor/bitwise/invert.hpp
/**
 * @file
 * @brief Bit-wise invert utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
constexpr void
invert_ufunc(const core::integral_c auto &in, core::arithmetic_c auto &out,
             const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    if constexpr (core::bool_c<calc_t>) {
        out = !in;

    } else {
        out = std::bit_not<calc_t>{}(in);
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto invert(P, const core::integral_tensor_c auto &in,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, core::calc_type_t<void, decltype(in)>>
{
    using calc_t = core::calc_type_t<void, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::invert_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto invert(const core::integral_tensor_c auto &in,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, core::calc_type_t<void, decltype(in)>>
{
    return mdtensor::invert(exec::default_policy, in, std::forward<out_t>(out),
                            where);
}

namespace operators {

[[nodiscard]] constexpr auto operator~(const core::integral_md_c auto &in1) {
    return mdtensor::invert(in1);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/invert.hpp
//BEGIN_FILE_INCLUDE: mdtensor/bitwise/left_shift.hpp
/**
 * @file
 * @brief Bit-wise left shift utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
left_shift_ufunc(const core::integral_c auto &in1,
                 const core::integral_c auto &in2, core::arithmetic_c auto &out,
                 const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using bits_t = std::make_unsigned_t<calc_t>;
    constexpr int width = std::numeric_limits<bits_t>::digits;

    if (core::cmp_less(in2, 0) || core::cmp_greater_equal(in2, width)) {
        out = calc_t{0};
        return;
    }

    out = static_cast<calc_t>(static_cast<bits_t>(in1) << in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto left_shift(P,
                                        const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::shift_calc_type_t<decltype(in1), decltype(in2)>>
{
    using calc_t = core::shift_calc_type_t<decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::left_shift_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto left_shift(const core::integral_tensor_c auto &in1,
                                        const core::integral_tensor_c auto &in2,
                                        out_t &&out = out_t{std::nullopt},
                                        const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::shift_calc_type_t<decltype(in1), decltype(in2)>>
{
    return mdtensor::left_shift(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto left_shift_assign = compound_assignment(
    [](auto &...args) { return mdtensor::left_shift(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator<<(const in1_t &in1, const in2_t &in2) {
    return mdtensor::left_shift(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires core::ufunc_assignable_c<in1_t,
                                      core::shift_calc_type_t<in1_t, in2_t>>
constexpr in1_t &operator<<=(in1_t &in1, const in2_t &in2) {
    return detail::left_shift_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator<<=(v, r); }
constexpr auto operator<<=(const alias_output<Mode, View> &out,
                           const Rhs &rhs) {
    return operators::detail::left_shift_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/left_shift.hpp
//BEGIN_FILE_INCLUDE: mdtensor/bitwise/right_shift.hpp
/**
 * @file
 * @brief Bit-wise right shift utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::integral_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
right_shift_ufunc(const core::integral_c auto &in1,
                  const core::integral_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using bits_t = std::make_unsigned_t<calc_t>;
    constexpr int width = std::numeric_limits<bits_t>::digits;

    const auto value = static_cast<calc_t>(in1);

    if (core::cmp_less(in2, 0) || core::cmp_greater_equal(in2, width)) {
        out = static_cast<calc_t>(core::cmp_less(value, 0) ? -1 : 0);
        return;
    }

    out = static_cast<calc_t>(value >> in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
right_shift(P, const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::shift_calc_type_t<decltype(in1), decltype(in2)>>
{
    using calc_t = core::shift_calc_type_t<decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::right_shift_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
right_shift(const core::integral_tensor_c auto &in1,
            const core::integral_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::integral_c<
                 core::calc_type_t<void, decltype(in1), decltype(in2)>> &&
             core::ufunc_output_c<
                 out_t, core::shift_calc_type_t<decltype(in1), decltype(in2)>>
{
    return mdtensor::right_shift(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto right_shift_assign = compound_assignment(
    [](auto &...args) { return mdtensor::right_shift(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::bitwise_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator>>(const in1_t &in1, const in2_t &in2) {
    return mdtensor::right_shift(in1, in2);
}

template <core::integral_md_c in1_t, core::integral_tensor_c in2_t>
    requires core::ufunc_assignable_c<in1_t,
                                      core::shift_calc_type_t<in1_t, in2_t>>
constexpr in1_t &operator>>=(in1_t &in1, const in2_t &in2) {
    return detail::right_shift_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator>>=(v, r); }
constexpr auto operator>>=(const alias_output<Mode, View> &out,
                           const Rhs &rhs) {
    return operators::detail::right_shift_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/bitwise/right_shift.hpp
//END_FILE_INCLUDE: mdtensor/bitwise/bitwise.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/creation.hpp
/**
 * @file
 * @brief Creation module header aggregation for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/creation/arange.hpp
/**
 * @file
 * @brief Range generation utilities for mdtensor (arange).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/creation/detail/arguments.hpp
/**
 * @file
 * @brief Argument constraints shared by policy and ordinary creation calls.
 *
 * SPDX-License-Identifier: Apache-2.0
 */



namespace mdtensor::detail {

// Keep a second policy from binding as a shape, operand or destination.
// Eager creation also accepts adapters providing a view.
template <class T>
concept creation_shape_c = core::shape_c<T>;

template <class T>
concept creation_source_c = core::readable_operand_c<T>;

template <class T>
concept creation_output_c =
    core::nullopt_t_c<T> || core::ufunc_destination_c<T>;

// Fixed-order generators also support lvalue adapters with a writable view.
// Check the view without reading a bound or invoking an engine.
template <class T>
concept generator_output_c =
    core::nullopt_t_c<T> ||
    (core::detail::borrowed_source<T &&> &&
     core::arithmetic_md_c<core::output_view_t<T>> &&
     core::writable_reference_c<core::output_view_t<T>>);

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/creation/detail/arguments.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/detail/sequence.hpp
/**
 * @file
 * @brief Contiguous samples for arange and linspace.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>


namespace mdtensor::detail {

// NumPy rounds the multiplication before the addition. GCC can contract
// through __builtin_assoc_barrier after vectorization. Disable contraction
// only on this loop. Keep the scalar fallback on other compilers because
// -ffp-contract=fast can override a lexical contract(off) on Clang.
#if defined(REAL_GCC)
template <int Begin, typename F>
__attribute__((optimize("fp-contract=off"))) inline void
sequence_kernel(F *dst, int end, F first, F step) {
    for (int i = Begin; i < end; ++i)
        dst[i] = first + static_cast<F>(i) * step;
}
#endif

template <int Begin, typename F, typename Out>
[[nodiscard]] inline bool fill_sequence(Out &out, std::size_t end, F first,
                                        F step) {
#if defined(REAL_GCC)
    using view_t = std::remove_cvref_t<Out>;
    if constexpr (std::same_as<typename view_t::value_type, F> &&
                  (core::mdarray_c<view_t> ||
                   core::detail::direct_view<view_t>)) {
        // Use signed 32-bit indices where possible. Many targets cannot
        // vectorize conversion from size_t to float without AVX-512.
        if (end >= 16 && end <= std::numeric_limits<int>::max() &&
            out.stride(0) == 1) {
            sequence_kernel<Begin>(std::addressof(out(0)),
                                   static_cast<int>(end), first, step);
            return true;
        }
    }
#else
    (void)out;
    (void)end;
    (void)first;
    (void)step;
#endif
    return false;
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/creation/detail/sequence.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/empty.hpp
/**
 * @file
 * @brief Empty tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename value_t = double>
[[nodiscard]] constexpr auto empty(core::shape_c auto &&shape) {
    return core::make_tensor<value_t>(
        core::to_extents(std::forward<decltype(shape)>(shape)));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/empty.hpp

namespace mdtensor {
namespace detail {

[[nodiscard]] constexpr std::uintmax_t
arange_magnitude(core::integral_c auto x) {
    const auto bits = static_cast<std::uintmax_t>(x);
    return core::cmp_less(x, 0) ? std::uintmax_t{0} - bits : bits;
}

// Only the first two samples are converted from the input values. Later
// integer terms use modular arithmetic in the destination dtype.
template <typename I>
constexpr void check_arange_seeds(std::size_t count, const auto &start,
                                  const auto &step) {
    if (count == 0)
        return;
    constexpr auto lo = std::numeric_limits<I>::lowest();
    constexpr auto hi = std::numeric_limits<I>::max();
    if (core::cmp_less(start, lo) || core::cmp_less(hi, start))
        throw std::invalid_argument("arange first sample outside dtype");

    if constexpr (core::integral_c<decltype(step)>) {
        if (count > 1) {
            // The distance to either limit fits in uintmax_t, even across
            // zero. Form that distance instead of an overflowing sum.
            const auto x = static_cast<std::uintmax_t>(start);
            const auto room = core::cmp_less(step, 0)
                                  ? x - static_cast<std::uintmax_t>(lo)
                                  : static_cast<std::uintmax_t>(hi) - x;
            if (arange_magnitude(step) > room)
                throw std::invalid_argument(
                    "arange second sample outside dtype");
        }
    }
}

// NumPy with Python integers rounds the exact quotient to binary64 before
// taking its ceiling. Keep the remainder to avoid rounding either operand.
[[nodiscard]] constexpr std::size_t
arange_integer_length(std::uintmax_t whole, std::uintmax_t rem,
                      std::uintmax_t divisor, bool negative) {
    if (whole == 0) {
        return !negative && rem != 0 ? 1 : 0;
    }

    constexpr int precision = 53; // binary64 significand bits
    const int bits = std::bit_width(whole);
    const int shift = bits > precision ? bits - precision : 0;
    auto units = whole >> shift;

    if (bits < precision) {
        // Integers here have an even significand. A fraction up to half
        // the spacing rounds back to the integer, including an exact tie.
        const auto cutoff = divisor >> (precision + 1 - bits);
        // For a negative quotient, ceil(-x) = -floor(x).
        units += negative ? divisor - rem <= cutoff : rem > cutoff;

    } else if (bits == precision) {
        // Adjacent binary64 values are one integer apart. Round ties to even.
        units +=
            rem > divisor - rem || (rem == divisor - rem && (units & 1) != 0);

    } else {
        // The spacing is now 2^shift. A nonzero remainder breaks a tie.
        const auto half = std::uintmax_t{1} << (shift - 1);
        const auto low = whole % (half * 2);
        units += low > half || (low == half && (rem != 0 || (units & 1) != 0));
    }

    // NumPy checks the signed index range before clamping negative lengths.
    constexpr auto limit =
        static_cast<std::uintmax_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (units > ((limit + negative) >> shift)) {
        throw std::invalid_argument("arange length too large");
    }
    return negative ? 0 : static_cast<std::size_t>(units << shift);
}

// Adding two magnitudes may require one bit more than uintmax_t.
// Keep the carry and round the entire sum once, including half-ulp ties.
template <std::floating_point T>
[[nodiscard]] constexpr T arange_magnitude_sum(std::uintmax_t a,
                                               std::uintmax_t b) {
    const auto low = a + b;
    if (low >= a) {
        return static_cast<T>(low);
    }

    constexpr int width = std::numeric_limits<std::uintmax_t>::digits;
    constexpr int precision = std::numeric_limits<T>::digits;
    if constexpr (precision > width) {
        return static_cast<T>(a) + static_cast<T>(b);
    } else {
        constexpr auto leading = std::uintmax_t{1} << (precision - 1);
        constexpr auto spacing = std::uintmax_t{1} << (width + 1 - precision);
        auto units = leading + low / spacing;
        const auto rem = low % spacing;
        units += rem > spacing / 2 || (rem == spacing / 2 && (units & 1) != 0);
        return static_cast<T>(units) * static_cast<T>(spacing);
    }
}

// Combine the integer magnitudes before converting. Even long double
// may round a 65-bit seed onto the wrong side of a float or double tie.
template <std::floating_point T>
[[nodiscard]] constexpr T arange_integer_sum(core::integral_c auto lhs,
                                             core::integral_c auto rhs,
                                             bool subtract = false) {
    const auto a = arange_magnitude(lhs);
    const auto b = arange_magnitude(rhs);
    const bool neg_a = core::cmp_less(lhs, 0);
    const bool neg_b = core::cmp_less(rhs, 0) != subtract;
    if (neg_a == neg_b) {
        const T sum = arange_magnitude_sum<T>(a, b);
        return neg_a ? -sum : sum;
    }
    const T difference = static_cast<T>(a > b ? a - b : b - a);
    return (neg_a ? a > b : b > a) ? -difference : difference;
}

// For an integer pair, subtract before converting. Neighbouring integers
// can become indistinguishable even when the resulting range has one item.
template <typename T, typename A, typename B>
[[nodiscard]] constexpr T arange_delta(A start, B stop) {
    if constexpr (core::integral_c<A> && core::integral_c<B>) {
        return arange_integer_sum<T>(stop, start, true);
    } else {
        // NumPy subtracts the typed endpoints before it divides by step.
        // A wider step must not change the rounding of a float32 difference.
        using delta_t = core::promote_type_t<A, B>;
        const auto a = core::detail::fp_cast<delta_t>(start);
        const auto b = core::detail::fp_cast<delta_t>(stop);
        return core::detail::fp_cast<T>(core::detail::fp_sum(b, -a));
    }
}

// Count the half-open progression before applying the destination dtype.
template <typename A, typename B, typename S>
[[nodiscard]] constexpr std::size_t arange_length(A start, B stop, S step) {
    if (!core::detail::truth(step)) {
        throw std::invalid_argument("arange step must be nonzero");
    }

    if constexpr (core::integral_c<A> && core::integral_c<B> &&
                  core::integral_c<S>) {
        const bool negative = core::cmp_less(step, 0)
                                  ? core::cmp_less(start, stop)
                                  : core::cmp_less(stop, start);

        // Crossing zero can require one more bit than uintmax_t. Divide
        // the magnitudes separately and combine their remainders exactly.
        const auto a = arange_magnitude(start);
        const auto b = arange_magnitude(stop);
        const auto d = arange_magnitude(step);
        const bool split = core::cmp_less(start, 0) != core::cmp_less(stop, 0);
        const auto x = split ? a : (a > b ? a - b : b - a);
        const auto y = split ? b : 0;

        const auto r = x % d;
        const auto t = y % d;
        const bool carry = r >= d - t;
        const auto rem = carry ? r - (d - t) : r + t;
        const auto qx = x / d;
        const auto qy = y / d;
        if (qx > std::numeric_limits<std::uintmax_t>::max() - qy - carry) {
            throw std::invalid_argument("arange length too large");
        }

        return arange_integer_length(qx + qy + carry, rem, d, negative);

    } else {
        // Subtraction and division are two separate promotions. For
        // example, uint16 - int16 yields int32 before a float32 step.
        using T = core::promote_type_t<core::promote_type_t<A, B>, S>;
        using index_limits = std::numeric_limits<std::ptrdiff_t>;
        constexpr auto lower = static_cast<T>(index_limits::min());
        constexpr auto upper = static_cast<T>(index_limits::max());

        const T stride = core::detail::fp_cast<T>(step);
        if (!core::is_finite_value(stride)) {
            throw std::invalid_argument("arange step must be finite");
        }

        T delta = arange_delta<T>(start, stop);
        T divisor = stride;
        if constexpr (core::detail::binary_float<T>) {
            // A tiny distance can still select the first sample. Compare
            // stored magnitudes before dividing in a DAZ environment.
            using namespace core::detail;
            if (fp_magnitude(delta) <= fp_magnitude(stride))
                return truth(delta) &&
                       fp_negative(delta) == fp_negative(stride);
            if (subnormal(stride)) {
                // A larger numerator would exceed the signed length limit.
                constexpr T limit = std::numeric_limits<T>::min() * T{0x1p64};
                if (fp_magnitude(delta) >= fp_magnitude(limit))
                    throw std::invalid_argument("invalid arange length");
                delta = scale_up_64(delta);
                divisor = scale_up_64(stride);
            }
        }
        // Keep a long double quotient through the ceiling. Narrowing to
        // binary64 as in NumPy 2.3.5 can discard a final in-range sample.
        // A rounded reciprocal can also change the ceiling by one.
        const T n = [&] {
            if (std::is_constant_evaluated()) {
                return delta / divisor;
            }
            const volatile T rounded = divisor;
            return delta / rounded;
        }();

        // Check ceil(n) before conversion. The cast of max() may round up
        // to -lower, while a value just below lower can still ceil to it.
        if (!core::is_finite_value(n) || n >= -lower || n > upper ||
            (n < lower && n <= lower - 1)) {
            throw std::invalid_argument("invalid arange length");
        }

        if (n <= 0) {
            // A positive nonzero quotient may have underflowed to zero.
            const bool forward =
                core::cmp_less(delta, T{0}) == core::cmp_less(step, 0);
            return n == 0 && core::detail::truth(delta) && forward ? 1 : 0;
        }

        const auto whole = static_cast<std::size_t>(n);
        return whole + (n > static_cast<T>(whole));
    }
}

// Template deduction treats a braced argument (e.g. {1}) like an omitted
// argument. Keep such calls on their original, explicitly typed int path.
struct arange_default_step {
    constexpr arange_default_step(int step = 0) : value(step) {}
    int value;
    bool omitted = false;
};

template <typename Step> constexpr auto arange_unit() {
    auto unit = Step{1};
    if constexpr (std::same_as<Step, arange_default_step>)
        unit.omitted = true;
    return unit;
}

} // namespace detail

template <typename dtype = void, core::extents_c exts_t,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(exts_t &&exts, start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    static_assert(std::remove_cvref_t<exts_t>::rank() == 1,
                  "arange only supports rank-1 extents");

    using calc_t = core::calc_type_t<dtype, start_t, step_t>;

    // Validate a supplied shape first. For owned results reject invalid
    // integer seeds before allocating a potentially large range.
    const auto check_seeds = [&](const auto &shape) {
        if constexpr (core::integral_c<dtype> && !core::bool_c<dtype> &&
                      core::integral_c<start_t>)
            detail::check_arange_seeds<calc_t>(shape.extent(0), start, step);
    };
    if constexpr (core::nullopt_t_c<out_t>)
        check_seeds(exts);

    auto out_md = core::resolve_output<calc_t>(
        core::forward_output<out_t>(out), std::forward<decltype(exts)>(exts));
    if constexpr (!core::nullopt_t_c<out_t>)
        check_seeds(out_md);

    if (out_md.extent(0) == 0) {
        return out_md;
    }

    using index_t = typename decltype(out_md)::index_type;

    if constexpr (core::bool_c<calc_t>) {
        if constexpr (core::integral_c<start_t> && core::integral_c<step_t>) {
            const auto a = detail::arange_magnitude(start);
            const auto d = detail::arange_magnitude(step);
            const bool crosses =
                d != 0 && a % d == 0 &&
                (a == 0 || core::cmp_less(start, 0) != core::cmp_less(step, 0));
            const auto zero = crosses ? a / d : std::uintmax_t{0};

            for (index_t i = 0; i < out_md.extent(0); i++) {
                const bool hit =
                    crosses && static_cast<std::uintmax_t>(i) == zero;
                out_md(i) = d == 0 ? a != 0 : !hit;
            }

        } else {
            // Match the numeric path's input promotion before testing zero.
            using work_t = core::calc_type_t<void, start_t, step_t>;

            const auto first = core::detail::fp_cast<work_t>(start);
            const auto stride = core::detail::fp_cast<work_t>(step);

            for (index_t i = 0; i < out_md.extent(0); i++) {
                const auto offset =
                    core::detail::fp_product(static_cast<work_t>(i), stride);
                out_md(i) = !core::cmp_equal(first, -offset);
            }
        }

    } else if constexpr (core::integral_c<start_t> &&
                         core::integral_c<step_t> && core::integral_c<calc_t>) {
        auto value = static_cast<std::uintmax_t>(start);
        const auto stride = static_cast<std::uintmax_t>(step);

        for (index_t i = 0; i < out_md.extent(0); i++, value += stride) {
            out_md(i) = static_cast<calc_t>(value);
        }

    } else {
        const auto convert = [](auto value) {
            if constexpr (core::integral_c<calc_t> &&
                          core::floating_c<decltype(value)>) {
                return core::checked_integer_cast<calc_t>(value);
            } else {
                return core::detail::fp_cast<calc_t>(value);
            }
        };
        using dst_t = typename decltype(out_md)::value_type;
        const auto first = convert(start);
        if (out_md.extent(0) == 1) {
            out_md(0) = core::detail::fp_cast<dst_t>(first);
            return out_md;
        }

        // NumPy seeds the range with dtype(start) and dtype(start + step).
        const auto second = [&] {
            if constexpr (core::integral_c<start_t> &&
                          core::integral_c<step_t>) {
                return detail::arange_integer_sum<calc_t>(start, step);
            } else {
                using add_t = core::calc_type_t<void, start_t, step_t>;
                const auto a = core::detail::fp_cast<add_t>(start);
                const auto b = core::detail::fp_cast<add_t>(step);
                return convert(core::detail::fp_sum(a, b));
            }
        }();

        // Index from the first sample so neither rounding drift nor the
        // storage type of out feeds back into subsequent samples.
        using work_t = std::conditional_t<core::integral_c<calc_t>,
                                          std::uintmax_t, calc_t>;
        // Preserve NumPy's separate rounding of the second sample and
        // each offset. Reassociation can erase the effective stride and
        // a fused multiply-add can turn an exact midpoint into a residual.
        const auto rounded = [](work_t value) {
            if constexpr (core::floating_c<work_t>) {
                if (!std::is_constant_evaluated()) {
                    const volatile work_t sample = value;
                    return static_cast<work_t>(sample);
                }
            }
            return value;
        };
        const auto base = static_cast<work_t>(first);
        const auto next = rounded(static_cast<work_t>(second));
        out_md(0) = core::detail::fp_cast<dst_t>(first);
        out_md(1) = core::detail::fp_cast<dst_t>(second);
        if constexpr (core::detail::binary_float<work_t>) {
            // Only tiny seeds can lose a stride or sample to underflow.
            // Keep the ordinary index loop free of per-element checks.
            constexpr work_t low =
                std::numeric_limits<work_t>::min() * work_t{0x1p64};
            using core::detail::fp_magnitude;
            if (!std::is_constant_evaluated() &&
                fp_magnitude(base) < fp_magnitude(low) &&
                fp_magnitude(next) < fp_magnitude(low)) {
                const auto stride = core::detail::fp_sum(next, -base);
                for (index_t i = 2; i < out_md.extent(0); ++i) {
                    const auto offset = rounded(core::detail::fp_product(
                        static_cast<work_t>(i), stride));
                    out_md(i) = core::detail::fp_cast<dst_t>(
                        core::detail::fp_sum(base, offset));
                }
                return out_md;
            }
        }
        const auto stride = next - base;
        if constexpr (core::detail::binary_float<work_t>) {
            if (!std::is_constant_evaluated() &&
                detail::fill_sequence<2>(out_md, out_md.extent(0), base,
                                         stride))
                return out_md;
        }
        for (index_t i = 2; i < out_md.extent(0); i++) {
            const auto offset = rounded(static_cast<work_t>(i) * stride);
            out_md(i) = static_cast<calc_t>(base + offset);
        }
    }

    return out_md;
}

/// Integral start and step form the second sample with a single rounding
/// of their exact sum. This can differ by one float32 ULP from NumPy 2.3.5
/// when converting Python integers through binary64 loses a tie-breaking bit.
template <typename dtype = void, core::arithmetic_c start_t,
          core::arithmetic_c stop_t,
          typename step_t = detail::arange_default_step,
          detail::generator_output_c out_t = std::nullopt_t>
    requires(core::arithmetic_c<step_t> ||
             std::same_as<step_t, detail::arange_default_step>)
[[nodiscard]] constexpr auto
arange(start_t &&start, stop_t &&stop,
       step_t &&step = detail::arange_unit<step_t>(),
       out_t &&out = out_t{std::nullopt}) {
    // Keep the historical integer unit for result promotion. For an omitted
    // unit NumPy adds one in the floating start type before casting the seed.
    constexpr bool default_step =
        std::same_as<step_t, detail::arange_default_step>;
    using nominal_t = std::conditional_t<default_step, int, step_t>;
    using calc_t = core::calc_type_t<dtype, start_t, stop_t, nominal_t>;
    const auto generate = [&](auto stride) {
        const auto num = detail::arange_length(start, stop, stride);
        return arange<calc_t>(core::dims<1>{num}, std::forward<start_t>(start),
                              stride, std::forward<out_t>(out));
    };
    if constexpr (default_step) {
        if constexpr (core::floating_c<start_t>) {
            if (step.omitted)
                return generate(std::remove_cvref_t<start_t>{1});
        }
        return generate(step.value);
    } else {
        return generate(step);
    }
}

template <typename dtype = void, core::arithmetic_c stop_t>
[[nodiscard]] constexpr auto arange(stop_t &&stop) {
    using start_t = typename std::remove_cvref_t<stop_t>;

    return arange<dtype>(start_t{0}, std::forward<stop_t>(stop), start_t{1});
}

template <std::size_t num, typename dtype = void,
          core::arithmetic_c start_t = int, core::arithmetic_c step_t = int,
          detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto arange(start_t &&start = start_t{0},
                                    step_t &&step = step_t{1},
                                    out_t &&out = out_t{std::nullopt}) {
    return arange<dtype>(core::extents<std::size_t, num>{},
                         std::forward<start_t>(start),
                         std::forward<step_t>(step), std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/arange.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/copy.hpp
/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/manipulation/copyto.hpp
/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copyto_ufunc(auto &&dst, auto &&src, auto &&where) {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!core::detail::truth(where))
            return;
    }
    using target =
        std::conditional_t<std::is_void_v<dtype>,
                           std::remove_cvref_t<decltype(dst)>, dtype>;
    if constexpr (core::bool_c<target>) {
        dst = core::detail::truth(src);
    } else if constexpr (core::integral_c<target> &&
                         core::floating_c<decltype(src)>) {
        dst = core::modular_integer_cast<target>(src);
    } else if constexpr (core::floating_c<target> &&
                         core::floating_c<decltype(src)>) {
        // Preserve tiny values through both the requested dtype and the
        // final output conversion, including a wider destination.
        using out_t = std::remove_cvref_t<decltype(dst)>;
        dst = core::detail::fp_cast<out_t>(core::detail::fp_cast<target>(src));
    } else if constexpr (std::is_void_v<dtype>) {
        dst = src;
    } else {
        dst = static_cast<dtype>(src);
    }
}

} // namespace ufunc

namespace detail {

// NumPy copyto accepts surplus leading singleton axes on src only.
// Preserve the destination rank and reject extra axes on the mask.
template <bool Static, class Dst, class Src, class Mask>
constexpr bool copy_shape(const Dst &dst, const Src &src, const Mask &mask) {
    constexpr auto rank = std::min(Src::rank(), Dst::rank());
    for (std::size_t i = 0; i < Src::rank() - rank; ++i) {
        const auto n = Static ? Src::static_extent(i)
                              : static_cast<std::size_t>(src.extent(i));
        if (n != 1 && !(Static && n == core::dyn))
            return false;
    }
    return core::detail::compatible_shapes<Static>(
        std::integer_sequence<bool, false, true, true>{}, dst,
        core::slice_extents_from_right<rank>(src), mask);
}

template <class T>
using copy_extents_t = typename core::output_view_t<T>::extents_type;

// Callers validate shapes first. Only the source may have extra leading
// singleton axes. Fresh storage cannot overlap a caller's input.
template <class dtype, core::Backend backend, core::AliasMode policy,
          bool Fresh, class Dst, class Src, class Mask>
constexpr void copy_values(const Dst &dst_mds, const Src &src_mds,
                           const Mask &mask) {
    if (dst_mds.empty())
        return;

    // A custom source must see the mask before even the first offset.
    // Trim leading singleton axes only after selected reads are stable.
    constexpr auto trim = []<class V>(const V &v) {
        if constexpr (V::rank() <= Dst::rank()) {
            return v;
        } else {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return core::submdspan_from_left(v, ((void)I, 0)...);
            }(std::make_index_sequence<V::rank() - Dst::rank()>{});
        }
    };

    // Copy directly unless an intermediate dtype was explicitly requested.
    // A common dtype could round mixed int64/uint64 through double.
    using roles = std::integer_sequence<bool, false, true, true>;
    const auto copy = [](auto &&...elems) {
        ufunc::copyto_ufunc<dtype>(std::forward<decltype(elems)>(elems)...);
    };
    // A serial copy into new storage can check each cast as it goes.
#ifdef MDTENSOR_USE_OPENMP
    constexpr bool preflight = !Fresh || backend == core::Backend::OPENMP;
#else
    constexpr bool preflight = !Fresh;
#endif
    // Validate and copy the same selected reads, including a custom
    // mask or a singleton expanded along an existing axis.
    constexpr auto no_alias = core::AliasMode::NO_ALIAS;
    constexpr bool check = preflight && core::integral_c<dtype> &&
                           !core::bool_c<dtype> && core::floating_md_c<Src>;
    const auto run = [&](const auto &out, const auto &source,
                         const auto &selection) {
        const auto values = trim(source);
        if constexpr (check) {
            if (!core::masked_batch_while<no_alias>(
                    [](typename Src::value_type v, const auto &) {
                        return core::is_finite_value(v);
                    },
                    std::integer_sequence<bool, true, true>{}, values,
                    selection))
                throw std::invalid_argument("Nonfinite integer conversion");
        }
        core::elementwise_batch<backend, no_alias, true>(copy, roles{}, out,
                                                         values, selection);
    };
    if constexpr (core::detail::direct_view<Src>) {
        // Compare direct mappings at destination rank before staging.
        core::detail::with_safe_ios<true, policy, true, true>(
            roles{}, run, dst_mds, trim(src_mds), mask);
    } else {
        constexpr auto stage =
            check && policy == no_alias ? core::AliasMode::AUTO : policy;
        core::detail::with_safe_ios<true, stage, true, true>(
            roles{}, run, dst_mds, src_mds, mask);
    }
}

template <class dtype, core::Backend backend = core::Backend::NATIVE>
constexpr void copy_fresh(const auto &dst, const auto &src) {
    copy_values<dtype, backend, core::AliasMode::NO_ALIAS, true>(
        dst, src, core::to_const_mdspan(std::nullopt));
}

} // namespace detail

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
constexpr void copyto(P, core::ufunc_destination_c auto &&dst,
                      core::arithmetic_tensor_c auto &&src,
                      where_t &&where = where_t{std::nullopt})
    requires core::same_kind_cast_c<
                 core::calc_type_t<dtype, decltype(src)>,
                 typename core::output_view_t<decltype(dst)>::value_type> &&
             (detail::copy_shape<true>(detail::copy_extents_t<decltype(dst)>{},
                                       detail::copy_extents_t<decltype(src)>{},
                                       detail::copy_extents_t<where_t>{}))
{
    const auto dst_mds = core::to_mdspan(std::forward<decltype(dst)>(dst));
    const auto src_mds = core::detail::kernel_input(src);
    const auto mask = core::detail::kernel_input(where);
    if (!detail::copy_shape<false>(dst_mds.extents(), src_mds.extents(),
                                   mask.extents()))
        throw std::invalid_argument("Incompatible copyto shapes.");
    constexpr auto policy = core::alias_mode_v<decltype(dst)>;
    detail::copy_values<dtype, P::backend, policy, false>(dst_mds, src_mds,
                                                          mask);
}

template <core::ufunc_dtype_c dtype = void,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
constexpr void copyto(core::ufunc_destination_c auto &&dst,
                      core::arithmetic_tensor_c auto &&src,
                      where_t &&where = where_t{std::nullopt})
    requires requires {
        mdtensor::copyto<dtype>(
            exec::default_policy, std::forward<decltype(dst)>(dst),
            std::forward<decltype(src)>(src), std::forward<where_t>(where));
    }
{
    mdtensor::copyto<dtype>(
        exec::default_policy, std::forward<decltype(dst)>(dst),
        std::forward<decltype(src)>(src), std::forward<where_t>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/copyto.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/empty_like.hpp
/**
 * @file
 * @brief Empty-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <typename dtype = void>
[[nodiscard]] constexpr auto empty_like(core::detail::data_operand auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return empty<value_t>(in_mds.extents());
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/empty_like.hpp

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copy_ufunc(auto &&in, auto &&out) {
    copyto_ufunc<dtype>(out, in, std::nullopt);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P>
[[nodiscard]] constexpr auto copy(P, detail::creation_source_c auto &&in) {
    const auto in_mds = core::detail::kernel_input(in);

    using calc_t = core::calc_type_t<dtype, decltype(in_mds)>;

    auto out = mdtensor::empty_like<calc_t>(in_mds);

    detail::copy_fresh<calc_t, P::backend>(core::to_mdspan(out), in_mds);
    return out;
}

template <core::ufunc_dtype_c dtype = void>
[[nodiscard]] constexpr auto copy(detail::creation_source_c auto &&in) {
    return mdtensor::copy<dtype>(exec::default_policy,
                                 std::forward<decltype(in)>(in));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/copy.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/eye.hpp
/**
 * @file
 * @brief Identity matrix (eye) creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <type_traits>


namespace mdtensor {
namespace detail {

template <typename T>
inline constexpr bool is_eye_offset_v = core::integral_c<T>;

template <core::integral_c T, T K>
inline constexpr bool is_eye_offset_v<std::integral_constant<T, K>> = true;

template <typename T>
concept eye_offset_c = is_eye_offset_v<std::remove_cvref_t<T>>;

template <typename Shape>
concept eye_shape_c =
    (core::integral_c<Shape> && !core::bool_c<Shape>) ||
    (core::extents_c<Shape> && std::remove_cvref_t<Shape>::rank() >= 2);

} // namespace detail
namespace ufunc {

constexpr void eye_ufunc(auto &&out, core::integral_c auto k) {
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(out_mds)::index_type;

    // Take the magnitude in unsigned arithmetic, even for INT64_MIN.
    const bool lower = core::cmp_less(k, 0);
    const auto bits = static_cast<std::uintmax_t>(k);
    const auto offset = lower ? std::uintmax_t{0} - bits : bits;
    for (index_t i = 0; i < out_mds.extent(0); i++) {
        for (index_t j = 0; j < out_mds.extent(1); j++) {
            const bool on_diagonal =
                lower ? i >= j && core::cmp_equal(i - j, offset)
                      : j >= i && core::cmp_equal(j - i, offset);
            out_mds(i, j) = on_diagonal ? 1 : 0;
        }
    }
}

} // namespace ufunc

template <core::arithmetic value_t = std::int8_t, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_shape_c Shape, detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(P policy, Shape &&shape, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    using shape_t = std::remove_cvref_t<Shape>;

    if constexpr (core::extents_c<shape_t>) {
        const auto exts = core::to_extents(std::forward<Shape>(shape));

        auto out_md = core::resolve_output<value_t>(
            core::forward_output<out_t>(out), exts);

        // A nonempty batch can still contain matrices with no columns.
        // Skip the row loop only after validating the supplied shape.
        if (out_md.size() == 0)
            return out_md;

        // Unary + unwraps a standard integer constant without narrowing.
        const auto offset = +k;
        core::batch<P::backend>(
            [&](auto &&...elems) {
                ufunc::eye_ufunc(std::forward<decltype(elems)>(elems)...,
                                 offset);
            },
            std::index_sequence<2>{}, std::integer_sequence<bool, false>{},
            out_md);

        return out_md;

    } else {
        // Only the inferred square may widen the caller's index type.
        const auto side = core::to_extents(shape);
        return mdtensor::eye<value_t>(policy, core::compose_extents(side, side),
                                      k, std::forward<out_t>(out));
    }
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          core::policy_c P, detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(P policy, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<value_t>(policy, core::extents<std::size_t, N, N>{}, k,
                                  std::forward<out_t>(out));
}

template <core::arithmetic value_t = std::int8_t,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_shape_c Shape, detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(Shape &&shape, const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<value_t>(exec::default_policy,
                                  std::forward<Shape>(shape), k,
                                  std::forward<out_t>(out));
}

template <std::size_t N, core::arithmetic value_t = std::int8_t,
          detail::creation_output_c out_t = std::nullopt_t,
          detail::eye_offset_c Offset = int>
[[nodiscard]] constexpr auto eye(const Offset k = 0,
                                 out_t &&out = out_t{std::nullopt}) {
    return mdtensor::eye<N, value_t>(exec::default_policy, k,
                                     std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/eye.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/full.hpp
/**
 * @file
 * @brief Full creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <type_traits>


namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void full_ufunc(auto &&out, auto &&val) {
    copyto_ufunc<dtype>(out, val, std::nullopt);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full(P, detail::creation_shape_c auto &&shape,
                                  detail::creation_source_c auto &&val,
                                  out_t &&out = out_t{std::nullopt}) {
    const auto val_mds = core::detail::kernel_input(val);

    using value_t = core::calc_type_t<dtype, decltype(val_mds)>;

    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    // Validate before allocating, reading a custom value or staging aliases.
    const auto mask = core::to_const_mdspan(std::nullopt);
    if (!detail::copy_shape<false>(exts, val_mds.extents(), mask.extents()))
        throw std::invalid_argument("Incompatible full shapes.");
    auto out_md =
        core::resolve_output<value_t>(core::forward_output<out_t>(out), exts);
    constexpr auto policy = core::alias_mode_v<out_t>;
    detail::copy_values<value_t, P::backend, policy, core::nullopt_t_c<out_t>>(
        core::to_mdspan(out_md), val_mds, mask);
    return out_md;
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full(detail::creation_shape_c auto &&shape,
                                  detail::creation_source_c auto &&val,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full<dtype>(
        exec::default_policy, std::forward<decltype(shape)>(shape),
        std::forward<decltype(val)>(val), std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/full.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/full_like.hpp
/**
 * @file
 * @brief Full-like creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full_like(P policy,
                                       detail::creation_source_c auto &&in,
                                       detail::creation_source_c auto &&val,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return mdtensor::full<value_t>(policy, in_mds.extents(),
                                   std::forward<decltype(val)>(val),
                                   std::forward<out_t>(out));
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto full_like(detail::creation_source_c auto &&in,
                                       detail::creation_source_c auto &&val,
                                       out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full_like<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<decltype(val)>(val), std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/full_like.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/linspace.hpp
/**
 * @file
 * @brief Linspace utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <limits>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/manipulation/transpose.hpp
/**
 * @file
 * @brief Transpose utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

namespace detail {

// Validate even identity permutations of scalars and vectors.
template <typename Input, std::integral I, I... axes>
consteval bool transpose_axes(std::integer_sequence<I, axes...>) {
    constexpr auto rank =
        decltype(core::to_mdspan(std::declval<Input>()))::rank();
    if constexpr (sizeof...(axes) == 0) {
        return true;
    } else if constexpr (sizeof...(axes) != rank) {
        return false;
    } else {
        std::array<bool, rank> seen{};
        for (const auto axis : std::array<I, rank>{axes...}) {
            if (core::cmp_less(axis, -static_cast<std::ptrdiff_t>(rank)) ||
                core::cmp_greater_equal(axis, rank)) {
                return false;
            }
            const auto i = core::detail::normalize_index(axis, rank - 1);
            if (seen[i]) {
                return false;
            }
            seen[i] = true;
        }
        return true;
    }
}

} // namespace detail

template <std::integral axes_t, axes_t... axes>
[[nodiscard]] constexpr auto transpose(core::detail::borrowed_input auto &&in,
                                       std::integer_sequence<axes_t, axes...>)
    requires(detail::transpose_axes<decltype(in)>(
        std::integer_sequence<axes_t, axes...>{}))
{
    const auto in_mds = core::to_mdspan(std::forward<decltype(in)>(in));
    using in_mds_t = decltype(in_mds);
    constexpr std::size_t rank = in_mds_t::rank();

    if constexpr (rank < 2) {
        return in_mds;
    } else {
        if (!in_mds.is_strided()) {
            throw std::invalid_argument("transpose requires a strided view.");
        }

        constexpr auto axes_arr = [] {
            if constexpr (sizeof...(axes) == 0) {
                std::array<std::size_t, rank> reversed{};
                for (std::size_t i = 0; i < rank; ++i) {
                    reversed[i] = rank - 1 - i;
                }
                return reversed;
            } else {
                return std::array{
                    core::detail::normalize_index(axes, rank - 1)...};
            }
        }();

        const auto new_extents =
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return core::extents<typename in_mds_t::index_type,
                                     in_mds_t::static_extent(axes_arr[Is])...>{
                    in_mds.extent(axes_arr[Is])...};
            }(std::make_index_sequence<axes_arr.size()>{});

        const auto new_strides =
            [&]<std::size_t... Is>(std::index_sequence<Is...>) {
                return std::array<typename in_mds_t::index_type, rank>{
                    in_mds.stride(axes_arr[Is])...};
            }(std::make_index_sequence<axes_arr.size()>{});

        return core::detail::remap_strides<axes_arr>(in_mds, new_extents,
                                                     new_strides);
    }
}

template <std::int64_t... axes>
[[nodiscard]] constexpr auto transpose(core::detail::borrowed_input auto &&in)
    requires(detail::transpose_axes<decltype(in)>(
        std::integer_sequence<std::int64_t, axes...>{}))
{
    return transpose(std::forward<decltype(in)>(in),
                     std::integer_sequence<std::int64_t, axes...>{});
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/transpose.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/detail/tiny_ratio.hpp
/**
 * @file
 * @brief Gradual underflow for division and near-zero angles.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <limits>


namespace mdtensor::core::detail {

// For normal x and y a quotient below min() requires an exponent gap
// of at least bias - 1. Even denorm_min() / epsilon() is normal.
template <binary_float T> constexpr bool tiny_ratio_possible(T x, T y) {
    using L = std::numeric_limits<T>;
    constexpr int shift = L::digits - 1;
    const auto a = fp_magnitude(x) >> shift;
    const auto b = fp_magnitude(y) >> shift;
    return (a == 0 || a + L::max_exponent - 2 <= b) &&
           fp_magnitude(y) >= fp_magnitude(L::epsilon()) &&
           fp_magnitude(y) <= fp_magnitude(L::max());
}

// Compute the quotient times 2^64. Scale a large denominator down
// instead of scaling the numerator up to keep the reciprocal normal.
// The ratio is too small to alter the rounding of atan(ratio).
template <binary_float T> inline T tiny_ratio(T x, T y) {
    constexpr T low = std::numeric_limits<T>::min() * T{0x1p64};
    constexpr T step = std::numeric_limits<T>::denorm_min() * T{0x1p64};
    const bool negative = fp_negative(x) != fp_negative(y);
    const bool large = fp_magnitude(y) > fp_magnitude(T{0x1p64});
    const T numerator = large ? x : scale_up_64(x);
    const T denominator = large ? y * T{0x1p-64} : y;
    const T q = numerator / denominator;
    if (fp_magnitude(q) >= fp_magnitude(low))
        return q * T{0x1p-64};

    const T units = std::abs(q) / step;
    return fp_from_units<T>(units, negative, [=] {
        return std::fma(-units, std::abs(denominator),
                        std::abs(numerator) / step);
    });
}

} // namespace mdtensor::core::detail
//END_FILE_INCLUDE: mdtensor/math/detail/tiny_ratio.hpp

namespace mdtensor {
namespace detail {

// NumPy floors integer samples, including negative fractions. Keep the
// computation floating until the final conversion, even with a wider out.
template <typename Result, std::floating_point F>
[[nodiscard]] constexpr Result linspace_cast(F x) {
    if constexpr (core::floating_c<Result>) {
        return core::detail::fp_cast<Result>(x);
    } else if constexpr (core::bool_c<Result>) {
        if (!core::is_finite_value(x))
            throw std::invalid_argument("linspace sample outside dtype");
        return core::detail::truth(x);
    } else {
        if constexpr (std::is_unsigned_v<Result>) {
            if (core::cmp_less(x, F{0})) {
                // Convert the floored signed integer modulo the output width.
                return static_cast<Result>(linspace_cast<std::intmax_t>(x));
            }
        }
        auto value = core::checked_integer_cast<Result>(x);
        if (core::cmp_less(x, static_cast<F>(value))) {
            if (value == std::numeric_limits<Result>::lowest()) {
                throw std::invalid_argument("linspace sample outside dtype");
            }
            --value;
        }
        return value;
    }
}

// For finite endpoints, halving first preserves rounding at the overflow
// boundary. A difference just above max() can still round down to max().
template <std::floating_point F>
[[nodiscard]] constexpr bool linspace_delta_overflows(F first, F last) {
    constexpr F limit = std::numeric_limits<F>::max() / 2;
    F half = last / 2 - first / 2;
    if (!std::is_constant_evaluated()) {
        // Reassociation can move one endpoint across the comparison.
        const volatile F rounded = half;
        half = rounded;
    }
    return half > limit || half < -limit;
}

// A nonfinite start yields NaN at every interpolated sample. Handle it
// before subtraction so inf - inf is also valid in constant evaluation.
template <std::floating_point F>
[[nodiscard]] constexpr F linspace_delta(F first, F last) {
    using limits = std::numeric_limits<F>;
    if (!core::is_finite_value(first)) {
        return limits::quiet_NaN();
    }
    if (!core::is_finite_value(last)) {
        return last;
    }
    if (std::is_constant_evaluated() && linspace_delta_overflows(first, last)) {
        return last < first ? -limits::infinity() : limits::infinity();
    }
    return core::detail::fp_sum(last, -first);
}

// A rounded reciprocal can move a sample across an integer boundary or
// reverse a floating midpoint's sign. Round the quotient before multiplying.
template <std::floating_point F>
[[nodiscard]] constexpr F linspace_ratio(F value, F divisor) {
    if (!std::is_constant_evaluated()) {
        if constexpr (core::detail::binary_float<F>) {
            if (core::detail::tiny_ratio_possible(value, divisor))
                return core::detail::tiny_ratio(value, divisor);
        }
        const volatile F denom = divisor;
        const volatile F ratio = value / denom;
        return ratio;
    }
    return value / divisor;
}

template <typename Result, std::floating_point F, typename Index>
constexpr void with_linspace_samples(F first, F last, Index num, bool endpoint,
                                     bool scale_index, const auto &line,
                                     auto run) {
    const Index intervals = endpoint ? num - 1 : num;
    // NumPy evaluates start + 0 * step even for a single sample. Preserve
    // its zero sign and handle nonfinite offsets without evaluating 0 * inf.
    const F delta = linspace_delta(first, last);
    const bool finite = core::is_finite_value(delta);
    const F divisor = num == 1 ? F{1} : static_cast<F>(intervals);
    const F step = finite ? linspace_ratio(delta, divisor) : F{0};

    // Outside this range cancellation cannot produce a subnormal sum
    // and the smallest nonzero index fraction is at least 2^-64.
    const bool protect = [&] {
        if constexpr (core::detail::binary_float<F>) {
            constexpr F limit = std::numeric_limits<F>::min() * F{0x1p64};
            const auto tiny = [](F x) {
                return core::detail::truth(x) &&
                       core::detail::fp_magnitude(x) <
                           core::detail::fp_magnitude(limit);
            };
            return tiny(first) || tiny(delta);
        }
        return false;
    }();
    const bool scaled = scale_index || !core::detail::truth(step);

    if constexpr (core::detail::binary_float<F> && std::same_as<F, Result>) {
        if (!std::is_constant_evaluated() && !protect && !scaled && finite &&
            fill_sequence<0>(line, intervals, first, step)) {
            if (endpoint)
                line(intervals) = last;
            return;
        }
    }

    const auto sample = [=](Index i, bool preserve) {
        if (i != 0 && i == intervals) {
            return linspace_cast<Result>(last);
        }
        if (!finite) {
            constexpr F nan = std::numeric_limits<F>::quiet_NaN();
            return linspace_cast<Result>(i == 0 ? nan : delta);
        }

        const F index = static_cast<F>(i);
        const F factor = scaled ? linspace_ratio(index, divisor) : index;
        const F width = scaled ? delta : step;
        const F offset =
            preserve ? core::detail::fp_product(factor, width) : factor * width;

        // Match NumPy's separate multiply and add for every dtype. Fusing
        // them can make a symmetric midpoint nonzero even before flooring.
        if (!std::is_constant_evaluated()) {
            // GCC 14 may still contract a vectorized loop through
            // __builtin_assoc_barrier when targeting native FMA.
            const volatile F rounded = offset;
            if (preserve)
                return linspace_cast<Result>(
                    core::detail::fp_sum(first, static_cast<F>(rounded)));
            return linspace_cast<Result>(first + rounded);
        }
        return linspace_cast<Result>(first + offset);
    };
    // Select once per line so ordinary samples execute a straight loop.
    if (protect)
        run([&](Index i) { return sample(i, true); });
    else
        run([&](Index i) { return sample(i, false); });
}

} // namespace detail

template <std::int64_t axis = 0, core::ufunc_dtype_c dtype = void,
          core::policy_c P, detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(P, detail::creation_shape_c auto &&shape,
                                      detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    static_assert(exts_t::rank() == 1,
                  "The extents for linspace must be a 1D tensor.");

    const auto start_mds =
        core::to_const_mdspan(std::forward<decltype(start)>(start));
    const auto stop_mds =
        core::to_const_mdspan(std::forward<decltype(stop)>(stop));
    const auto bexts = core::get_broadcast_extents(std::index_sequence<0, 0>{},
                                                   start_mds, stop_mds);

    constexpr auto rank = decltype(bexts)::rank();
    constexpr auto baxis =
        static_cast<std::size_t>(core::bounding_index(axis, rank));

    // Infer interpolation precision from the endpoints. Integer pairs
    // use double. A wider floating dtype can also recover a finite
    // interval whose length would overflow the endpoint type.
    using calc_t =
        core::divide_calc_type_t<void, decltype(start_mds), decltype(stop_mds)>;
    using result_t = core::calc_type_t<dtype, calc_t>;

    auto out_md = core::resolve_output<result_t>(
        core::forward_output<out_t>(out),
        core::compose_extents(
            core::slice_extents_from_left<baxis>(bexts), exts,
            core::slice_extents_from_right<rank - baxis>(bexts)));

    if (out_md.size() == 0) {
        return out_md;
    }

    // Move the sample axis to the end of a view. Each batch item now writes
    // one line, without allocating tensors for the difference and step.
    const auto lines = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        if constexpr (baxis == rank) {
            return core::to_output_mdspan(out_md);
        } else {
            return mdtensor::transpose(
                out_md,
                std::index_sequence<(Is < baxis ? Is : Is + 1)..., baxis>{});
        }
    }(std::make_index_sequence<rank>{});

    const auto num = exts.extent(0);
    // Keep ordinary interpolation in the endpoint type, even for wider
    // results. Check the difference before evaluating it in a narrow type
    // so that overflowing finite intervals also work in constant evaluation.
    const auto with_precision = [](auto start, auto stop, auto run) {
        const auto a = core::detail::fp_cast<calc_t>(start);
        const auto b = core::detail::fp_cast<calc_t>(stop);
        if constexpr (std::numeric_limits<result_t>::max_exponent >
                      std::numeric_limits<calc_t>::max_exponent) {
            if (core::is_finite_value(a) && core::is_finite_value(b) &&
                detail::linspace_delta_overflows(a, b)) {
                return run(static_cast<result_t>(a), static_cast<result_t>(b));
            }
        }
        return run(a, b);
    };

    const auto generate = [&](const auto &first_view, const auto &last_view) {
        // NumPy scales the index first for the entire broadcast if *any*
        // step is zero. This changes rounding in other columns too. Inspect
        // the endpoint pairs without materializing a difference or step array.
        bool scale_index = false;
        if constexpr (rank > 0) {
            const auto intervals = endpoint ? num - 1 : num;
            if (intervals > 1) {
                scale_index = !core::batch_while(
                    [=](auto a, auto b) {
                        return with_precision(a, b, [=](auto lo, auto hi) {
                            const auto delta = detail::linspace_delta(lo, hi);
                            const auto n = static_cast<decltype(lo)>(intervals);
                            return !core::is_finite_value(delta) ||
                                   core::detail::truth(
                                       detail::linspace_ratio(delta, n));
                        });
                    },
                    first_view, last_view);
            }
        }

        const auto with_samples = [=](auto a, auto b, const auto &line,
                                      auto run) {
            with_precision(a, b, [&](auto lo, auto hi) {
                detail::with_linspace_samples<result_t>(lo, hi, num, endpoint,
                                                        scale_index, line, run);
            });
        };
        if constexpr (core::integral_c<result_t>) {
            // The interpolated sequence is monotone. Check its extremes and any
            // explicit endpoint before the first write or parallel dispatch.
            core::batch(
                [&](auto a, auto b) {
                    with_samples(a, b, std::nullopt, [&](auto sample) {
                        static_cast<void>(sample(0));
                        static_cast<void>(sample(num - 1));
                        if (endpoint && num > 2)
                            static_cast<void>(sample(num - 2));
                    });
                },
                std::integer_sequence<bool, true, true>{}, first_view,
                last_view);
        }

        constexpr auto policy = core::alias_mode_v<out_t>;
        core::batch<P::backend, policy>(
            [=](auto a, auto b, const auto &line) {
                with_samples(a, b, line, [&](auto sample) {
                    using line_t = std::remove_cvref_t<decltype(line)>;
                    using index_t = typename line_t::index_type;
                    using dst_t = typename line_t::value_type;
                    for (index_t i = 0; i < line.extent(0); ++i) {
                        line(i) = core::detail::fp_cast<dst_t>(sample(i));
                    }
                });
            },
            std::index_sequence<0, 0, 1>{},
            std::integer_sequence<bool, true, true, false>{}, first_view,
            last_view, lines);
    };
    core::detail::with_stable_inputs(start_mds, stop_mds, generate);

    return out_md;
}

template <std::size_t num, std::int64_t axis = 0,
          core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
linspace(P policy, detail::creation_source_c auto &&start,
         detail::creation_source_c auto &&stop, const bool endpoint = true,
         out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<axis, dtype>(
        policy, core::extents<std::size_t, num>{},
        std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

template <std::int64_t axis = 0, core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(detail::creation_shape_c auto &&shape,
                                      detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<axis, dtype>(
        exec::default_policy, std::forward<decltype(shape)>(shape),
        std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

template <std::size_t num, std::int64_t axis = 0,
          core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<num, axis, dtype>(
        exec::default_policy, std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/linspace.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/nans.hpp
/**
 * @file
 * @brief NaNs tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::floating_c value_t = double, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(P policy,
                                  detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full<value_t>(policy, std::forward<decltype(shape)>(shape),
                                   std::numeric_limits<value_t>::quiet_NaN(),
                                   std::forward<out_t>(out));
}

template <core::floating_c value_t = double,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans(detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::nans<value_t>(exec::default_policy,
                                   std::forward<decltype(shape)>(shape),
                                   std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/nans.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/nans_like.hpp
/**
 * @file
 * @brief NaNs-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans_like(P policy,
                                       detail::creation_source_c auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::floating_calc_type_t<dtype, decltype(in_mds)>;

    return mdtensor::full_like<value_t>(
        policy, std::forward<decltype(in)>(in),
        std::numeric_limits<value_t>::quiet_NaN(), std::forward<out_t>(out));
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto nans_like(detail::creation_source_c auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    return mdtensor::nans_like<dtype>(exec::default_policy,
                                      std::forward<decltype(in)>(in),
                                      std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/nans_like.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/ones.hpp
/**
 * @file
 * @brief Ones tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::arithmetic value_t = double, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones(P policy,
                                  detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full<value_t>(policy, std::forward<decltype(shape)>(shape),
                                   value_t{1}, std::forward<out_t>(out));
}

template <core::arithmetic value_t = double,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones(detail::creation_shape_c auto &&shape,
                                  out_t &&out = out_t{std::nullopt}) {
    return mdtensor::ones<value_t>(exec::default_policy,
                                   std::forward<decltype(shape)>(shape),
                                   std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/ones.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/ones_like.hpp
/**
 * @file
 * @brief Ones-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones_like(P policy,
                                       detail::creation_source_c auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return mdtensor::full_like<value_t>(policy, std::forward<decltype(in)>(in),
                                        value_t{1}, std::forward<out_t>(out));
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto ones_like(detail::creation_source_c auto &&in,
                                       out_t &&out = out_t{std::nullopt}) {
    return mdtensor::ones_like<dtype>(exec::default_policy,
                                      std::forward<decltype(in)>(in),
                                      std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/ones_like.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/zeros.hpp
/**
 * @file
 * @brief Zeros tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::arithmetic value_t = double, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros(P policy,
                                   detail::creation_shape_c auto &&shape,
                                   out_t &&out = out_t{std::nullopt}) {
    return mdtensor::full<value_t>(policy, std::forward<decltype(shape)>(shape),
                                   value_t{0}, std::forward<out_t>(out));
}

template <core::arithmetic value_t = double,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros(detail::creation_shape_c auto &&shape,
                                   out_t &&out = out_t{std::nullopt}) {
    return mdtensor::zeros<value_t>(exec::default_policy,
                                    std::forward<decltype(shape)>(shape),
                                    std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/zeros.hpp
//BEGIN_FILE_INCLUDE: mdtensor/creation/zeros_like.hpp
/**
 * @file
 * @brief Zeros-like tensor creation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros_like(P policy,
                                        detail::creation_source_c auto &&in,
                                        out_t &&out = out_t{std::nullopt}) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using value_t = core::calc_type_t<dtype, decltype(in_mds)>;

    return mdtensor::full_like<value_t>(policy, std::forward<decltype(in)>(in),
                                        value_t{0}, std::forward<out_t>(out));
}

template <core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto zeros_like(detail::creation_source_c auto &&in,
                                        out_t &&out = out_t{std::nullopt}) {
    return mdtensor::zeros_like<dtype>(exec::default_policy,
                                       std::forward<decltype(in)>(in),
                                       std::forward<out_t>(out));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/creation/zeros_like.hpp
//END_FILE_INCLUDE: mdtensor/creation/creation.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/linalg.hpp
/**
 * @file
 * @brief Linear algebra module includes for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/linalg/cholesky.hpp
/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/sqrt.hpp
/**
 * @file
 * @brief Element-wise square root utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/detail/scalar_sqrt.hpp
/**
 * @file
 * @brief Scalar square root shared by math and linear algebra.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace mdtensor::ufunc::detail {

template <std::floating_point T>
using sqrt_work_type_t = std::conditional_t<
    (std::numeric_limits<T>::digits < std::numeric_limits<double>::digits),
    double,
    std::conditional_t<(std::numeric_limits<T>::digits <
                        std::numeric_limits<long double>::digits),
                       long double, T>>;

template <std::floating_point T>
[[nodiscard]]
constexpr T sqrt_constexpr_impl(T x) noexcept {
    using limits = std::numeric_limits<T>;

    static_assert(limits::radix == 2);
    static_assert(limits::has_infinity && limits::has_quiet_NaN);

    if (x != x || x == T{0} || x == limits::infinity()) {
        return x;
    }

    if (x < T{0}) {
        return limits::quiet_NaN();
    }

    T scale = T{1};

    while (x >= T{0x1p64}) {
        x *= T{0x1p-64};
        scale *= T{0x1p32};
    }

    while (x < T{0x1p-64}) {
        x *= T{0x1p64};
        scale *= T{0x1p-32};
    }

    while (x >= T{4}) {
        x *= T{0.25};
        scale *= T{2};
    }

    while (x < T{1}) {
        x *= T{4};
        scale *= T{0.5};
    }

    T current = T{2};

    for (std::size_t n = 0; n < limits::digits; n++) {
        const T next = (current + x / current) * T{0.5};

        if (next >= current) {
            break;
        }

        current = next;
    }

    return current * scale;
}

template <std::floating_point T>
[[nodiscard]]
constexpr T scalar_sqrt(T x) noexcept {
    // std::sqrt need not support constant evaluation until C++26.
    if (!std::is_constant_evaluated()) {
        return std::sqrt(x);
    }

    using work_t = sqrt_work_type_t<T>;

    return static_cast<T>(sqrt_constexpr_impl(static_cast<work_t>(x)));
}

} // namespace mdtensor::ufunc::detail
//END_FILE_INCLUDE: mdtensor/math/detail/scalar_sqrt.hpp

namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
sqrt_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const calc_t x = core::detail::fp_cast<calc_t>(in);

    if constexpr (core::bool_c<decltype(in)>) {
        // sqrt(false) == 0, sqrt(true) == 1.
        out = x;
    } else {
        if constexpr (core::detail::binary_float<calc_t>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(x)) {
                out = detail::scalar_sqrt(core::detail::scale_up_64(x)) *
                      calc_t{0x1p-32};
                return;
            }
        }
        out = detail::scalar_sqrt(x);
    }
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(P, const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::sqrt_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sqrt(const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::sqrt<dtype>(exec::default_policy, in,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/sqrt.hpp

//BEGIN_FILE_INCLUDE: mdtensor/linalg/detail/factorization.hpp
/**
 * @file
 * @brief Arithmetic and pivot checks shared by numerical factorizations.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>


namespace mdtensor::linalg::detail {

// The final two axes of A must match one another and, for solve,
// the row axis of B. The leading batch dimensions broadcast separately.
template <typename T, std::size_t from_end>
using trailing_axis_t =
    core::slice_extents_type_t<std::remove_cvref_t<T>::rank() - from_end, 1,
                               typename std::remove_cvref_t<T>::extents_type>;

template <typename A, typename... Rows>
concept square_matrix_c =
    core::arithmetic_md_c<A> && (std::remove_cvref_t<A>::rank() >= 2) &&
    (!core::is_always_different_extents<trailing_axis_t<A, 2>,
                                        trailing_axis_t<A, 1>, Rows...>());

template <typename B>
inline constexpr std::size_t rhs_rank_v =
    std::remove_cvref_t<B>::rank() == 1 ? 1 : 2;

template <typename A, typename B>
concept solve_inputs_c =
    core::arithmetic_md_c<B> && (std::remove_cvref_t<B>::rank() >= 1) &&
    square_matrix_c<A, trailing_axis_t<B, rhs_rank_v<B>>>;

template <core::mdspan_c A, core::mdspan_c... B>
constexpr void check_square(const A &a, const B &...b) {
    core::assert_same_extents(
        core::slice_extents<A::rank() - 2, 1>(a.extents()),
        core::slice_extents_from_right<1>(a.extents()),
        core::slice_extents<B::rank() - rhs_rank_v<B>, 1>(b.extents())...);
}

inline constexpr std::size_t factorization_stack_bytes = 64 * 1024;

// In each validated system the two axes of A, the RHS rows and the
// solution rows agree. dyn is the largest size_t, so any known size wins.
template <std::size_t RhsRows, core::mdspan_c A, core::mdspan_c X>
inline constexpr auto solve_order_v = std::min(
    {A::static_extent(0), A::static_extent(1), RhsRows, X::static_extent(0)});

// Only infer new static LU storage for small (up to 4 KiB) systems.
template <core::floating_c Work, std::size_t RhsRows, std::size_t Reserved = 0,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr auto solve_workspace_extents(const A &a, const X &) {
    using index_t = typename A::index_type;
    constexpr auto n = solve_order_v<RhsRows, A, X>;
    if constexpr (n > 0 && n <= 4096 / sizeof(Work) / n &&
                  n <= std::numeric_limits<index_t>::max() / n) {
        return core::extents<index_t, n, n>{};
    } else {
        // Bound existing static arrays too. Budget four scalar slots for
        // each row record, one for a pivot and two for refinement. Divide
        // before multiplying so even very large static axes are safe.
        constexpr auto rows = A::static_extent(0);
        constexpr auto aux =
            7 * std::max({sizeof(index_t), sizeof(Work), sizeof(long double)});
        static_assert(Reserved <= factorization_stack_bytes);
        constexpr auto budget =
            (factorization_stack_bytes - Reserved) / (rows ? rows : 1);
        if constexpr (rows != core::dyn &&
                      (budget < aux ||
                       (A::rank_dynamic() == 0 &&
                        rows > (budget - aux) / sizeof(Work)))) {
            return core::extents<index_t, core::dyn, core::dyn>{a.extent(0),
                                                                a.extent(1)};
        } else {
            return a.extents();
        }
    }
}

// As in divide(), integral dtypes request floating division. Even a matrix
// with an exact integer inverse can require fractional elimination steps.
template <typename dtype, typename... Ts>
using factorization_type_t =
    std::conditional_t<core::integral_c<core::calc_type_t<dtype, Ts...>>,
                       double, core::calc_type_t<dtype, Ts...>>;

// Validate the source before instantiating the eager view conversion.
template <typename T>
concept factor_view_source_c =
    (core::mdspan_c<T> &&
     std::constructible_from<std::remove_cvref_t<T>, T &>) ||
    requires(T &x) {
        { x.to_mdspan() } -> core::mdspan_c;
    };

template <typename T>
concept factor_input_c = !core::alias_output_c<T> && factor_view_source_c<T>;

// Validate lifetime before forming the view. Keep accepting lvalue
// adapters with a to_mdspan() member as well as tagged destinations.
template <typename Out, typename Calc, typename Shape>
concept factor_output_c =
    core::nullopt_t_c<Out> ||
    (core::detail::borrowed_source<Out &&> &&
     (core::arithmetic_c<Out> || factor_view_source_c<Out>) &&
     core::ufunc_assignable_c<core::output_view_t<Out>, Calc> &&
     !core::is_always_different_extents<
         typename core::output_view_t<Out>::extents_type, Shape>());

template <typename D, typename A, typename Out>
concept square_call_c =
    core::ufunc_dtype_c<D> && square_matrix_c<A> &&
    factor_output_c<Out, factorization_type_t<D, A>,
                    typename std::remove_cvref_t<A>::extents_type> &&
    (core::nullopt_t_c<Out> ||
     square_matrix_c<core::output_view_t<Out>, trailing_axis_t<A, 2>,
                     trailing_axis_t<A, 1>>);

// A and B contribute independent batch axes. Only the trailing vector
// or matrix of B determines the shape of each solution.
template <typename D, typename A, typename B, typename Out>
[[nodiscard]] consteval bool solve_output_matches() {
    using AE = typename std::remove_cvref_t<A>::extents_type;
    using BE = typename std::remove_cvref_t<B>::extents_type;
    constexpr auto rhs = rhs_rank_v<B>;
    using left = core::slice_extents_from_left_t<AE::rank() - 2, AE>;
    using right = core::slice_extents_from_left_t<BE::rank() - rhs, BE>;
    if constexpr (core::always_cannot_broadcast_extents<left, right>()) {
        return false;
    } else if constexpr (core::nullopt_t_c<Out>) {
        return true;
    } else {
        using block = core::slice_extents_from_right_t<rhs, BE>;
        using shape = decltype(core::compose_extents(
            core::broadcast_extents(left{}, right{}), block{}));
        if constexpr (!factor_output_c<Out, factorization_type_t<D, A, B>,
                                       shape>) {
            return false;
        } else {
            // B can have a dynamic row count even when A fixes the order.
            using X = core::output_view_t<Out>;
            return square_matrix_c<A, trailing_axis_t<B, rhs>,
                                   trailing_axis_t<X, rhs>>;
        }
    }
}

template <typename D, typename A, typename B, typename Out>
concept solve_call_c = core::ufunc_dtype_c<D> && solve_inputs_c<A, B> &&
                       solve_output_matches<D, A, B, Out>();

template <core::floating_c T> [[nodiscard]] constexpr T magnitude(T value) {
    return value < 0 ? -value : value;
}

// A shared reciprocal can change the multiplier under fast-math.
template <core::floating_c T> constexpr T lu_ratio(T entry, T pivot) {
#if defined(__clang__) && __clang_major__ >= 12
    // Keep this local to division: applying precise to a whole
    // factorization can re-enable contraction with -ffp-contract=off.
#pragma float_control(precise, on)
#endif
    return entry / pivot;
}

// Partial pivoting guarantees |entry| <= |pivot|. Use the same quotient
// residual as divide() at the half-unit boundary. Rounding a scaled
// quotient and then scaling back can round a subnormal twice.
template <core::detail::binary_float T>
inline T lu_multiplier(T entry, T pivot) {
    using core::detail::scale_up_64;
    if (core::detail::tiny_ratio_possible(entry, pivot))
        return core::detail::tiny_ratio(entry, pivot);
    if (core::detail::subnormal(pivot) || core::detail::subnormal(entry))
        return lu_ratio(scale_up_64(entry), scale_up_64(pivot));
    // A shared reciprocal of a large pivot could itself flush to zero.
    if (std::abs(pivot) >= T{1} / std::numeric_limits<T>::min()) {
        entry = std::copysign(entry * T{0.125}, entry);
        pivot *= T{0.125};
    }
    return lu_ratio(entry, pivot);
}

// Near cancellation a fused update can expose the low half of the
// product. Shift both terms together so that even this difference remains
// normal. Keep separate rounding for an already subnormal product.
template <core::detail::binary_float T>
inline T lu_update(T value, T q, T row) {
    using core::detail::fp_magnitude;
    using core::detail::scale_up_64;
    using limits = std::numeric_limits<T>;
    // A large pivot or an unrelated tiny column can select protection
    // for the whole matrix. Preserve the ordinary contraction policy
    // when even cancellation by two significands cannot underflow.
    constexpr int shift = limits::digits - 1;
    constexpr int bias = limits::max_exponent - 1;
    constexpr auto upper = core::detail::fp_uint<T>{2 * limits::digits + 2}
                           << shift;
    const auto eq = fp_magnitude(q) >> shift;
    const auto er = fp_magnitude(row) >> shift;
    const auto ordinary = [value](T left, T right) {
        // At these exponents min() is smaller than the last bit of the
        // exact product. A subnormal addend can only break a halfway tie
        // in a fused update. Give DAZ a normal addend of the same sign.
        const T a = core::detail::subnormal(value)
                        ? std::copysign(limits::min(), value)
                        : value;
        return a - left * right;
    };
    if (eq && er &&
        (eq + er > bias + 2 * limits::digits || fp_magnitude(value) >= upper))
        return ordinary(q, row);

    const T term = core::detail::fp_product(q, row);
    if (fp_magnitude(term) < fp_magnitude(limits::min()))
        return core::detail::fp_sum(value, -term);
    if (fp_magnitude(term) < upper && fp_magnitude(value) < upper) {
        const T a = scale_up_64(value);
        // Select the scaled operands before the multiply. Selecting
        // between two products can prevent contraction with the subtraction.
        const bool lift_row = core::detail::subnormal(row);
        const T left = lift_row ? q : scale_up_64(q);
        const T right = lift_row ? scale_up_64(row) : row;
        return core::detail::scale_down_64(a - left * right);
    }
    // A normal product can matter even when only the addend exceeds
    // the scaling threshold. Compensate a subnormal multiplier's shift
    // in the large factor and keep a single update in either case.
    if (core::detail::subnormal(q))
        return ordinary(scale_up_64(q), row * T{0x1p-64});
    return ordinary(q, row);
}

// Partial pivoting with L below the diagonal and U on and above it.
// Public LU uses unscaled rows. Solvers equilibrate their private copy
// first and move the row scales with the permutation.
// An optional column permutation enables complete pivoting on retry.
// Solvers can request a range check for the products used in elimination.
// Public LU only needs the factors in the requested storage type.
template <bool CheckRange = false, bool Screen = false, typename Score,
          typename Columns = std::nullptr_t>
constexpr bool factor_lu(auto &lu, auto &rows, const Score &score,
                         Columns *columns = nullptr, bool protect = false) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    using value_t = typename std::remove_cvref_t<decltype(lu)>::value_type;
    const index_t m = lu.extent(0), n = lu.extent(1);
    bool tiny = false;
    for (index_t i = 0; i < std::min(m, n); ++i) {
        index_t pivot = i;
        auto best = score(i, i);
        [[maybe_unused]] auto column_min = best;
        for (index_t j = i + 1; j < m; ++j) {
            const auto candidate = score(j, i);
            if constexpr (Screen) {
                if (candidate && (!column_min || candidate < column_min))
                    column_min = candidate;
            }
            if (candidate > best) {
                best = candidate;
                pivot = j;
            }
        }
        if constexpr (!std::is_same_v<Columns, std::nullptr_t>) {
            index_t col = i;
            for (index_t j = i; j < m; ++j) {
                for (index_t k = i + 1; k < n; ++k) {
                    const auto candidate = score(j, k);
                    if (candidate > best) {
                        best = candidate;
                        pivot = j;
                        col = k;
                    }
                }
            }
            if (col != i) {
                for (index_t j = 0; j < m; ++j) {
                    std::swap(lu(j, i), lu(j, col));
                }
                std::swap((*columns)(i), (*columns)(col));
            }
        }
        if (pivot != i) {
            for (index_t j = 0; j < n; ++j) {
                std::swap(lu(i, j), lu(pivot, j));
            }
            std::swap(rows(i), rows(pivot));
        }
        if constexpr (Screen) {
            if (!best)
                continue;
            // Schur updates can introduce scales absent from the input.
            // Bound all multipliers and products by the least nonzero
            // column and row entries. Keep two significands of headroom
            // for cancellation in a fused update. Once tiny entries can
            // exist, even a zero update must preserve them.
            if (!protect) {
                using limits = std::numeric_limits<value_t>;
                auto row = core::detail::fp_magnitude(value_t{1});
                for (index_t k = i + 1; k < n; ++k) {
                    const auto bits = score(i, k);
                    if (bits && bits < row)
                        row = bits;
                }
                const auto exponent = [](auto bits) {
                    return static_cast<int>(bits >> (limits::digits - 1));
                };
                // floor(log2(entry/pivot)) >= e(entry) - e(pivot) - 1.
                // The column and pivot biases cancel. A biased exponent
                // of one is the smallest normal exponent.
                const auto low = exponent(column_min) - exponent(best) - 1;
                protect = low + exponent(row) <= 2 * limits::digits ||
                          best >= core::detail::fp_magnitude(value_t{1} /
                                                             limits::min());
            }
            if (protect) {
                for (index_t j = i + 1; j < m; ++j) {
                    const auto q = lu_multiplier(lu(j, i), lu(i, i));
                    lu(j, i) = q;
                    for (index_t k = i + 1; k < n; ++k) {
                        lu(j, k) = lu_update(lu(j, k), q, lu(i, k));
                    }
                }
                continue;
            }
        } else if (lu(i, i) == 0) {
            continue;
        }

        // Each update is an outer product. Its smallest nonzero term
        // uses the smallest nonzero magnitude in each factor. Check the
        // row once per pivot, keeping the innermost loop unchanged.
        value_t threshold{};
        if constexpr (CheckRange) {
            value_t least = 1;
            for (index_t k = i + 1; k < n; ++k) {
                const auto v = magnitude(lu(i, k));
                if (v != 0)
                    least = std::min(least, v);
            }
            threshold = std::numeric_limits<value_t>::min() / least;
        }
        for (index_t j = i + 1; j < m; ++j) {
            const auto entry = lu(j, i);
            const auto multiplier = lu_ratio(entry, lu(i, i));
            if constexpr (CheckRange) {
                tiny |= entry != 0 && magnitude(multiplier) < threshold;
            }
            lu(j, i) = multiplier;
            for (index_t k = i + 1; k < n; ++k) {
                lu(j, k) -= multiplier * lu(i, k);
            }
        }
    }
    return tiny;
}

template <bool CheckRange = false>
constexpr bool factor_lu(auto &lu, auto &rows) {
    using Matrix = std::remove_cvref_t<decltype(lu)>;
    using T = typename Matrix::value_type;
    using I = typename Matrix::index_type;
    if constexpr (!CheckRange && core::detail::binary_float<T>) {
        // Public LU only. Solvers have their own rank and range checks.
        // Keep the ordinary elimination loop vectorizable.
        if (core::detail::protect_subnormals()) {
            using limits = std::numeric_limits<T>;
            const auto score = [&](auto i, auto j) {
                return core::detail::fp_magnitude(lu(i, j));
            };
            bool risk = false, finite = true;
            for (I i = 0; i < lu.extent(0); ++i) {
                for (I j = 0; j < lu.extent(1); ++j) {
                    const auto bits = score(i, j);
                    risk |= bits != 0 &&
                            bits < core::detail::fp_magnitude(limits::min());
                    finite &= bits <= core::detail::fp_magnitude(limits::max());
                }
            }
            if (finite) {
                std::nullptr_t *columns = nullptr;
                return factor_lu<false, true>(lu, rows, score, columns, risk);
            }
        }
    }
    return factor_lu<CheckRange>(
        lu, rows, [&](auto i, auto j) { return magnitude(lu(i, j)); });
}

} // namespace mdtensor::linalg::detail
//END_FILE_INCLUDE: mdtensor/linalg/detail/factorization.hpp

namespace mdtensor::linalg {
namespace detail {

// Round to the requested calculation dtype before widening to the LDL
// workspace or to a supplied output. Either conversion can involve a
// representable subnormal, even when the original input is normal.
template <class Calc, class To> constexpr To cholesky_value(auto x) {
    return core::detail::fp_cast<To>(core::detail::fp_cast<Calc>(x));
}

template <class T> constexpr bool usable_diagonal(T x) {
    if constexpr (core::detail::binary_float<T>) {
        return !core::detail::fp_negative(x) && core::detail::truth(x) &&
               core::is_finite_value(x);
    } else {
        return x > 0 && core::is_finite_value(x);
    }
}

// A small leading minor can corrupt every later column. Recompute the
// selected triangle in two-component arithmetic, including on platforms
// where long double is binary64. Rounding barriers preserve the residuals
// of TwoSum and Dekker's product under contraction and reassociation.
template <class T> struct cholesky_pair {
    T hi = 0, lo = 0;
    // A zero low part alone cannot certify an earlier rounded operation.
    // Keep the proof local to the operands so disjoint blocks stay independent.
    bool exact = true;
    // Value = (hi + lo) * 2^(256 * blocks). Store the scale alongside
    // each entry, including intermediate factors smaller than denorm_min.
    int blocks = 0;

    static constexpr T rounded(T x) {
        if (std::is_constant_evaluated()) {
            return x;
        }
        const volatile T y = x;
        return y;
    }

    // Keep products, quotients and the split used by Dekker in range.
    // Work precision is at least binary64. The usual scale needs no shifts.
    constexpr cholesky_pair normalized() const {
        auto x = *this;
        // Lift a stored subnormal before the first comparison, which
        // otherwise treats it as zero when DAZ is active.
        if constexpr (core::detail::binary_float<T>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(hi)) {
                x.hi = core::detail::scale_up_64(hi) * T{0x1p192};
                x.lo = core::detail::scale_up_64(lo) * T{0x1p192};
                --x.blocks;
            }
        }
        if (x.hi == 0 || !core::is_finite_value(x.hi)) {
            return x;
        }
        while (magnitude(x.hi) < 0x1p-128) {
            x.hi *= 0x1p256;
            x.lo *= 0x1p256;
            --x.blocks;
        }
        while (magnitude(x.hi) >= 0x1p128) {
            x.hi *= 0x1p-256;
            x.lo *= 0x1p-256;
            ++x.blocks;
        }
        return x;
    }

    constexpr cholesky_pair scaled(T scale) const {
        return cholesky_pair{rounded(hi / scale), rounded(lo / scale), exact,
                             blocks}
            .normalized();
    }

    // A square root consumes half the exponent of its diagonal pivot.
    static constexpr T restore(T value, int halves) {
        for (; halves > 0; --halves)
            value = rounded(value * 0x1p128);
        for (; halves < 0; ++halves)
            value = rounded(core::detail::fp_product(value, T{0x1p-128}));
        return value;
    }

    static constexpr cholesky_pair sum(T a, T b) {
        const T s = rounded(a + b), v = rounded(s - a);
        const T e = rounded(rounded(a - rounded(s - v)) + rounded(b - v));
        return {s, e, e == 0};
    }

    static constexpr cholesky_pair difference(cholesky_pair a,
                                              cholesky_pair b) {
        const auto d = sum(a.hi, -b.hi);
        auto result = sum(d.hi, d.lo + (a.lo - b.lo));
        result.exact = a.exact && b.exact && d.exact;
        return result;
    }

    friend constexpr cholesky_pair operator-(cholesky_pair a, cholesky_pair b) {
        if (b.hi == 0) {
            a.exact &= b.exact;
            return a;
        }
        if (a.hi == 0) {
            return {-b.hi, -b.lo, a.exact && b.exact, b.blocks};
        }
        const auto align = [](cholesky_pair &x, int target) {
            while (x.blocks < target) {
                x.hi = rounded(x.hi * 0x1p-256);
                x.lo = rounded(x.lo * 0x1p-256);
                ++x.blocks;
            }
            x.exact &= magnitude(x.hi) >= std::numeric_limits<T>::min();
        };
        if (a.blocks < b.blocks) {
            align(a, b.blocks);
        } else if (b.blocks < a.blocks) {
            align(b, a.blocks);
        }
        auto result = difference(a, b);
        result.blocks = a.blocks;
        return result.normalized();
    }

    // Operate on the significands only. The quotient below combines scales.
    static constexpr cholesky_pair product(cholesky_pair a, cholesky_pair b) {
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
        result.exact = a.exact && b.exact && e == 0;
        return result;
    }

    static constexpr cholesky_pair update(cholesky_pair x, cholesky_pair y,
                                          cholesky_pair d) {
        if ((x.exact && x.hi == 0) || (y.exact && y.hi == 0)) {
            return {};
        }
        const auto p = product(x, y);
        // Avoid a shared rounded reciprocal in fast-math builds.
        const T q = rounded(p.hi / rounded(d.hi));
        const auto back = product(d, cholesky_pair{q});
        const auto rem = difference(p, back);
        auto result = sum(q, rem.hi / d.hi);
        // x*y can need two components even when its quotient fits one.
        // For exact operands both products have exact Dekker expansions.
        result.exact =
            x.exact && y.exact && d.exact && p.hi == back.hi && p.lo == back.lo;
        result.blocks = x.blocks + y.blocks - d.blocks;
        return result.normalized();
    }

    // Grow a nonoverlapping expansion by at most one component.
    struct part {
        T value;
        int blocks;
    };
    static constexpr void add(const auto &at, std::size_t &used, T value,
                              int blocks) {
        using pair = cholesky_pair;
        if (value == 0)
            return;
        auto x = pair{value, 0, true, blocks}.normalized();
        std::size_t out = 0;
        for (std::size_t k = 0; k < used; ++k) {
            const auto y = at(k);
            if (x.hi == 0) {
                x = pair{y.value, 0, true, y.blocks};
                continue;
            }
            // Distant normalized blocks cannot overlap. Shifting them
            // to a common exponent would risk flushing the smaller one.
            if (x.blocks + 1 < y.blocks) {
                at(out++) = {x.hi, x.blocks};
                x = pair{y.value, 0, true, y.blocks};
            } else if (y.blocks + 1 < x.blocks) {
                at(out++) = y;
            } else {
                const int b = std::max(x.blocks, y.blocks);
                const auto p =
                    pair::sum(x.blocks == b ? x.hi : x.hi * 0x1p-256,
                              y.blocks == b ? y.value : y.value * 0x1p-256);
                if (p.lo != 0) {
                    const auto lo = pair{p.lo, 0, true, b}.normalized();
                    at(out++) = {lo.hi, lo.blocks};
                }
                x = pair{p.hi, 0, true, b}.normalized();
            }
        }
        if (x.hi != 0)
            at(out++) = {x.hi, x.blocks};
        used = out;
    }

    // Dividing each Schur term separately leaves a residual even in
    // 1/3 + 2/3 - 1. For exact operands, collect the numerator over a
    // common denominator first. Use a small local expansion, deferring
    // to the general factorization if a product needs more space.
    struct expansion {
        static constexpr std::size_t capacity = 8;
        part terms[capacity]{};
        std::size_t used = 0;

        constexpr bool append(T v, int blocks) {
            if (v == 0)
                return true;
            const auto at = [&](std::size_t k) -> part & { return terms[k]; };
            if (used == capacity) {
                // A cancellation can leave several short residuals.
                // Reinsert largest first to merge adjacent parts before
                // abandoning the exact correction. Keep the same budget.
                const auto old = *this;
                used = 0;
                for (std::size_t k = capacity; k > 0; --k) {
                    const auto x = old.terms[k - 1];
                    add(at, used, x.value, x.blocks);
                }
                if (used == capacity)
                    return false;
            }
            add(at, used, v, blocks);
            return true;
        }

        constexpr bool accumulate(const expansion &x, T factor, int blocks) {
            if (factor == 0)
                return true;
            for (std::size_t k = 0; k < x.used; ++k) {
                const auto [v, shift] = x.terms[k];
                const auto p = product({v}, {factor});
                if (!append(p.hi, shift + blocks) ||
                    !append(p.lo, shift + blocks))
                    return false;
            }
            return true;
        }

        constexpr cholesky_pair value() const {
            cholesky_pair r{};
            for (std::size_t k = used; k > 0; --k) {
                auto [v, shift] = terms[k - 1];
                r = r - cholesky_pair{-v, 0, true, shift};
            }
            return r;
        }
    };

    struct fraction {
        expansion num{}, den{};

        constexpr explicit fraction(cholesky_pair a) {
            num.append(a.hi, a.blocks);
            den.append(1, 0);
        }

        constexpr bool subtract(cholesky_pair x, cholesky_pair y,
                                cholesky_pair d) {
            if ((x.exact && x.hi == 0) || (y.exact && y.hi == 0))
                return true;
            if (!x.exact || !y.exact || !d.exact)
                return false;
            const auto p = product(x, y);
            // (num / den) - (x*y / d) = (num*d - den*x*y) / (den*d).
            expansion next{};
            if (!next.accumulate(num, d.hi, d.blocks) ||
                !next.accumulate(den, -p.hi, x.blocks + y.blocks) ||
                !next.accumulate(den, -p.lo, x.blocks + y.blocks))
                return false;
            num = next;
            next.used = 0;
            if (!next.accumulate(den, d.hi, d.blocks))
                return false;
            den = next;
            return true;
        }

        constexpr cholesky_pair value() const {
            return update(num.value(), {1}, den.value());
        }
    };

    // For the leading block B and cross columns x = A[:j,i],
    // y = A[:j,j], B*x = lambda*x and y^T*x = 0 imply
    // y^T*inv(B)*x = 0. If Aij is also zero, (x,0) remains an
    // eigenvector of the next leading block. Reuse that proof across
    // this row. Any inexact operation falls back to the general minor.
    template <class Index, bool float_inputs> struct eigen_prefix {
        Index row{}, order{};

        constexpr bool orthogonal(Index i, Index j, const auto &element) {
            const auto dot = [&](Index r) {
                cholesky_pair result{};
                for (Index k = 0; k < j && result.exact; ++k) {
                    if constexpr (float_inputs) {
                        // Every float32 product fits exactly in double.
                        const T x = element(i, k), y = element(r, k);
                        result = sum(result.hi, -x * y);
                    } else {
                        const auto x =
                            cholesky_pair{element(i, k)}.normalized();
                        const auto y =
                            cholesky_pair{element(r, k)}.normalized();
                        auto p = product(x, y);
                        p.blocks = x.blocks + y.blocks;
                        result = result - p;
                    }
                }
                return result.normalized();
            };
            const auto cross = dot(j);
            if (!cross.exact || cross.hi != 0)
                return false;
            if (row != i || order != j) {
                cholesky_pair eigenvalue{};
                for (Index r = 0; r < j; ++r) {
                    const auto x = cholesky_pair{element(i, r)}.normalized();
                    const auto d = dot(r);
                    if (!d.exact)
                        return false;
                    if (x.hi == 0) {
                        if (d.hi != 0)
                            return false;
                        continue;
                    }
                    const auto q = update(d, {-1}, x);
                    if (!q.exact || q.hi == 0)
                        return false;
                    if (eigenvalue.hi != 0 && (q.hi != eigenvalue.hi ||
                                               q.blocks != eigenvalue.blocks))
                        return false;
                    eigenvalue = q;
                }
            }
            return true;
        }
    };

    // Try x = B[:,r] a + B[:,s] b before the bordered minor. Even
    // a small minor can exhaust its expansion budget on scaled input.
    // Project away r before proposing s. The scores are only a heuristic.
    // Check the identity on every remaining row before using it, in
    // linear time and with the same bounded expansions as the minor.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    two_column_update(Index x, Index y, Index order, Index r, const auto &at) {
        const auto d = at(r, r), u = at(x, r);
        Index s = r;
        cholesky_pair best{};
        for (Index k = 0; k < order; ++k) {
            if (k == r)
                continue;
            const auto h = at(r, k);
            const auto v = at(x, k) - update(u, h, d);
            if (v.hi == 0)
                continue;
            const auto diag = at(k, k) - update(h, h, d);
            if (!(diag.hi > 0))
                continue;
            const auto score = update(v, v, diag);
            if (best.hi == 0 || score.blocks > best.blocks ||
                (score.blocks == best.blocks && score.hi > best.hi)) {
                s = k;
                best = score;
            }
        }
        if (s == r)
            return {};

        // Cramer's rule gives a = nr / den, b = ns / den. Each 2x2
        // determinant has at most four parts. Defer division until
        // after cancellation, including for the final Schur entry.
        const auto det = [](cholesky_pair a, cholesky_pair b, cholesky_pair c,
                            cholesky_pair d) {
            static_assert(expansion::capacity >= 4);
            expansion result{};
            const auto p = product(a, b), q = product(c, d);
            result.append(p.hi, a.blocks + b.blocks);
            result.append(p.lo, a.blocks + b.blocks);
            result.append(-q.hi, c.blocks + d.blocks);
            result.append(-q.lo, c.blocks + d.blocks);
            return result;
        };
        const auto h = at(r, s), g = at(s, s), v = at(x, s);
        const auto den = det(d, g, h, h);
        const auto nr = det(u, g, v, h);
        const auto ns = det(d, v, h, u);
        const auto divisor = den.value();
        if (!(divisor.hi > 0))
            return {};
        const auto residual = [&](Index k, expansion &sum) {
            const auto t = at(x, k), a = at(r, k), b = at(s, k);
            return sum.accumulate(den, t.hi, t.blocks) &&
                   sum.accumulate(nr, -a.hi, a.blocks) &&
                   sum.accumulate(ns, -b.hi, b.blocks);
        };
        for (Index k = 0; k < order; ++k) {
            if (k == r || k == s)
                continue;
            expansion check{};
            if (!residual(k, check) || check.used != 0)
                return {};
        }
        expansion num{};
        if (!residual(y, num))
            return {};
        return update(num.value(), {1}, divisor);
    }

    // If x = c B[:,r] for the positive definite leading block B, then
    // y^T inv(B) x = c y_r. Cauchy-Schwarz puts the maximum of x_k^2/B_kk
    // at r. A rounded score only proposes a column. Verify each quotient
    // exactly before using the identity, even beyond the minor budget.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    column_update(Index x, Index y, Index order, const auto &element) {
        const auto at = [&](Index i, Index j) {
            return cholesky_pair{element(i, j)}.normalized();
        };
        Index r = 0;
        cholesky_pair best{};
        for (Index k = 0; k < order; ++k) {
            const auto v = at(x, k);
            if (v.hi == 0)
                continue;
            const auto score = update(v, v, at(k, k));
            if (best.hi == 0 || score.blocks > best.blocks ||
                (score.blocks == best.blocks && score.hi > best.hi)) {
                r = k;
                best = score;
            }
        }
        if (best.hi == 0)
            return at(x, y);
        const auto u = at(x, r), d = at(r, r);
        for (Index k = 0; k < order; ++k) {
            if (k == r)
                continue;
            const auto q = update(u, at(r, k), d);
            const auto v = at(x, k);
            if (!q.exact || q.hi != v.hi || q.blocks != v.blocks) {
                return two_column_update(x, y, order, r, at);
            }
        }
        fraction result(at(x, y));
        if (!result.subtract(u, at(y, r), d))
            return {};
        return result.value();
    }

    // A common divisor of the coefficients need not occur on B's
    // diagonal. Use continued fractions on each significand to propose
    // an odd denominator. Powers of two are already representable.
    // Stop at the square root of the precision range, where adjacent
    // fractions can be indistinguishable. No approximation is trusted
    // until the full matrix identity below has been verified.
    static constexpr std::uint64_t odd_denominator(T x) {
        if (x == 0)
            return 1;
        if (!core::is_finite_value(x))
            return 0;
        x = magnitude(x);
        while (x >= 1)
            x *= T{0.5};
        while (x < T{0.5})
            x *= 2;
        constexpr auto bound = std::uint64_t{1}
                               << (std::numeric_limits<T>::digits / 2);
        T a = 1;
        std::uint64_t prev = 0, q = 1;
        for (;;) {
            const T div = rounded(a / x);
            if (!(div >= 1 && div <= bound))
                return 0;
            const auto n = static_cast<std::uint64_t>(div);
            if (n > (bound - prev) / q)
                return 0;
            const auto next = prev + n * q;
            const T r = rounded(a - rounded(T(n) * x));
            if (magnitude(r) <= 8 * std::numeric_limits<T>::epsilon() * next) {
                auto den = next;
                while (den % 2 == 0)
                    den /= 2;
                return den;
            }
            a = x;
            x = r;
            prev = q;
            q = next;
        }
    }

    // A coupling x can be a combination of many columns of the leading
    // block B. For B = S L D L^T S the stored row is (S L)^-1 x, so one
    // back substitution proposes c = B^-1 x. Reuse the expansion scratch
    // after the Schur sum is consumed. Only the exact check below can
    // authorize replacing that sum by y^T c.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    combination(Index x, Index y, Index order, const auto &ld,
                const auto &scale, const auto &element, const auto &at) {
        Index pivot = 0;
        cholesky_pair peak{};
        for (Index k = 0; k < order; ++k) {
            const auto v = ld(x, k);
            if (v.hi != 0 &&
                (peak.hi == 0 || v.blocks > peak.blocks ||
                 (v.blocks == peak.blocks &&
                  magnitude(v.hi) > magnitude(peak.hi)))) {
                peak = v;
                pivot = k;
            }
        }
        const auto project = [&](cholesky_pair d)
            -> std::optional<cholesky_pair> {
            const auto rhs = [&](Index k) {
                const auto b = ld(x, k);
                return d.hi == 1 && d.blocks == 0 ? b : update(b, d, {1});
            };
            const auto largest = rhs(pivot);
            const auto coefficient = [&](Index k) {
                const auto p = at(k);
                return cholesky_pair{p.value, 0, true, p.blocks};
            };
            for (Index end = order; end > 0; --end) {
                const Index k = end - 1;
                auto v = rhs(k);
                for (Index h = end; h < order; ++h) {
                    if (at(h).value != 0)
                        v = v - update(ld(h, k), coefficient(h), {1});
                }
                // Suppress roundoff in a candidate zero, never in the
                // verification. Keep coefficients in their own exponent blocks.
                const auto gap = largest.blocks - v.blocks;
                if (v.hi == 0 || gap > 1 ||
                    (gap >= 0 && magnitude(v.hi) * (gap ? T{0x1p-256} : T{1}) <
                                     std::numeric_limits<T>::epsilon() *
                                         magnitude(largest.hi))) {
                    at(k) = {};
                } else {
                    const auto q = update(v, {1}, ld(k, k)).scaled(scale(k));
                    at(k) = {q.hi, q.blocks};
                }
            }
            // The rounded coefficients must reproduce every original
            // entry of d*x exactly. A nonzero residual or an exhausted
            // expansion leaves the prior LDL estimate untouched.
            for (Index r = 0; r <= order; ++r) {
                const Index row = r == order ? y : r;
                const auto a = cholesky_pair{element(x, row)}.normalized();
                expansion rem{};
                const auto target = product(a, d);
                rem.append(target.hi, a.blocks + d.blocks);
                rem.append(target.lo, a.blocks + d.blocks);
                for (Index k = 0; k < order; ++k) {
                    if (at(k).value == 0)
                        continue;
                    const auto b = cholesky_pair{element(row, k)}.normalized();
                    const auto p = product(b, coefficient(k));
                    const int blocks = b.blocks + at(k).blocks;
                    if (!rem.append(-p.hi, blocks) || !rem.append(-p.lo, blocks))
                        return {};
                }
                if (r == order)
                    return update(rem.value(), {1}, d);
                if (rem.used)
                    return {};
            }
            return {};
        };
        if (auto v = project({1}))
            return v;
        // Recover a common denominator even if it appears only after
        // solving the system. Bound the LCM to an exact integer in T.
        constexpr auto bits = std::min(63, std::numeric_limits<T>::digits);
        constexpr auto bound = std::uint64_t{1} << bits;
        std::uint64_t den = 1;
        for (Index k = 0; k < order; ++k) {
            const auto q = odd_denominator(at(k).value);
            const auto factor = q / std::gcd(q, den);
            if (factor == 0 || factor > bound / den) {
                den = 0;
                break;
            }
            den *= factor;
        }
        if (den > 1) {
            if (auto v = project({T(den)}))
                return v;
        }
        // The combination can be rational. Factor out a common scale
        // from the leading block by solving B*c = Bpp*x instead, with
        // the strongest coupling as pivot. Prove this relation on the
        // original matrix and divide only after cancellation.
        const auto d = cholesky_pair{element(pivot, pivot)}.normalized();
        return project(d);
    }

    // Coupled columns can contain rounded divisions already. A bordered
    // minor divided by its leading minor gives the original Schur entry
    // without intermediate division. Limit the order of this O(m^4)
    // correction to 17 (16 predecessors) and the expansions to eight
    // parts. If either budget runs out, the scaled LDL retry can still
    // certify a combination before relying on its numerical estimate.
    template <class Index, bool float_inputs>
    static constexpr std::optional<cholesky_pair>
    bordered(Index i, Index j, const auto &ld, const auto &element,
             eigen_prefix<Index, float_inputs> &prefix) {
        if (i != j && prefix.orthogonal(i, j, element)) {
            const T a = element(i, j);
            if (!core::detail::truth(a)) {
                prefix.row = i;
                prefix.order = j + 1;
            }
            return cholesky_pair{a}.normalized();
        }
        if (i != j) {
            if (auto r = column_update(i, j, j, element))
                return r;
            if (auto r = column_update(j, i, j, element))
                return r;
        }
        constexpr unsigned limit = 17;
        Index active[limit - 1]{};
        unsigned count = 0;
        // Take the closure of both rows under earlier LDL dependencies.
        // Unrelated columns must not count toward the budget.
        for (Index end = j; end > 0; --end) {
            const Index k = end - 1;
            const auto depends = [&](Index row) {
                const auto &x = ld(row, k);
                return !x.exact || x.hi != 0;
            };
            bool needed = depends(i) || depends(j);
            for (unsigned h = 0; !needed && h < count; ++h) {
                needed = depends(active[h]);
            }
            if (needed) {
                if (count == limit - 1)
                    return {};
                active[count++] = k;
            }
        }
        // Border the characteristic polynomial by one row and column
        // at a time (Samuelson-Berkowitz). Its constant term is the
        // signed determinant. For a border (x, y^T, a), update
        // c'_h = c_h - a*c_(h-1) - y^T*v_(h-2) with v_(-1) = 0.
        // Two alternating buffers suffice for the Krylov vectors.
        expansion coeff[limit + 1]{}, buffer[2][limit]{};
        auto *v = buffer[0];
        auto *next = buffer[1];
        coeff[0].append(1, 0);
        const auto add_product = [](expansion &out, const expansion &x, T a) {
            if (!core::detail::truth(a))
                return true;
            const auto f = cholesky_pair{a}.normalized();
            return out.accumulate(x, f.hi, f.blocks);
        };
        cholesky_pair den{};
        for (unsigned m = 0; m <= count; ++m) {
            if (m == count)
                den = coeff[m].value();
            const Index row = m == count ? i : active[m];
            const Index col = m == count ? j : active[m];
            const T a = element(row, col);
            expansion prior = coeff[0];
            for (unsigned h = 1; h <= m + 1; ++h) {
                const auto old = coeff[h];
                if (!add_product(coeff[h], prior, -a))
                    return {};
                for (unsigned k = 0; k < m; ++k) {
                    if (h > 1 && !add_product(coeff[h], v[k],
                                              -element(row, active[k]))) {
                        return {};
                    }
                    if (h > m)
                        continue;
                    // v_l = A v_(l-1) + c_l x, with v_0 = x.
                    next[k].used = 0;
                    if (!add_product(next[k], prior, element(active[k], col)))
                        return {};
                    for (unsigned l = 0; h > 1 && l < m; ++l) {
                        if (!add_product(next[k], v[l],
                                         element(active[k], active[l]))) {
                            return {};
                        }
                    }
                }
                std::swap(v, next);
                prior = old;
            }
        }
        // The signs of two successive constant terms are opposite
        // relative to the determinants they represent.
        if (den.hi == 0)
            return {};
        return update(coeff[count + 1].value(), {-1}, den);
    }
};

constexpr std::size_t cholesky_offset(std::size_t i) {
    return i % 2 ? i * (i / 2 + 1) : (i / 2) * (i + 1);
}

// A float32 factor can still be live when a retry needs the second
// packed triangle, row scales and two expansion parts per row. Bound
// their combined static storage without changing the public shape.
template <class T, class Matrix>
constexpr auto cholesky_rows(const Matrix &src) {
    using pair = cholesky_pair<T>;
    constexpr auto n =
        std::min(Matrix::static_extent(0), Matrix::static_extent(1));
    constexpr auto row = sizeof(T) + 2 * sizeof(typename pair::part);
    constexpr auto packed = sizeof(pair) + sizeof(T);
    constexpr bool small =
        n <= factorization_stack_bytes / row &&
        cholesky_offset(n) * packed + n * row <= factorization_stack_bytes;
    return core::extents < std::size_t, small ? n : core::dyn > {src.extent(0)};
}

template <class T, class Rows>
constexpr auto cholesky_storage(const Rows &rows) {
    constexpr auto dim = Rows::static_extent(0);
    constexpr auto count = dim == core::dyn ? core::dyn : cholesky_offset(dim);
    return core::make_tensor<T>(
        core::extents<std::size_t, count>{cholesky_offset(rows.extent(0))});
}

template <class calc_t, class T, class Matrix>
constexpr bool cholesky_retry(const Matrix &src, const auto &dst,
                              const auto &entry) {
    using pair = cholesky_pair<T>;
    using index_t = typename Matrix::index_type;
    const auto n = src.extent(0);
    const auto rows = cholesky_rows<T>(src);
    auto tmp = cholesky_storage<pair>(rows);
    auto scale = core::make_tensor<T>(rows);
    // A partial sum of the off-diagonal updates can dwarf both Aij
    // and the final answer. Keep a nonoverlapping expansion until all
    // terms have been added. Each update contributes at most two parts.
    // Reuse the same storage for the diagonal's triangular solve.
    using part = typename pair::part;
    struct slot {
        part terms[2];
    };
    auto scratch = core::make_tensor<slot>(rows);
    const auto at = [&](std::size_t k) -> part & {
        return scratch(k / 2).terms[k % 2];
    };
    const auto z = [&](index_t k) -> T & { return scratch(k).terms[0].value; };
    const auto ld = [&](index_t i, index_t j) -> pair & {
        return tmp(cholesky_offset(i) + j);
    };

    typename pair::template eigen_prefix<index_t, std::same_as<calc_t, float>>
        prefix{};
    const auto read = [&](index_t i, index_t j) {
        return cholesky_value<calc_t, T>(entry(src, i, j));
    };
    // Equilibrate by exact powers of two before splitting products.
    // Normalized diagonals are in [1,4), even for very different scales.
    for (index_t i = 0; i < n; ++i) {
        T d = read(i, i);
        if (!usable_diagonal(d))
            return false;
        scale(i) = 1;
        if constexpr (core::detail::binary_float<T>) {
            if (core::detail::subnormal(d)) {
                d = core::detail::scale_up_64(d);
                scale(i) = T{0x1p-32};
            }
        }
        while (d >= 4) {
            d *= T{0.25};
            scale(i) *= 2;
        }
        while (d < 1) {
            d *= 4;
            scale(i) *= T{0.5};
        }
        // For A = S L D L^T S retain D and the strict lower part of S L D.
        // Delaying division by D keeps exact quotients such as 3072^2 / 9
        // exact even when 3072 / 9 is inexact. Keeping row i in its own
        // units avoids losing small, representable off-diagonal factors.
        for (index_t j = 0; j <= i; ++j) {
            const T a = i == j ? d : read(i, j);
            if (!core::is_finite_value(a))
                return false;
            const pair initial =
                i == j ? pair{d} : pair{a}.normalized().scaled(scale(j));
            pair r = initial;
            std::size_t used = 0;
            // An off-diagonal entry with two predecessors requires
            // at least four rows. Exclude shorter fixed shapes here.
            constexpr auto extent = Matrix::static_extent(0);
            const bool expand =
                (extent == core::dyn || extent >= 4) && i != j && j > 1;
            auto peak = r;
            for (index_t k = 0; k < j; ++k) {
                const auto b = ld(j, k).scaled(scale(j));
                const auto c = i == j ? b : ld(i, k);
                const auto term = pair::update(c, b, ld(k, k));
                if (expand) {
                    if (term.hi != 0 &&
                        (peak.hi == 0 || term.blocks > peak.blocks ||
                         (term.blocks == peak.blocks &&
                          magnitude(term.hi) > magnitude(peak.hi)))) {
                        peak = term;
                    }
                    pair::add(at, used, term.hi, term.blocks);
                    pair::add(at, used, term.lo, term.blocks);
                    r.exact &= term.exact;
                } else {
                    r = r - term;
                }
            }
            // Subtract largest first so leading cancellations expose
            // the smaller parts before rounding to a pair.
            while (used != 0) {
                const auto p = at(--used);
                r = r - pair{p.value, 0, true, p.blocks};
            }
            // Crossing a normalization boundary can change blocks by
            // one even for almost equal magnitudes. Compare them on
            // the same scale before running the bordered correction.
            const auto gap = peak.blocks - r.blocks;
            constexpr T rel = sqrt(std::numeric_limits<T>::epsilon());
            bool proven = r.exact;
            if (!proven &&
                (r.hi == 0 || gap > 1 ||
                 (gap >= 0 && magnitude(r.hi) * (gap ? T{0x1p-256} : T{1}) <
                                  rel * magnitude(peak.hi)))) {
                // The exact numerator also certifies a tiny diagonal's
                // sign. Its quotient may still be rounded, so do not
                // mark the resulting LDL entry exact for later columns.
                typename pair::fraction exact(initial);
                bool possible = true;
                for (index_t k = 0; k < j && possible; ++k) {
                    auto x = ld(i, k);
                    if (i == j)
                        x = x.scaled(scale(i));
                    possible =
                        exact.subtract(x, ld(j, k).scaled(scale(j)), ld(k, k));
                }
                if (possible) {
                    r = exact.value();
                    proven = true;
                } else {
                    const auto element = [&](index_t row, index_t col) {
                        return read(std::max(row, col), std::min(row, col));
                    };
                    auto rem = pair::bordered(i, j, ld, element, prefix);
                    if (!rem && i != j) {
                        rem = pair::combination(i, j, j, ld, scale, element,
                                                at);
                        if (!rem)
                            rem = pair::combination(j, i, j, ld, scale, element,
                                                    at);
                    }
                    if (rem) {
                        r = rem->scaled(scale(j));
                        if (i == j) {
                            // A ratio of consecutive principal minors gives
                            // the pivot in original units. Apply S^-1 on
                            // both sides separately to avoid squaring S.
                            r = r.scaled(scale(i));
                            proven = true;
                        }
                    }
                }
            }
            if (i != j) {
                ld(i, j) = r;
                continue;
            }
            if (!(r.hi > 0 && core::is_finite_value(r.hi))) {
                return false;
            }
            if (proven) {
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
                    const auto x = ld(row, k).scaled(scale(row));
                    const auto &p = ld(k, k);
                    const T l =
                        pair::restore(x.hi / p.hi, 2 * (x.blocks - p.blocks));
                    v -= z(row) * l;
                }
                z(k) = v;
                bound += v * v;
                connected += v != 0;
            }
            if (!(pair::restore(r.hi, 2 * r.blocks) >
                  64 * eps * eps * connected * bound)) {
                return false;
            }
            ld(i, i) = r;
        }
    }
    for (index_t j = 0; j < n; ++j) {
        const T root = sqrt(ld(j, j).hi);
        const int shift = ld(j, j).blocks;
        // An exact positive pivot can still yield a zero diagonal in
        // the requested calculation dtype, even with a wider output.
        using output_t =
            typename std::remove_cvref_t<decltype(dst)>::value_type;
        const auto diagonal = cholesky_value<calc_t, output_t>(
            pair::restore(root * scale(j), shift));
        if (!usable_diagonal(diagonal))
            return false;
        entry(dst, j, j) = diagonal;
        for (index_t i = j + 1; i < n; ++i) {
            const auto &x = ld(i, j);
            const T value = pair::restore(x.hi / root, 2 * x.blocks - shift);
            entry(dst, i, j) = cholesky_value<calc_t, output_t>(value);
            entry(dst, j, i) = 0;
        }
    }
    return true;
}

// Direct row Cholesky for ordinary binary32/64 input. FAST uses the
// requested calculation type. BALANCED widens binary32 before factoring
// and can restart from the stable source if a check is inconclusive.
// Only the unselected triangle of the destination holds temporary bounds.
template <class Calc, class Work, bool Balanced, class Out, class I>
[[nodiscard]] constexpr bool
direct_cholesky(I n, const Out &dst, const auto &entry, const auto &read,
                const auto &work) {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#endif
    using core::detail::fp_magnitude;
    using mdtensor::ufunc::detail::scalar_sqrt;
    constexpr Work eps = std::numeric_limits<Work>::epsilon();
    constexpr Work limit = sizeof(Calc) == 4 ? 0x1p32 : 0x1p256;
    // Retain room for products even on indefinite inputs. A factor
    // larger than sqrt(Aii) cannot belong to a positive definite row.
    constexpr Work cap = scalar_sqrt(limit);
    constexpr Work rel = 32 * scalar_sqrt(eps);
    const Work tolerance = Balanced ? scalar_sqrt(2 * n * eps) : 4 * n * eps;
    Work peak = 0;
    for (I i = 0; i < n; ++i) {
        const Work aii = read(i, i);
        if (!(aii >= 1 / limit && aii <= limit))
            return false;
        peak = std::max(peak, aii);
        Work squares = 0;
        Work influence = 0;
        I first = 0;
        for (I j = 0; j < i; ++j) {
            const Work aij = read(i, j);
            const auto bits = fp_magnitude(aij);
            if (!bits) {
                // Long zero prefixes cost quadratic work per row. Avoid
                // the extra branch on small fixed-size control matrices.
                if (n > 8 && first == j) {
                    work(i, j) = 0;
                    ++first;
                    continue;
                }
            } else if (bits > fp_magnitude(limit) ||
                       bits < fp_magnitude(1 / limit)) {
                return false;
            }
            Work sum = 0;
            for (I k = first; k < j; ++k) {
                const Work product = static_cast<Work>(work(i, k)) *
                                     static_cast<Work>(work(j, k));
#if defined(REAL_GCC) && REAL_GCC >= 12
                // Preserve the same rounding on both triangle layouts.
                sum += __builtin_assoc_barrier(product);
#if defined(__ASSOCIATIVE_MATH__)
                sum = __builtin_assoc_barrier(sum);
#endif
#else
                sum += product;
#endif
            }
            Work divisor = static_cast<Work>(work(j, j));
            if constexpr (Balanced) {
                // Cauchy-Schwarz bounds the absolute update by the largest
                // diagonal. Distinguish structural zeros from cancellation.
                if (first < j && magnitude(aij - sum) <= rel * peak) {
                    if (aij != 0)
                        return false;
                    for (I k = first; k < j; ++k)
                        if (work(i, k) != 0 && work(j, k) != 0)
                            return false;
                }
            } else {
                // A zero input can acquire a subnormal update that becomes
                // normal after division by a small pivot. Re-evaluate that
                // dot and scale its divisor by the same power of two. The
                // bounds on earlier rows leave room for these shifts.
                constexpr Work floor = std::numeric_limits<Work>::min() / eps;
                if (!bits && first < j && magnitude(sum) <= floor) {
                    constexpr Work scale = sizeof(Work) == 4 ? 0x1p64 : 0x1p256;
                    sum = 0;
                    for (I k = first; k < j; ++k) {
                        const Work u = work(i, k), v = work(j, k);
                        if (u == 0 || v == 0)
                            continue;
                        // Reassociation must not move scaling past u*v.
                        using pair = cholesky_pair<Work>;
                        const Work scaled = pair::rounded(u * scale);
                        const Work term = pair::rounded(scaled * v);
                        // Keep at least a normal ulp even on cancellation.
                        if (magnitude(term) < floor)
                            return false;
                        sum += term;
                    }
                    divisor *= scale;
                }
            }
            const Work delta = aij - sum;
            const Work x = delta / divisor;
            if (magnitude(x) > cap)
                return false;
            if constexpr (!Balanced) {
                // A vanished factor can corrupt subsequent columns.
                if (delta != 0 &&
                    magnitude(x) < std::numeric_limits<Work>::min())
                    return false;
            }
            work(i, j) = x;
            squares += x * x;
            influence += magnitude(x) * static_cast<Work>(entry(dst, j, n - 1));
        }
        const Work pivot = aii - squares;
        if (!(pivot > tolerance * aii))
            return false;
        const Work root = scalar_sqrt(pivot);
        work(i, i) = root;
        // A chain of individually plausible pivots may amplify early
        // rounding enough to hide a singular last row.
        const Work growth = 1 + influence / root;
        if (growth * growth * tolerance >= 1)
            return false;
        if (i + 1 < n)
            entry(dst, i, n - 1) = growth;
    }

    for (I i = 0; i < n; ++i) {
        if constexpr (!std::same_as<Calc, Work>) {
            for (I j = 0; j <= i; ++j)
                entry(dst, i, j) =
                    cholesky_value<Calc, typename Out::value_type>(work(i, j));
        }
        for (I j = 0; j < i; ++j)
            entry(dst, j, i) = 0;
    }
    return true;
}

template <class calc_t, core::Accuracy accuracy, class Src, class Dst>
[[nodiscard]] constexpr bool adaptive_cholesky(const Src &src, const Dst &dst,
                                               const auto &entry) {
    // Early rounding of a factor can reverse the sign of a later pivot,
    // even when that pivot is well outside its local rounding tolerance.
    constexpr bool widen = std::same_as<calc_t, float>;
    using work_t = std::conditional_t<widen, double, calc_t>;
    using output_t = typename Dst::value_type;
    using index_t = typename Src::index_type;
    const index_t n = src.extent(0);

    const auto read = [&](index_t i, index_t j) {
        return detail::cholesky_value<calc_t, work_t>(entry(src, i, j));
    };

    const auto factor = [&](const auto &work) {
#if defined(__clang__) && __clang_major__ >= 12
    // Keep reductions and divisions consistent for either triangle.
#pragma float_control(precise, on)
#endif
        work_t first_diagonal = 0, last_diagonal = 0;
        const auto diagonal = [&](index_t k) -> work_t {
            if (k == 0)
                return first_diagonal;
            if (k + 1 == n - 1)
                return last_diagonal;
            return core::detail::fp_cast<work_t>(entry(dst, k, k + 1));
        };
        // A common column with no prior dependencies contributes
        // Aik*Ajk/Akk. Recompute just this entry from those columns
        // without refactoring an unrelated trailing block.
        using pair = detail::cholesky_pair<work_t>;
        const auto independent = [&](index_t i, index_t j,
                                     work_t aij) -> std::optional<pair> {
            // Check dependencies before building any exact fractions.
            for (index_t k = 1; k < j; ++k) {
                if (work(i, k) == 0 || work(j, k) == 0)
                    continue;
                for (index_t h = 0; h < k; ++h) {
                    if (work(k, h) != 0)
                        return {};
                }
            }
            typename pair::fraction exact(pair{aij}.normalized());
            for (index_t k = 0; k < j; ++k) {
                if (work(i, k) == 0 || work(j, k) == 0)
                    continue;
                const work_t d = diagonal(k);
                const auto original = [&](index_t row) {
                    const work_t x =
                        !widen && d == 1 ? work(row, k) : read(row, k);
                    return pair{x}.normalized();
                };
                if (!exact.subtract(original(i), original(j),
                                    pair{d}.normalized()))
                    return {};
            }
            return exact.value();
        };
        typename pair::template eigen_prefix<index_t, widen> prefix{};
        const auto corrected = [&](index_t i, index_t j,
                                   work_t aij) -> std::optional<work_t> {
            auto rem = independent(i, j, aij);
            if (!rem) {
                rem = pair::bordered(
                    i, j,
                    [&](index_t row, index_t k) {
                        return pair{static_cast<work_t>(work(row, k))};
                    },
                    [&](index_t row, index_t k) {
                        return read(std::max(row, k), std::min(row, k));
                    },
                    prefix);
                if (!rem)
                    return {};
            }
            const work_t value = pair::restore(rem->hi, 2 * rem->blocks);
            if (rem->hi != 0 &&
                detail::magnitude(value) < std::numeric_limits<work_t>::min()) {
                return {};
            }
            return value;
        };
        for (index_t i = 0; i < n; ++i) {
            const work_t aii = read(i, i);
            if (!detail::usable_diagonal(aii))
                return false;
            // A tiny diagonal may lose an entire sum of squares before
            // the pivot or its local tolerance can be evaluated.
            if (aii < std::numeric_limits<work_t>::min()) {
                return detail::cholesky_retry<calc_t, work_t>(src, dst, entry);
            }
            // Keep original diagonals for independent pivots and local
            // error bounds. Row zero and the last column hold growth.
            if (i == 0)
                first_diagonal = aii;
            else if (i + 1 == n - 1)
                last_diagonal = aii;
            else if (i + 1 < n - 1)
                entry(dst, i, i + 1) = core::detail::fp_cast<output_t>(aii);
            index_t first = 0;
            work_t pivot = aii;
            if constexpr (widen) {
                // Store the unscaled columns L(:,k)*D(k) below D. In a
                // Schur update, subtract the products before dividing by
                // the pivot. In particular both products in every leading
                // 2x2 minor of float32 data are exact in double. Rounding
                // L(i,k) first can flip the sign of a later pivot.
                for (index_t j = 0; j < i; ++j) {
                    work(i, j) = read(i, j);
                }
                work(i, i) = aii;
                // A small off-diagonal can be lost when two large
                // updates oppose one another, even in double. Screen
                // using Cauchy-Schwarz on the original diagonals.
                constexpr auto e = std::numeric_limits<work_t>::epsilon();
                const work_t rel =
                    2 * n * e / std::numeric_limits<calc_t>::epsilon();
                const work_t check = aii * rel * rel;
                while (first < i && work(i, first) == 0)
                    ++first;
                for (index_t k = first; k < i; ++k) {
                    work_t x = work(i, k);
                    if (first < k && k > 1 && x * x <= check * diagonal(k)) {
                        work_t weight = 0;
                        for (index_t h = first; h < k; ++h) {
                            weight +=
                                detail::magnitude(work(i, h) * work(k, h)) /
                                work(h, h);
                        }
                        if (weight > 0 &&
                            detail::magnitude(x) <= rel * weight) {
                            const auto rem = corrected(i, k, read(i, k));
                            if (!rem) {
                                return detail::cholesky_retry<calc_t, work_t>(
                                    src, dst, entry);
                            }
                            work(i, k) = x = *rem;
                        }
                    }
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
                using limits = std::numeric_limits<work_t>;
                constexpr work_t low = sqrt(limits::min());
                constexpr work_t high = sqrt(limits::max());
                const work_t bound = high / static_cast<work_t>(n);
                // Below this scale a flushed product can cost more than
                // one rounding unit in the update.
                constexpr work_t floor = limits::min() / limits::epsilon();
                const work_t tiny = floor * n;
                // Cauchy-Schwarz bounds the absolute sum by sqrt(Aii*Ajj).
                // Every earlier pivot j > 0 passed the test below, hence
                // sqrt(Ajj) <= Ljj / sqrt(min_tol). This cheap prefilter
                // depends only on the two rows, even for disjoint scales.
                constexpr work_t min_tol = sqrt(2 * limits::epsilon());
                const work_t rel = std::max(4 * limits::epsilon() * n,
                                            32 * sqrt(limits::epsilon()));
                const work_t screen = sqrt(aii) * rel;
                const work_t check = screen / sqrt(min_tol);
                for (index_t j = 0; j <= i; ++j) {
                    work_t sum = 0;
                    // An all-zero prefix needs no dot product. Otherwise
                    // start at column zero to keep a fixed loop origin.
                    if (first < j) {
                        for (index_t k = 0; k < j; ++k) {
                            // GCC can contract only the strided triangle
                            // when the contiguous dot product vectorizes.
                            // Keep the same rounding for L and transposed U.
                            const work_t product =
                                static_cast<work_t>(work(i, k)) *
                                static_cast<work_t>(work(j, k));
#if defined(REAL_GCC) && REAL_GCC >= 12
                            sum += __builtin_assoc_barrier(product);
#if defined(__ASSOCIATIVE_MATH__)
                            sum = __builtin_assoc_barrier(sum);
#endif
#else
                            sum += product;
#endif
                        }
                    }
                    if (i != j) {
                        const work_t aij = read(i, j);
                        if (core::detail::subnormal(aij)) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        const work_t root = work(j, j);
                        // Keep the subtraction in range for constant
                        // evaluation.
                        if (!(detail::magnitude(aij) <= limits::max() / 2)) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        work_t delta = aij - sum;
                        const work_t size = detail::magnitude(delta);
                        // max(Aii, Ajj) bounds their geometric mean without
                        // an extra square root per off-diagonal entry.
                        if (first < j &&
                            (size <= tiny ||
                             (size <= check * root &&
                              size <= rel * std::max(aii, diagonal(j))))) {
                            work_t weight = 0;
                            for (index_t k = first; k < j; ++k) {
                                const work_t u = work(i, k), v = work(j, k);
                                if (u == 0 || v == 0)
                                    continue;
                                const work_t term = detail::magnitude(u * v);
                                // Even a product rounded to zero can matter
                                // after division by a small diagonal.
                                if (size <= tiny && term < floor) {
                                    return detail::cholesky_retry<calc_t,
                                                                  work_t>(
                                        src, dst, entry);
                                }
                                weight += term;
                            }
                            if (weight > 0 && size <= rel * weight) {
                                const auto rem = corrected(i, j, aij);
                                if (!rem) {
                                    return detail::cholesky_retry<calc_t,
                                                                  work_t>(
                                        src, dst, entry);
                                }
                                delta = *rem;
                            }
                        }
                        // Keep squares and sums of up to n products in range.
                        if (detail::magnitude(delta) > bound * root) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        const work_t x = delta / root;
                        // A small, normal factor is harmless if its square
                        // is negligible relative to this diagonal.
                        if (delta != 0 && detail::magnitude(x) < low &&
                            (aii <= tiny ||
                             detail::magnitude(x) < limits::min())) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        work(i, j) = x;
                        if (first == j && x == 0)
                            ++first;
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

            // Bound the absolute influence of all earlier columns.
            // Contributions along different paths can reinforce each
            // other, so sum their magnitudes before squaring the bound.
            const work_t root = sqrt(pivot);
            const work_t inv_root = 1 / root;
            work_t growth = 1;
            for (index_t k = first; k < i; ++k) {
                const work_t x = work(i, k);
                growth += detail::magnitude(x) * inv_root *
                          static_cast<work_t>(entry(dst, k, n - 1));
            }
            if (growth * growth * tol >= 1) {
                // Opposite paths can cancel on well-conditioned dense
                // inputs. Refine this bound with row i of F^-1 diag(F)
                // for the current triangular factor F. Row zero of the
                // unused triangle is free once its estimate has been read.
                work_t coeff = inv_root;
                growth = 1;
                for (index_t j = i; j > 0; --j) {
                    for (index_t k = 0; k < j; ++k) {
                        auto &z = entry(dst, 0, k + 1);
                        const work_t prior = j == i ? 0 : z;
                        z = static_cast<output_t>(prior - coeff * work(j, k));
                    }
                    const index_t k = j - 1;
                    work_t term = entry(dst, 0, k + 1);
                    work_t diag = work(k, k);
                    if constexpr (widen) {
                        diag = sqrt(diag);
                        term /= diag;
                    }
                    growth += detail::magnitude(term);
                    if (growth * growth * tol >= 1) {
                        return detail::cholesky_retry<calc_t, work_t>(src, dst,
                                                                      entry);
                    }
                    coeff = term / diag;
                }
            }
            if (i + 1 < n) {
                // Reuse the unselected triangle. The widened path stores
                // L_ik * sqrt(D_k), so absorb 1 / sqrt(D_k) here.
                entry(dst, i, n - 1) =
                    static_cast<calc_t>(widen ? growth * inv_root : growth);
            }
            if constexpr (!widen) {
                work(i, i) = root;
            }
        }

        // Round only the final factor, even for a wider supplied output.
        for (index_t j = 0; j < n; ++j) {
            if constexpr (widen) {
                const auto scale = sqrt(static_cast<work_t>(work(j, j)));
                const auto diagonal =
                    detail::cholesky_value<calc_t, output_t>(scale);
                if (!detail::usable_diagonal(diagonal))
                    return false;
                entry(dst, j, j) = diagonal;
                for (index_t i = j + 1; i < n; ++i) {
                    const work_t value =
                        static_cast<work_t>(work(i, j)) / scale;
                    entry(dst, i, j) =
                        detail::cholesky_value<calc_t, output_t>(value);
                }
            }
            for (index_t i = j + 1; i < n; ++i) {
                entry(dst, j, i) = 0;
            }
        }
        return true;
    };

    const auto run = [&](const auto &work) {
        if constexpr (accuracy == core::Accuracy::BALANCED &&
                      core::detail::binary_float<calc_t>) {
            if (direct_cholesky<calc_t, work_t, true>(n, dst, entry, read,
                                                      work))
                return true;
        }
        return factor(work);
    };

    if constexpr (widen && std::same_as<output_t, float>) {
        // Only a narrow destination needs separate storage. Pack one
        // triangle and retain static storage for small known dimensions.
        auto tmp = detail::cholesky_storage<work_t>(
            detail::cholesky_rows<work_t>(src));
        return run([&](index_t i, index_t j) -> work_t & {
            return tmp(detail::cholesky_offset(i) + j);
        });
    } else {
        return run([&](index_t i, index_t j) -> output_t & {
            return entry(dst, i, j);
        });
    }
}

} // namespace detail

namespace ufunc {

template <bool upper, core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto src = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto dst = core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(src)::index_type;
    // Traverse either triangle as a lower factor.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    if constexpr (accuracy == core::Accuracy::FAST &&
                  core::detail::binary_float<calc_t>) {
        // Do not instantiate the extended precision arithmetic for FAST.
        return detail::direct_cholesky<calc_t, calc_t, false>(
            src.extent(0), dst, entry,
            [&](index_t i, index_t j) {
                return core::detail::fp_cast<calc_t>(entry(src, i, j));
            },
            [&](index_t i, index_t j) -> decltype(auto) {
                return entry(dst, i, j);
            });
    } else {
        return detail::adaptive_cholesky<calc_t, accuracy>(src, dst, entry);
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(P, auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        using In = decltype(in_mds);
        using T = typename In::value_type;
        constexpr auto policy = core::alias_mode_v<out_t>;
        const auto factor = [&](const auto &matrix) {
            core::batch<P::backend, core::AliasMode::NO_ALIAS>(
                [](auto &&src, auto &&dst, auto &&ok) {
                    ok = ufunc::cholesky_ufunc<upper_v, calc_t, P::accuracy>(
                        src, dst);
                },
                std::index_sequence<2, 2, 0>{},
                std::integer_sequence<bool, true, false, false>{}, matrix,
                out_md, core::detail::scratch_output{valid});
        };

        // A factorization retry must see the same triangle. Copy all
        // batches before the first write, including for shifted overlap.
        // The other triangle may be uninitialized or inaccessible.
        if constexpr (core::detail::direct_view<In> &&
                      policy != core::AliasMode::ALWAYS_COPY) {
            if constexpr (policy == core::AliasMode::NO_ALIAS) {
                return factor(in_mds);
            } else if (!core::detail::may_alias<false>(
                           in_mds, core::to_mdspan(out_md))) {
                return factor(in_mds);
            }
        }
        if (in_mds.empty())
            return factor(in_mds);

        core::detail::with_snapshot_storage<T, true>(
            in_mds.extents(), [&](T *data) {
                const core::mdspan<T, typename In::extents_type> tmp(
                    data, in_mds.extents());
                core::detail::batch_impl_native<In::rank() - 2, false>(
                    [](const auto &src, const auto &dst) {
                        using index_t = typename In::index_type;
                        for (index_t i = 0; i < src.extent(0); ++i) {
                            for (index_t j = 0; j <= i; ++j) {
                                if constexpr (upper_v)
                                    core::detail::snapshot_element(src(j, i),
                                                                   dst(j, i));
                                else
                                    core::detail::snapshot_element(src(i, j),
                                                                   dst(i, j));
                            }
                        }
                    },
                    in_mds, tmp);
                factor(core::to_const_mdspan(tmp));
            });
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    return mdtensor::linalg::cholesky<dtype>(exec::default_policy,
                                             std::forward<decltype(in)>(in),
                                             upper, std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/cholesky.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/dot.hpp
/**
 * @file
 * @brief Scalar multiplication and vector contractions for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/util/fill.hpp
/**
 * @file
 * @brief Fill utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

constexpr void fill_ufunc(core::arithmetic_c auto &out,
                          const core::arithmetic_c auto &val) {
    using T = std::remove_cvref_t<decltype(out)>;
    if constexpr (core::bool_c<T>)
        out = core::detail::truth(val);
    else if constexpr (core::integral_c<T> && core::floating_c<decltype(val)>)
        out = core::checked_integer_cast<T>(val);
    else if constexpr (core::integral_c<T>) {
        using limits = std::numeric_limits<T>;
        if (core::cmp_less(val, limits::lowest()) ||
            core::cmp_greater(val, limits::max()))
            throw std::invalid_argument("Integer fill value out of range");
        out = static_cast<T>(val);
    } else
        out = core::detail::fp_cast<T>(val);
}

} // namespace ufunc

template <core::policy_c P>
constexpr void fill(P, core::ufunc_destination_c auto &&out,
                    const core::arithmetic_c auto val) {
    const auto out_mds =
        core::to_output_mdspan(core::forward_output<decltype(out)>(out));

    // Convert once, before any writes or parallel execution.
    typename decltype(out_mds)::value_type value{};
    ufunc::fill_ufunc(value, val);
    core::batch<P::backend>([&](auto &dst) { dst = value; }, out_mds);
}

constexpr void fill(core::ufunc_destination_c auto &&out,
                    const core::arithmetic_c auto val) {
    mdtensor::fill(exec::default_policy, std::forward<decltype(out)>(out), val);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/util/fill.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/detail/contract.hpp
/**
 * @file
 * @brief Shared product accumulation for vector and matrix contractions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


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

//BEGIN_FILE_INCLUDE: mdtensor/math/add.hpp
/**
 * @file
 * @brief Element-wise addition utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t, bool protect = true>
constexpr void
add_ufunc(const core::arithmetic_c auto &in1,
          const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    if constexpr (core::bool_c<calc_t>) {
        out = in1_casted || in2_casted;

    } else if constexpr (core::integral_c<calc_t>) {
        using sum_t = std::make_unsigned_t<decltype(in1_casted + in2_casted)>;

        out = static_cast<calc_t>(static_cast<sum_t>(in1_casted) +
                                  static_cast<sum_t>(in2_casted));

    } else if constexpr (!protect) {
        out = in1_casted + in2_casted;
    } else {
        core::detail::store_result(
            out, core::detail::fp_sum(in1_casted, in2_casted));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(P, const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::add_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::add<dtype>(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto add_assign =
    compound_assignment([](auto &...args) { return mdtensor::add(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator+(const in1_t &in1, const in2_t &in2) {
    return mdtensor::add(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator+=(in1_t &in1, const in2_t &in2) {
    return detail::add_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator+=(v, r); }
constexpr auto operator+=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::add_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/add.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/multiply.hpp
/**
 * @file
 * @brief Element-wise multiplication utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t, bool protect = true>
constexpr void
multiply_ufunc(const core::arithmetic_c auto &in1,
               const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    if constexpr (core::bool_c<calc_t>) {
        out = in1_casted && in2_casted;

    } else if constexpr (core::integral_c<calc_t>) {
        using product_t =
            std::make_unsigned_t<decltype(in1_casted * in2_casted)>;

        out = static_cast<calc_t>(static_cast<product_t>(in1_casted) *
                                  static_cast<product_t>(in2_casted));

    } else if constexpr (!protect) {
        out = in1_casted * in2_casted;
    } else {
        core::detail::store_result(
            out, core::detail::fp_product(in1_casted, in2_casted));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
multiply(P, const core::arithmetic_tensor_c auto &in1,
         const core::arithmetic_tensor_c auto &in2,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::multiply_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto multiply(const core::arithmetic_tensor_c auto &in1,
                                      const core::arithmetic_tensor_c auto &in2,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::multiply<dtype>(exec::default_policy, in1, in2,
                                     std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto multiply_assign = compound_assignment(
    [](auto &...args) { return mdtensor::multiply(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator*(const in1_t &in1, const in2_t &in2) {
    return mdtensor::multiply(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator*=(in1_t &in1, const in2_t &in2) {
    return detail::multiply_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator*=(v, r); }
constexpr auto operator*=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::multiply_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/multiply.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/detail/float_result.hpp
/**
 * @file
 * @brief Preserve binary32 results through a binary64 solve workspace.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <cstdint>

namespace mdtensor::linalg::detail {

// A hardware conversion can treat a subnormal input as zero (DAZ).
// Its fraction counts exact units of 2^-149, normal in binary64.
constexpr double widen_float_result(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    if (bits & 0x7f800000u)
        return value;
    const double mag = (bits & 0x007fffffu) * 0x1p-149;
    const auto sign = std::uint64_t{bits >> 31} << 63;
    return std::bit_cast<double>(sign | std::bit_cast<std::uint64_t>(mag));
}

// A hardware conversion can flush a subnormal result to zero (FTZ).
// Round finite, in-range magnitudes below 2^-126 to the nearest even
// number of 2^-149 units. The carry can produce the smallest normal.
constexpr float store_float_result(double value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    const auto exponent = unsigned(bits >> 52) & 0x7ffu;
    if (exponent >= 1023 - 126)
        return static_cast<float>(value);
    const auto sign = static_cast<std::uint32_t>(bits >> 63) << 31;
    if (exponent < 1023 - 150)
        return std::bit_cast<float>(sign);

    constexpr auto unit = std::uint64_t{1} << 52;
    const auto mantissa = unit | (bits & (unit - 1));
    const auto shift = 1023 + 52 - 149 - exponent;
    const auto half = std::uint64_t{1} << (shift - 1);
    auto q = static_cast<std::uint32_t>(mantissa >> shift);
    const auto remainder = mantissa & (2 * half - 1);
    if (remainder > half || (remainder == half && (q & 1u)))
        ++q;
    return std::bit_cast<float>(sign | q);
}

} // namespace mdtensor::linalg::detail
//END_FILE_INCLUDE: mdtensor/linalg/detail/float_result.hpp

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
//END_FILE_INCLUDE: mdtensor/linalg/detail/contract.hpp

namespace mdtensor::linalg {
namespace detail {

template <typename Calc, typename View>
constexpr void with_dot_operand(const View &v, auto &&run) {
    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
                  core::floating_md_c<View>) {
        // Conversion is checked before the first write. Only custom or
        // volatile reads need storage to guarantee the same values are used.
        core::detail::with_stable_input(v, [&](const auto &values) {
            if (!core::batch_while(
                    [](typename View::value_type x) {
                        return core::integer_castable<Calc>(x);
                    },
                    values)) {
                throw std::invalid_argument(
                    "dot operand outside integer range");
            }
            run(values);
        });
    } else if constexpr (core::detail::checked_integer_input<View>) {
        // A floating proxy can also require a check at the declared
        // integer dtype, before promotion to the dot calculation type.
        core::detail::with_stable_input(v, run);
    } else {
        run(v);
    }
}

template <typename Calc>
constexpr void with_dot_operands(const auto &a, const auto &b, auto &&run) {
    with_dot_operand<Calc>(a, [&](const auto &x) {
        with_dot_operand<Calc>(b, [&](const auto &y) { run(x, y); });
    });
}

template <std::size_t extra, core::mdspan_c View>
[[nodiscard]] constexpr auto dot_rows(const View &a) {
    constexpr auto rank = View::rank();
    if constexpr (rank == 1 || extra == 0) {
        return a;

    } else {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return core::expand_dims(a,
                                     std::index_sequence<(rank - 1 + I)...>{});
        }(std::make_index_sequence<extra>{});
    }
}

template <core::mdspan_c View>
[[nodiscard]] constexpr auto dot_columns(const View &b) {
    constexpr auto rank = View::rank();

    if constexpr (rank == 1) {
        return b;

    } else {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return mdtensor::transpose(
                b, std::index_sequence<I..., rank - 1, rank - 2>{});
        }(std::make_index_sequence<rank - 2>{});
    }
}

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr calc_t dot_ufunc(const auto &x, const auto &y) {
    return detail::contract<calc_t, calc_t, accuracy>(
        x.extent(0), [&](auto i) { return detail::product_element(x, i); },
        [&](auto i) { return detail::product_element(y, i); });
}

} // namespace ufunc

/// An explicit dot<dtype> is a C++ extension. For a non-bool integer dtype,
/// each floating operand is truncated toward zero before multiplication.
/// For example, dot<int>(2.9, 3.9) returns 6. Nonfinite inputs or truncated
/// values outside the integer range throw std::invalid_argument before writing.
/// matmul, matvec and vecmat use multiply's same_kind input rule instead.
template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto dot(P exec, auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::dot, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    constexpr auto backend = P::backend;
    const auto a = core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto b = core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr auto ra = decltype(a)::rank();
    constexpr auto rb = decltype(b)::rank();
    constexpr auto policy = core::alias_mode_v<out_t>;

    using calc_t = core::calc_type_t<dtype, decltype(a), decltype(b)>;

    if constexpr (ra == 0 || rb == 0) {
        const auto shape = [&] {
            if constexpr (ra == 0) {
                return b.extents();

            } else {
                return a.extents();
            }
        }();

        auto result = core::resolve_output<calc_t>(
            core::forward_output<out_t>(out), shape);

        if (core::extents_size(shape) == 0)
            return result;

        // Snapshot rank-zero values before alias handling can try to copy a
        // proxy. The accessor's reference itself need not be arithmetic.
        const auto operand = []<class V>(const V &v) {
            if constexpr (V::rank() == 0) {
                return static_cast<typename V::value_type>(v());
            } else {
                return v;
            }
        };
        constexpr bool binary =
            std::same_as<calc_t, float> || std::same_as<calc_t, double>;
        bool protect = binary && core::detail::protect_subnormals();
#ifdef MDTENSOR_USE_OPENMP
        // Workers may have different floating-point modes. Use the safe
        // kernel for the entire team, without querying MXCSR in each lane.
        constexpr auto rank = decltype(shape)::rank();
        if constexpr (binary && rank > 0) {
            if (!std::is_constant_evaluated() && !protect)
                protect =
                    core::detail::select_elementwise_backend(
                        backend, shape.extent(0), shape.extent(rank - 1),
                        core::extents_size(shape)) == core::Backend::OPENMP;
        }
#endif
        const auto multiply = [=](typename decltype(a)::value_type x,
                                  typename decltype(b)::value_type y, auto &dst,
                                  const auto &where) {
            if constexpr (binary) {
                if (protect) {
                    const auto product = detail::scalar_product(
                        detail::product_input<calc_t>(x),
                        detail::product_input<calc_t>(y));
                    using out_type = std::remove_cvref_t<decltype(dst)>;
                    dst = detail::product_result<out_type>(product);
                    return;
                }
            }
            mdtensor::ufunc::multiply_ufunc<calc_t>(x, y, dst, where);
        };
        detail::with_dot_operands<calc_t>(
            a, b, [&](const auto &x, const auto &y) {
                static_cast<void>(
                    core::detail::apply_elementwise<calc_t, backend, policy>(
                        multiply, result, std::nullopt, operand(x),
                        operand(y)));
            });

        return result;

    } else {
        const auto columns = detail::dot_columns(b);

        core::assert_same_extents(
            core::slice_extents_from_right<1>(a.extents()),
            core::slice_extents_from_right<1>(columns.extents()));

        const auto shape = core::compose_extents(
            core::slice_extents_from_left<ra - 1>(a.extents()),
            core::slice_extents_from_left<rb - 1>(columns.extents()));

        auto result = core::resolve_output<calc_t>(
            core::forward_output<out_t>(out), shape);

        if (core::extents_size(shape) == 0) {
            return result;
        }

        if (a.extent(ra - 1) == 0) {
            mdtensor::fill(exec, result, calc_t{});
            return result;
        }

        constexpr bool scalar_result = ra == 1 && rb == 1;
        constexpr auto staging =
            scalar_result && policy == core::AliasMode::AUTO
                ? core::AliasMode::NO_ALIAS
                : policy;

        using storage_t =
            typename decltype(core::to_mdspan(result))::value_type;
        detail::with_dot_operands<calc_t>(
            a, columns, [&](const auto &rows, const auto &cols) {
                detail::product_batch<backend, staging>(
                    [](const auto &x, const auto &y, auto &&dst) {
                        dst = detail::product_result<storage_t>(
                            ufunc::dot_ufunc<calc_t, P::accuracy>(x, y));
                    },
                    std::index_sequence<1, 1, 0>{},
                    detail::dot_rows<rb - 1>(rows), cols, result);
            });

        return result;
    }
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto dot(auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::dot, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::dot<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/dot.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/inv.hpp
/**
 * @file
 * @brief Matrix inverse utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/linalg/detail/solve.hpp
/**
 * @file
 * @brief Shared square-system solver for solve and inv.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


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

//BEGIN_FILE_INCLUDE: mdtensor/linalg/detail/exact_float_block.hpp
/**
 * @file
 * @brief Exact fallback for coupled binary32 and binary64 equations after the LU rank check.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mdtensor::linalg::detail {

// Powers of two turn each floating row [A | b] into integers. Reconstruct
// det(A) and det(A)*x together by modular elimination, with enough primes
// to determine the signed integers uniquely. This preserves differences
// smaller than any working floating type, including FLT_MAX + 1/8.
struct exact_float_block {
    using word = std::uint32_t;
    using wide = std::uint64_t;
    using size_type = std::size_t;

    // Small retries use inline storage. Larger blocks size the buffer from
    // their actual exponent spread, independently of the other blocks.
    template <size_type N, class T = word> struct buffer {
        T local[N]{};
        std::vector<T> extra;
        constexpr T *get(size_type count) {
            if (count <= N)
                return local;
            if (count > extra.size())
                extra.resize(count);
            return extra.data();
        }
    };

    struct workspace {
        buffer<16> scales;
        buffer<768> work;
    };

    // Decode the original storage, independent of DAZ. Exponents are in
    // units of the least subnormal, 2^-149 for float and 2^-1074 for double.
    template <class Bits> struct format {
        static constexpr int fraction = sizeof(Bits) == 4 ? 23 : 52;
        static constexpr int bias = sizeof(Bits) == 4 ? 127 : 1023;
        static constexpr Bits sign = Bits{1} << (sizeof(Bits) * 8 - 1);
        static constexpr Bits hidden = Bits{1} << fraction;
        static constexpr word field(Bits v) {
            return static_cast<word>((v & ~sign) >> fraction);
        }
        static constexpr word exponent(Bits v) {
            return field(v) ? field(v) - 1 : 0;
        }
        static constexpr Bits significand(Bits v) {
            return (v & (hidden - 1)) | (field(v) ? hidden : Bits{0});
        }
    };

    // Choose the binary scale of each row from A alone. A single common
    // shift of B then makes every RHS integral in those units. A tiny
    // RHS no longer widens the determinant by its exponent gap per row.
    template <class Bits>
    static constexpr size_type bound(const Bits *a, size_type n,
                                     size_type width, word *low,
                                     word &rhs_shift) {
        using F = format<Bits>;
        constexpr word span = F::bias * 2 + F::fraction;
        size_type bits = 1 + (n * std::bit_width(n - 1) + 1) / 2;
        int excess = -int(span);
        rhs_shift = 0;
        for (size_type i = 0; i < n; ++i) {
            word top = 0;
            low[i] = span;
            for (size_type j = 0; j < width; ++j) {
                const Bits v = *a++, m = F::significand(v);
                if (!m)
                    continue;
                const word first = F::exponent(v) + std::countr_zero(m);
                const word end = F::exponent(v) + std::bit_width(m);
                if (j < n) {
                    low[i] = std::min(low[i], first);
                    top = std::max(top, end);
                } else {
                    if (first < low[i])
                        rhs_shift = std::max(rhs_shift, low[i] - first);
                    excess = std::max(excess, int(end) - int(top));
                }
            }
            if (top == 0)
                return 0;
            bits += top - low[i];
        }
        // Each Cramer determinant has one RHS column. After accounting
        // for the row scales, Hadamard's bound needs n^(n/2) (above)
        // and the largest shifted RHS excess just once.
        return bits + size_type(std::max(0, excess + int(rhs_shift)));
    }

    template <class Bits>
    static constexpr word residue(Bits v, word low, word p, word lift) {
        using F = format<Bits>;
        auto m = F::significand(v);
        if (!m)
            return 0;
        const word e = F::exponent(v) + lift;
        if (e < low)
            m >>= low - e;
        // A binary64 significand can exceed p. Reduce before shifting,
        // even when the row scale required a right shift.
        if constexpr (sizeof(Bits) > sizeof(word))
            m %= p;
        if (e > low) {
            auto shift = e - low;
            while (shift >= 32) {
                m = (wide(m) << 32) % p;
                shift -= 32;
            }
            m = (wide(m) << shift) % p;
        }
        return static_cast<word>((v & F::sign) && m ? p - m : m);
    }

    static constexpr word inverse(word x, word p) {
        // Nonzero residues modulo a prime are invertible. Stop as soon
        // as the current remainder is one (common for sparse systems).
        word r = p;
        std::int64_t a = 0, b = 1;
        while (x != 1) {
            const word q = r / x;
            const word rem = r - q * x;
            r = x;
            x = rem;
            const auto next = a - q * b;
            a = b;
            b = next;
        }
        return static_cast<word>(b < 0 ? b + p : b);
    }

    // A zero pivot column modulo p only rules out this prime. Keep the
    // determinant (including row swaps), and solve the augmented system.
    static constexpr word eliminate(word *a, size_type n, size_type stride,
                                    word p) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(primes);
#endif
        word det = 1;
        for (size_type i = 0; i < n; ++i) {
            auto *row = a + i * stride;
            if (!row[i]) {
                auto k = i + 1;
                while (k < n && !a[k * stride + i])
                    ++k;
                if (k == n)
                    return 0;
                std::swap_ranges(row + i, row + stride, a + k * stride + i);
                det = p - det;
            }
            det = wide(det) * row[i] % p;
            const wide inv = inverse(row[i], p);
            for (auto j = i + 1; j < stride; ++j)
                row[j] = row[j] * inv % p;
            for (auto k = i + 1; k < n; ++k) {
                auto *r = a + k * stride;
                if (!r[i])
                    continue;
                const wide factor = p - r[i];
                for (auto j = i + 1; j < stride; ++j)
                    r[j] = (r[j] + factor * row[j]) % p;
            }
        }
        for (auto i = n; i-- > 0;) {
            auto *row = a + i * stride;
            for (auto j = i + 1; j < n; ++j) {
                if (!row[j])
                    continue;
                const wide factor = p - row[j];
                const auto *solved = a + j * stride;
                for (auto k = n; k < stride; ++k)
                    row[k] = (row[k] + factor * solved[k]) % p;
            }
        }
        return det;
    }

    // Little-endian base 2^32. The modulus and every representative
    // grow by at most one word per prime.
    static constexpr word mod(const word *x, size_type len, word p) {
        wide r = 0;
        while (len)
            r = ((r << 32) + x[--len]) % p;
        return static_cast<word>(r);
    }
    static constexpr void add_multiple(word *x, const word *m, size_type len,
                                       word k) {
        wide carry = 0;
        for (size_type j = 0; j < len; ++j) {
            carry += x[j] + wide(m[j]) * k;
            x[j] = static_cast<word>(carry);
            carry >>= 32;
        }
        x[len] = static_cast<word>(carry);
    }

    // Return the sign and replace x with its absolute value. The product
    // of primes m is odd. A borrow from 2*x - m selects the lower half.
    static constexpr bool absolute(word *x, const word *m, size_type len) {
        std::int64_t carry = 0;
        for (size_type i = 0; i < len; ++i)
            carry = (carry + 2LL * x[i] - m[i]) >> 32;
        if (carry < 0)
            return false;
        carry = 0;
        for (size_type i = 0; i < len; ++i) {
            carry += std::int64_t(m[i]) - x[i];
            x[i] = static_cast<word>(carry);
            carry >>= 32;
        }
        return true;
    }

    static constexpr size_type width(const word *x, size_type len) {
        while (len && !x[len - 1])
            --len;
        return len ? 32 * (len - 1) + std::bit_width(x[len - 1]) : 0;
    }
    static constexpr void shift(word *x, size_type len, size_type bits) {
        const auto whole = bits / 32;
        const auto part = bits % 32;
        while (len) {
            const auto i = --len;
            word v = i >= whole ? x[i - whole] << part : 0;
            if (part && i > whole)
                v |= x[i - whole - 1] >> (32 - part);
            x[i] = v;
        }
    }
    static constexpr int compare(const word *x, const word *y, size_type len) {
        while (len) {
            --len;
            if (x[len] != y[len])
                return x[len] < y[len] ? -1 : 1;
        }
        return 0;
    }

    // Normalize the ratio, extract only the required significand bits,
    // then compare twice the remainder for ties-to-even. One extra word
    // suffices because the normalized operands differ by less than 2x.
    template <class Bits>
    static constexpr bool quotient(word *x, word *d, size_type len,
                                   bool negative, word rhs_shift,
                                   Bits &result) {
        using F = format<Bits>;
        constexpr int digits = F::fraction + 1;
        constexpr int edge = F::bias + F::fraction;
        const auto a = width(x, len), b = width(d, len);
        result = a && negative ? F::sign : 0;
        // Undo the common RHS shift in the exponent, without rounding
        // the scaled ratio or materializing a larger denominator.
        if (!a || b + rhs_shift > a + edge)
            return true;
        if (a > b + rhs_shift + F::bias + 1)
            return false;
        if (a > b)
            shift(d, len, a - b);
        else
            shift(x, len, b - a);
        int e = a > b ? int(a - b) : -int(b - a);
        e -= int(rhs_shift);
        if (compare(x, d, len) < 0) {
            shift(x, len, 1);
            --e;
        }
        if (e > F::bias)
            return false;
        if (e < -edge)
            return true;
        Bits q = 0;
        for (int k = std::min(digits, e + edge); k > 0; --k) {
            const bool take = compare(x, d, len) >= 0;
            q = 2 * q + take;
            std::int64_t carry = 0;
            for (size_type j = 0; j < len; ++j) {
                carry += 2 * (std::int64_t(x[j]) - (take ? d[j] : 0));
                x[j] = static_cast<word>(carry);
                carry >>= 32;
            }
        }
        // The largest finite value is an inclusive bound on the unrounded solution.
        if (e == F::bias && q == 2 * F::hidden - 1 && width(x, len))
            return false;
        const auto cmp = compare(x, d, len);
        if (cmp > 0 || (cmp == 0 && (q & 1)))
            ++q;
        if (e >= 1 - F::bias)
            q += Bits(e + F::bias - 1) << F::fraction;
        result |= q;
        return true;
    }

    // Cache the first primes below 2^31 so ordinary retries, including
    // constant evaluation, need no trial divisions. Continue if necessary.
    static constexpr word next_prime(size_type i, word previous) {
        constexpr word primes[]{
            2147483647u, 2147483629u, 2147483587u, 2147483579u, 2147483563u,
            2147483549u, 2147483543u, 2147483497u, 2147483489u, 2147483477u,
            2147483423u, 2147483399u, 2147483353u, 2147483323u, 2147483269u,
            2147483249u, 2147483237u, 2147483179u, 2147483171u, 2147483137u,
            2147483123u, 2147483077u, 2147483069u, 2147483059u, 2147483053u,
            2147483033u, 2147483029u, 2147482951u, 2147482949u, 2147482943u,
            2147482937u, 2147482921u,
        };
        if (i < sizeof(primes) / sizeof(word))
            return primes[i];
        for (word p = previous - 2; p > (1u << 30); p -= 2) {
            word d = 3;
            while (d * d <= p && p % d)
                d += 2;
            if (d * d > p)
                return p;
        }
        return 0;
    }

    // Row-major float or double bits [A | B]. On success the first n * cols
    // words hold the rounded solution, also in row-major order.
    template <class Bits>
    static constexpr bool solve(Bits *input, size_type n, size_type cols,
                                workspace &scratch) {
        constexpr auto max = std::numeric_limits<size_type>::max();
        if (!n || !cols || cols > max - n || n > max / (n + cols))
            return false;
        const auto pitch = n + cols;
        const auto area = n * pitch;
        const auto count = n * cols;
        auto *low = scratch.scales.get(n);
        word rhs_shift;
        const auto bits = bound(input, n, pitch, low, rhs_shift);
        if (!bits)
            return false;
        const auto stride = (bits + 31) / 32 + 2;
        if (count > max - 3 || stride > (max - area) / (count + 3))
            return false;
        auto *a = scratch.work.get(area + (count + 3) * stride);
        auto *m = a + area;
        auto *den = m + stride;
        auto *num = den + stride;
        // Start each representative at zero. Each append writes its
        // carry word, so the remaining limbs need no initialization.
        m[0] = 1;
        for (size_type i = 0; i <= count; ++i)
            den[i * stride] = 0;
        size_type len = 1, skipped = 0;
        word p = 0;
        for (size_type step = 0; width(m, len) <= bits; ++step) {
            p = next_prime(step, p);
            if (!p)
                return false;
            for (size_type i = 0; i < n; ++i) {
                const auto row = i * pitch;
                for (auto j = row; j < row + n; ++j)
                    a[j] = residue(input[j], low[i], p, 0);
                for (auto j = row + n; j < row + pitch; ++j)
                    a[j] = residue(input[j], low[i], p, rhs_shift);
            }
            const word det = eliminate(a, n, pitch, p);
            if (!det) {
                // All skipped primes divide det(A). Once their product
                // exceeds the determinant bound the system is singular.
                if (30 * ++skipped >= bits)
                    return false;
                continue;
            }
            // Combine x mod m and r mod p as x + m*((r-x)/m mod p).
            const wide inv = inverse(mod(m, len, p), p);
            const auto append = [&](word *x, word r) {
                const word k = ((p + r - mod(x, len, p)) * inv) % p;
                add_multiple(x, m, len, k);
            };
            append(den, det);
            auto *next = num;
            for (size_type i = 0; i < n; ++i) {
                for (auto j = n; j < pitch; ++j) {
                    append(next, wide(det) * a[i * pitch + j] % p);
                    next += stride;
                }
            }
            add_multiple(m, m, len, p - 1);
            if (m[len])
                ++len;
        }
        const bool sign = absolute(den, m, len);
        auto *copy = num + count * stride;
        for (size_type i = 0; i < count; ++i) {
            auto *v = num + i * stride;
            const bool negative = absolute(v, m, len) != sign;
            // quotient() uses one extra word for normalization.
            v[len] = copy[len] = 0;
            std::copy_n(den, len, copy);
            if (!quotient(v, copy, len + 1, negative, rhs_shift, input[i]))
                return false;
        }
        return true;
    }

    static constexpr bool solve(word *input, size_type n) {
        workspace scratch;
        return solve(input, n, 1, scratch);
    }
};

} // namespace mdtensor::linalg::detail
//END_FILE_INCLUDE: mdtensor/linalg/detail/exact_float_block.hpp

namespace mdtensor::linalg::detail {

// A wide RHS needs exponent range, but its LU coefficients were rounded
// to double. Keep ordinary entries at that precision during substitution.
// Rank probes and residual corrections retain their full work precision.
template <bool WideRhs, typename T>
[[nodiscard]] constexpr T rhs_precision(T value) {
    if constexpr (WideRhs) {
        using limits = std::numeric_limits<double>;
        if (magnitude(value) >= limits::min() &&
            magnitude(value) <= limits::max()) {
            if (!std::is_constant_evaluated()) {
                // Fast-math can elide a round trip through double.
                const volatile double rounded = static_cast<double>(value);
                return rounded;
            }
            return static_cast<double>(value);
        }
    }
    return value;
}

// Clang's -ffp-contract=fast can override a lexical contract(off).
// Round the product of an already rounded LU multiplier before subtracting.
template <typename T>
[[nodiscard]] constexpr T substitution_product(T product) {
#if defined(__clang__) &&                                                      \
    (defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__FAST_MATH__))
    if (!std::is_constant_evaluated()) {
        const volatile T rounded = product;
        return rounded;
    }
#endif
    return product;
}

// The column starts in pivot order. All intermediate values stay in work
// precision until the complete column has passed the range checks.
// Keep triangular updates in the same rounding order as constant evaluation.
template <bool WideRhs = false, bool Check = false>
#if defined(REAL_GCC)
__attribute__((optimize("fp-contract=off")))
#endif
constexpr bool
substitute(const auto &lu, auto &rows) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    // Only actual RHS solves request a cancellation check. Rank probes
    // and subsequent corrections do not recursively request refinement.
    bool lost = false;
    const auto update = [&](index_t i, index_t first, index_t last) {
        auto value = rows(i).value;
        auto peak = magnitude(value);
        for (index_t j = first; j < last; ++j) {
            const auto product = substitution_product(lu(i, j) * rows(j).value);
            const auto term = rhs_precision<WideRhs>(product);
            value = rhs_precision<WideRhs>(value - term);
            if constexpr (Check) {
                // A later term can hide complete cancellation of a rounded
                // product against the partial sum.
                lost |= value == 0 && term != 0;
                peak = std::max(peak, magnitude(value));
            }
        }
        if constexpr (Check) {
            using limits = std::numeric_limits<double>;
            // A flushed product can still change the low bits of a
            // nonzero normal sum. Re-evaluate just this triangular
            // update, including the original RHS, with one rounding.
            if constexpr (std::same_as<decltype(value), double>) {
                constexpr double low = limits::min() / limits::epsilon();
                if (first != last && value != 0 && magnitude(value) < low * n &&
                    core::detail::protect_subnormals()) {
                    const auto len = static_cast<std::size_t>(last - first);
                    value = retry_product<double>(
                        len + 1,
                        [&](auto j) {
                            return j == len ? rows(i).value : -lu(i, first + j);
                        },
                        [&](auto j) {
                            return j == len ? 1. : rows(first + j).value;
                        },
                        value);
                }
            }
            if (peak == 0) {
                // A structural zero needs no refinement. Nonzero factors
                // whose products all vanished may still add to a subnormal.
                for (index_t j = first; j < last && !lost; ++j) {
                    lost = lu(i, j) != 0 && rows(j).value != 0;
                }
            } else {
                // A small nonzero tail can hide the rounding error of an
                // earlier product. Trigger at half the significand as well
                // as at the forward error bound for very long rows.
                const auto cutoff =
                    std::max(0x1p-26, 2 * limits::epsilon() * n);
                lost |= magnitude(value) <= cutoff * peak ||
                        magnitude(value) < limits::min();
            }
        }
        rows(i).value = value;
    };
    for (index_t i = 0; i < n; ++i) {
        update(i, 0, i);
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        update(i, k, n);
        rows(i).value = rhs_precision<WideRhs>(rows(i).value / lu(i, i));
    }
    return lost;
}

// A mixed column may have no common binary lift. Accumulate the
// triangular updates in integer limbs before rounding (DAZ / FTZ may
// discard the stored operands themselves). Preserve the pivot quotient.
template <core::detail::binary_float T>
[[nodiscard]] constexpr T mixed_divide(T x, T d) {
    if (!std::is_constant_evaluated() &&
        core::detail::tiny_ratio_possible(x, d))
        return core::detail::tiny_ratio(x, d);
    return x / d;
}

constexpr bool substitute_mixed(const auto &lu, auto &rows, const auto &marks) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const auto n = lu.extent(0);
    bool lost = false;
    const auto update = [&](index_t i, index_t first, index_t last) {
        if (first == last)
            return;
        const auto len = static_cast<std::size_t>(last - first);
        // Dependencies can carry a larger lift than the current row.
        // Apply D*LU*inv(D) only on crossing edges. Shift the larger
        // factor to avoid underflow of an otherwise significant term.
        const auto operands = [&](index_t j) {
            double a = -lu(i, j), b = rows(j).value;
            if (a != 0 && marks(i).bound != marks(j).bound) {
                auto &large = magnitude(a) > magnitude(b) ? a : b;
                large *= marks(i).bound / marks(j).bound;
            }
            return std::pair{a, b};
        };
        const auto previous = rows(i).value;
        rows(i).value = retry_product<double>(
            len + 1,
            [&](auto j) {
                return j == len ? previous : operands(first + j).first;
            },
            [&](auto j) { return j == len ? 1. : operands(first + j).second; },
            std::numeric_limits<double>::quiet_NaN());
        lost |= core::detail::truth(previous) &&
                !core::detail::truth(rows(i).value);
    };
    for (index_t i = 0; i < n; ++i)
        update(i, 0, i);
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        update(i, k, n);
        rows(i).value = mixed_divide(rows(i).value, lu(i, i));
    }
    return lost;
}

// An independent subset in increasing pivot order has the same
// triangular factors as the corresponding rows and columns of LU.
template <class LU, class Index> struct component_lu {
    using index_type = Index;
    const LU &lu;
    const Index *ids;
    Index n;
    constexpr Index extent(int) const { return n; }
    constexpr auto operator()(Index i, Index j) const {
        return lu(ids[i], ids[j]);
    }
};

constexpr double float_tail_guard(std::size_t n) {
    return (static_cast<double>(n) + 2) * 0x1p-49;
}

// Certify normal binary32 tails without recomputing an entire inverse
// column in integer arithmetic. For the error e in a trial x, let i
// maximize |e_i| / w_i. If every row satisfies
//   |A_ii| w_i > |b_i - (Ax)_i| + sum_{j != i} |A_ij| w_j,
// the triangle inequality at i gives |e_j| < w_j for all j.
// In an independent block any bijection from rows to dominant
// columns is equivalent to relabelling the rows in this proof.
// Substitution only proposes x and w. Check the inequalities
// in the original units, independently of the quality of the factors.
template <bool Independent, class index_t>
constexpr bool verify_float_tail(index_t n, auto &trial, const auto &entry,
                                 const auto &right) {
    for (index_t i = 0; i < n; ++i) {
        auto &&t = trial(i);
        const double w = magnitude(static_cast<double>(t.value));
        if (!(w >= 0x1p-200 && w < 0x1p127) ||
            !same_float_rounding(static_cast<double>(t.bound), w))
            return false;
        if constexpr (Independent)
            t.value = w;
    }
    // Products of the bounded proposals and binary32 inputs are normal
    // in binary64 or zero. Allow 16 unit roundoffs per term for products,
    // residuals, both magnitude sums and the final comparison. In an
    // independent sparse block skip exact zeros, so only the evaluated
    // terms contribute roundoff. Keep the original midpoint test above.
    for (index_t i = 0; i < n; ++i) {
        double r = right(i), scale = magnitude(r), off = 0, diag = 0;
        index_t col = i, terms = n;
        for (index_t j = 0; j < n; ++j) {
            const double a = entry(i, j);
            if constexpr (Independent) {
                if (a == 0) {
                    --terms;
                    continue;
                }
            }
            const auto &t = trial(j);
            const double term = a * static_cast<double>(t.bound);
            r -= term;
            scale += magnitude(term);
            const double v = magnitude(a * static_cast<double>(t.value));
            if (Independent ? v > diag : j == i) {
                off += diag;
                diag = v;
                col = j;
            } else {
                off += v;
            }
        }
        const double guard = float_tail_guard(terms);
        if (!(diag > off + magnitude(r) + guard * (scale + off + diag)))
            return false;
        if constexpr (Independent) {
            // Mark dominant columns in place. Every column must
            // dominate a different row, irrespective of pivot order.
            if (trial(col).value < 0)
                return false;
            trial(col).value = -trial(col).value;
        }
    }
    return true;
}

template <bool Independent = false, class LU>
constexpr bool certify_float_tail(const LU &lu, const auto &rows, auto &trial,
                                  const auto &entry, const auto &right) {
    using index_t = typename LU::index_type;
    const index_t n = lu.extent(0);
    // In a homogeneous equation weights proportional to |x| cannot
    // prove the strict inequality. Use the inverse to propose them.
    bool relative = Independent;
    for (index_t i = 0; i < n; ++i) {
        const auto b = right(i);
        relative &= b != 0;
        trial(i).value = b / rows(i).scale;
    }
    substitute(lu, trial);
    const double guard = float_tail_guard(n);
    for (index_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(trial(i).value);
        if (!(magnitude(x) >= 0x1p-126 && magnitude(x) < 0x1p127))
            return false;
        trial(i).bound = x;
        // Independent dense blocks often have mixed signs. Direct
        // relative weights avoid cancellation in a second substitution.
        if (relative)
            trial(i).value = x * (16 * guard);
        else {
            // A smaller proposal fits more rounding intervals. The
            // residual check below enforces the same margin either way.
            constexpr int factor = Independent ? 4 : 16;
            trial(i).value =
                (entry(i, i) / rows(i).scale) * x * (factor * guard);
        }
    }
    // For a positive inverse this supplies slack even far from the diagonal.
    if (!relative)
        substitute(lu, trial);
    const auto verify = [&] {
        return verify_float_tail<Independent>(n, trial, entry, right);
    };
    if constexpr (Independent) {
        if (verify())
            return true;
        // Recover more slack from the rounding intervals. Use a
        // common absolute radius for diagonally dominant blocks.
        double radius = 0x1p127, fraction = 1;
        for (index_t i = 0; i < n; ++i) {
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto gap = float_midpoint_gap(x) / 4;
            radius = std::min(radius, gap);
            if (gap < fraction * x)
                fraction = gap / x;
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value = radius;
        if (verify())
            return true;
        // Scaling one variable can destroy diagonal dominance. Fit a
        // common relative radius and give homogeneous rows extra slack
        // to break equality when the off-diagonal terms share a sign.
        // Verify the same strict inequalities for the new weights.
        for (index_t i = 0; i < n; ++i) {
            const auto extra = !relative && right(i) == 0 ? 16 * guard : 0;
            trial(i).value = (fraction + extra) *
                             magnitude(static_cast<double>(trial(i).bound));
        }
        if (verify())
            return true;
        // Equal solution magnitudes can hide coordinate scaling. For
        // A = R B R, inverse square roots of |A_ii| remove |R_ii| from
        // the column weights. Fit one scale to all rounding intervals,
        // then check the same strict inequalities in the original units.
        double scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const double diag = magnitude(static_cast<double>(entry(i, i)));
            if (diag == 0) {
                scale = 0;
                break;
            }
            const double root = mdtensor::ufunc::detail::scalar_sqrt(diag);
            const double x = magnitude(static_cast<double>(trial(i).bound));
            trial(i).value = 1 / root;
            scale = std::min(scale, (float_midpoint_gap(x) / 4) * root);
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value *= scale;
        if (verify())
            return true;
        // Probe a row of the inverse via U^T, L^T. If row/column
        // signs make the inverse positive, the signs of this row
        // align the contributions in every other row too. One more
        // substitution then estimates the absolute inverse applied
        // to row-wise roundoff scales. This can certify permuted,
        // scaled tridiagonal blocks even at weak dominance.
        for (index_t i = 0; i < n; ++i) {
            double v = i == 0 ? 1 : 0;
            for (index_t j = 0; j < i; ++j)
                v -= lu(j, i) * trial(j).value;
            trial(i).value = v / lu(i, i);
        }
        for (index_t k = n; k > 0; --k) {
            auto &v = trial(k - 1).value;
            for (index_t j = k; j < n; ++j)
                v -= lu(j, k - 1) * trial(j).value;
        }
        for (index_t i = 0; i < n; ++i) {
            double mass = magnitude(right(i));
            for (index_t j = 0; j < n; ++j) {
                const double x = trial(j).bound;
                mass += magnitude(entry(i, j) * x);
            }
            auto &v = trial(i).value;
            v = (v < 0 ? -mass : mass) / rows(i).scale;
        }
        substitute(lu, trial);
        // Reserve a quarter of the admissible half-gap for rounding.
        // Only verify() can accept the candidate, regardless of signs.
        scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto w = magnitude(static_cast<double>(trial(i).value));
            if (!(w > 0x1p-200 && w < 0x1p200)) {
                scale = 0;
                break;
            }
            scale = std::min(scale, (float_midpoint_gap(x) * 0.375) / w);
        }
        if (scale > 0) {
            for (index_t i = 0; i < n; ++i)
                trial(i).value *= scale;
            if (verify())
                return true;
        }
        // Equilibrate absolute row sums. The largest share of each
        // column detects isolated scalings in dense blocks. Summing
        // the shares also accounts for multiple sparse neighbours.
        const auto shares = [&](bool peak) {
            for (index_t j = 0; j < n; ++j)
                trial(j).value = 0;
            for (index_t i = 0; i < n; ++i) {
                double mass = 0;
                for (index_t j = 0; j < n; ++j)
                    mass += magnitude(static_cast<double>(entry(i, j)));
                if (mass == 0)
                    return false;
                for (index_t j = 0; j < n; ++j) {
                    const double a = entry(i, j);
                    const auto share = magnitude(a) / mass;
                    auto &v = trial(j).value;
                    if (!peak)
                        v += share;
                    else if (share > v)
                        v = share;
                }
            }
            return true;
        };
        if (!shares(true))
            return false;
        // Several columns can require larger radii at once. First
        // move all radii together, including those below the common
        // radius. Retain one equal share per column to keep even
        // isolated equations positive. Only verify() certifies a fit.
        const double share_floor = 1. / n;
        scale = std::numeric_limits<double>::max();
        for (index_t i = 0; i < n; ++i) {
            const double share = static_cast<double>(trial(i).value);
            if (share == 0)
                return false;
            const double ratio = (1 - share) / share;
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            const auto gap = float_midpoint_gap(x) / 4;
            if (gap == 0)
                return false;
            trial(i).value = ratio + share_floor;
            scale = std::min(scale, gap / (ratio + share_floor));
            if (ratio > 1)
                radius = std::min(radius, gap / ratio);
        }
        for (index_t i = 0; i < n; ++i)
            trial(i).value *= scale;
        if (verify())
            return true;
        // A sparse neighbour may still need the common radius.
        // Undo the scale and share to recover the Jacobi proposal.
        for (index_t i = 0; i < n; ++i) {
            const auto w = magnitude(static_cast<double>(trial(i).value));
            const double ratio = w / scale - share_floor;
            const auto x = magnitude(static_cast<double>(trial(i).bound));
            trial(i).value =
                std::max(radius, ratio * (radius + 16 * guard * x));
        }
        if (verify())
            return true;
        // Inverse column sums give row-scale invariant radii.
        // A bounded number of in-place sweeps raises the largest term
        // in each weak row. This is only a proposal: require strict
        // dominance and distinct columns in the original equations.
        if (!shares(false))
            return false;
        scale = std::numeric_limits<double>::max();
        for (index_t j = 0; j < n; ++j) {
            const auto x = magnitude(static_cast<double>(trial(j).bound));
            const double share = trial(j).value;
            if (share == 0)
                return false;
            scale = std::min(scale, (float_midpoint_gap(x) / 4) * share);
        }
        if (scale == 0)
            return false;
        for (index_t j = 0; j < n; ++j)
            trial(j).value = scale / trial(j).value;
        for (int sweep = 0; sweep < 4; ++sweep) {
            bool changed = false;
            for (index_t i = 0; i < n; ++i) {
                index_t col = 0;
                double largest = 0, sum = 0;
                for (index_t j = 0; j < n; ++j) {
                    const double a = entry(i, j);
                    const double w = trial(j).value;
                    const auto v = magnitude(a * w);
                    sum += v;
                    if (v > largest) {
                        largest = v;
                        col = j;
                    }
                }
                if (2 * largest <= sum) {
                    // Aim just beyond equality to leave room for
                    // residuals. This sweep can only enlarge radii.
                    auto &t = trial(col);
                    if (largest == 0)
                        return false;
                    t.value *= (1 + 0x1p-6) * ((sum - largest) / largest);
                    if (!same_float_rounding(static_cast<double>(t.bound),
                                             static_cast<double>(t.value)))
                        return false;
                    changed = true;
                }
            }
            if (!changed)
                break;
        }
    }
    return verify();
}

// A binary row scale does not introduce a separate rounding error in
// each coefficient. Both float and double systems use a double workspace.
template <core::floating_c T> [[nodiscard]] constexpr T row_scale(T peak) {
    if constexpr (std::same_as<T, double> &&
                  std::numeric_limits<T>::is_iec559 &&
                  sizeof(T) == sizeof(std::uint64_t)) {
        if (peak >= std::numeric_limits<T>::min()) {
            constexpr std::uint64_t exponent = 0x7ff0000000000000ULL;
            return std::bit_cast<T>(std::bit_cast<std::uint64_t>(peak) &
                                    exponent);
        }
    }
    return peak;
}

// Scale the whole column before dividing a large entry by a small row
// scale. Do the division first for small entries to preserve tiny ratios.
template <core::floating_c T>
[[nodiscard]] constexpr T scaled_rhs(T b, T scale, T down) {
    if (down == 1) {
        return b / scale;
    }
    if (scale >= 1 || magnitude(b) <= std::numeric_limits<T>::max() * scale) {
        return (b / scale) * down;
    }
    // With reassociation, b * down / scale may still overflow at b / scale.
    if (!std::is_constant_evaluated()) {
        const volatile T scaled = b * down;
        return scaled / scale;
    }
    return (b * down) / scale;
}

// The inverse-norm probe cannot detect element growth during elimination.
// Work in the same units as the pivot search. Retry once growth could
// consume a third of the available precision. Compare threshold*g^3
// against one using reciprocals, since g itself may be near max().
template <bool Track>
constexpr bool excessive_growth(const auto &lu, const auto &rows, auto peak,
                                auto threshold, auto &growth_peak) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const auto n = lu.extent(0);
    for (index_t i = 0; i < n; ++i) {
        auto largest = magnitude(lu(i, i));
        for (index_t j = i + 1; j < n; ++j) {
            largest = std::max(largest, magnitude(lu(i, j)));
        }
        const auto growth = (largest / rows(i).weight) / peak;
        if (!core::is_finite_value(growth))
            return true;
        if constexpr (Track)
            growth_peak = std::max(growth_peak, growth);
        if (growth > 1 && threshold * growth >= (1 / growth) / growth) {
            return true;
        }
    }
    return false;
}

// Probe the inverse of the equilibrated system without forming it. Solve
// U^T z = s, L^T y = z, choosing each sign of s to reinforce the partial
// sum. A chain of moderate pivots can amplify errors even if no individual
// pivot is small. The probe only requests verification, never rejects A.
template <bool ScreenFloat>
constexpr bool needs_rank_check(const auto &lu, auto &rows, auto threshold,
                                auto growth_peak, auto &inverse_peak) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    // Both workspaces are private dense owners. Avoid repeated mapping
    // evaluation in the triangular passes, including in constant expressions.
    using matrix = std::remove_cvref_t<decltype(lu)>;
    static_assert(
        std::same_as<typename matrix::layout_type, core::stdex::layout_right>);
    const auto *factors = lu.data();
    auto *work = rows.data();
    constexpr double unit = std::numeric_limits<float>::epsilon() / 2;
    constexpr double full = unit / std::numeric_limits<double>::epsilon();
    constexpr double floor = full * unit;
    double upper = 0, lower = 0;
    for (index_t i = 0; i < n; ++i) {
        auto &v = work[i].value;
        v = 0;
        double column = 0;
        for (index_t j = 0; j < i; ++j) {
            const auto u = factors[j * n + i];
            v -= u * work[j].value;
            if constexpr (ScreenFloat)
                column += magnitude(u);
        }
        const auto pivot = factors[i * n + i];
        v = (v + (v < 0 ? -1 : 1)) / pivot;
        if constexpr (ScreenFloat) {
            // Bound every U^T substitution with |rhs| <= 1, even
            // when the first signs cancel in the pending sums.
            if (upper < floor)
                upper =
                    std::max(upper, (1 + column * upper) / magnitude(pivot));
        }
    }
    for (index_t k = n; k > 0; --k) {
        const index_t i = k - 1;
        auto &v = work[i].value;
        const auto z = v;
        double column = 0;
        for (index_t j = k; j < n; ++j) {
            const auto l = factors[j * n + i];
            v -= l * work[j].value;
            if constexpr (ScreenFloat)
                column += magnitude(l);
        }
        if constexpr (ScreenFloat) {
            // |z_i| >= 1/|U_ii|. Bound the second probe by the triangle
            // inequality as we go. Float row scales fit in double, so
            // all weights are one. Stop growing the bound once it can
            // no longer rule out a change to the component cutoff.
            if (lower < floor)
                lower = std::max(lower, magnitude(z) + column * lower);
            // L^T can cancel a large intermediate from U^T. Keep that
            // warning for component screening only, never for rank.
            inverse_peak =
                std::max(inverse_peak, magnitude(z) * work[i].weight);
        }
        const auto growth = magnitude(v) * work[i].weight;
        inverse_peak = std::max(inverse_peak, growth);
        if (!core::is_finite_value(growth) ||
            (growth > 1 && threshold * growth >= 1 / growth)) {
            return true;
        }
    }
    if constexpr (ScreenFloat) {
        // Probe the factors independently for component accuracy only.
        // Reuse the row scratch. Allow a factor of two for rounding in
        // the bounds and stop once every component is already flagged.
        const auto probe = [&]<bool Upper>(double bound) {
            if (inverse_peak >= full || 2 * bound * growth_peak <= floor)
                return;
            for (index_t i = 0; i < n; ++i)
                work[i].value = 0;
            for (index_t k = 0; k < n; ++k) {
                const index_t i = Upper ? k : n - 1 - k;
                const index_t first = Upper ? i + 1 : 0, end = Upper ? n : i;
                auto &v = work[i].value;
                if constexpr (Upper)
                    v /= factors[i * n + i];
                // Choose the sign that maximizes the squared norm of
                // this value and the remaining sums after the update.
                double norm = 1, dot = 0;
                for (index_t j = first; j < end; ++j) {
                    const auto a = factors[i * n + j];
                    norm += a * a;
                    dot += a * work[j].value;
                }
                // Vary the magnitudes too. A shared column can favor
                // the same sign for otherwise opposing rows.
                const double taper = 1 + static_cast<double>(i) / n;
                v += (norm * v < dot ? -1 : 1) /
                     (taper * magnitude(factors[i * n + i]));
                inverse_peak = std::max(inverse_peak, magnitude(v));
                if (inverse_peak >= full)
                    return;
                for (index_t j = first; j < end; ++j)
                    work[j].value -= factors[i * n + j] * v;
            }
        };
        probe.template operator()<true>(upper);
        probe.template operator()<false>(lower);
        // A long triangular chain can hide even a large component when
        // several rows cancel together in U^T. Probe U in the direction
        // of the actual back substitution as well. Only a component
        // warning can change here, never the rank decision above.
        if (inverse_peak < full && 2 * upper * growth_peak > floor) {
            for (index_t k = n; k > 0; --k) {
                const index_t i = k - 1;
                auto &v = work[i].value;
                v = 0;
                for (index_t j = k; j < n; ++j)
                    v -= factors[i * n + j] * work[j].value;
                const double taper = 1 + static_cast<double>(i) / n;
                v = (v + (v < 0 ? -1 : 1) / taper) / factors[i * n + i];
                inverse_peak = std::max(inverse_peak, magnitude(v));
                if (inverse_peak >= full)
                    break;
            }
        }
    }
    return false;
}

// Stream the columns in pivot order. No inverse or extra scratch matrix is
// needed. One column alone cannot rule out a singular block elsewhere.
constexpr bool resolved_rank(const auto &lu, auto &rows, auto threshold,
                             const auto &coefficient) {
    using index_t = typename std::remove_cvref_t<decltype(lu)>::index_type;
    const index_t n = lu.extent(0);
    for (index_t col = 0; col < n; ++col) {
        for (index_t i = 0; i < n; ++i) {
            rows(i).value = i == col ? rows(i).weight : 0;
        }
        substitute(lu, rows);
        for (index_t i = 0; i < n; ++i) {
            const auto v = rows(i).value;
            if (!core::is_finite_value(v) || threshold * magnitude(v) >= 1) {
                return false;
            }
        }

        // A consistent RHS (especially zero) cannot certify full rank.
        // Check ||I - A X||_1 < 1 on the original equilibrated system,
        // one inverse column at a time, independently of the LU updates.
        long double error{};
        for (index_t i = 0; i < n; ++i) {
            long double r = i == col ? 1 : 0;
            for (index_t j = 0; j < n; ++j) {
                r -= (coefficient(i, j) / rows(i).weight) * rows(j).value;
            }
            error += magnitude(r);
        }
        if (!(error < 1)) {
            return false;
        }
    }
    return true;
}

template <typename Calc>
inline constexpr bool wider_solve_v =
    std::same_as<Calc, double> &&
    std::numeric_limits<long double>::max_exponent >
        2 * std::numeric_limits<double>::max_exponent;

// For a suspect small float solve, Cramer's rule recovers each component
// independently. Pairs of binary32 factors fit exactly in binary64, so
// retry_product can sum the determinant terms with a single rounding.
struct small_float_system {
    static constexpr int capacity = 4;
    double a[capacity][capacity + 1]{};

    // Expand along column j. Use b for a numerator or b - limit*A[:,j]
    // for a range or midpoint comparison. In order four, the comparison
    // needs five factors. Split a 48-bit pair into two 24-bit parts before
    // multiplying by the (at most 25-bit) limit. Even the smallest nonzero
    // difference, a multiple of 2^-746, is normal in double.
    constexpr double determinant4(int j, int column, double limit) const {
        // Cyclically place row i and column j first. Permute the remaining
        // columns in alternating even/odd order for the six minor terms.
        constexpr int p[6][3] = {{1, 2, 3}, {1, 3, 2}, {2, 3, 1},
                                 {2, 1, 3}, {3, 1, 2}, {3, 2, 1}};
        return retry_product<double>(
            limit == 0 ? 24 : 72,
            [&](int t) {
                const int i = t % 4, k = (t / 4) % 6;
                const double x = a[i][t < 24 ? column : j] *
                                 a[(i + 1) % 4][(j + p[k][0]) % 4];
                return (i + j + k) % 2 ? -x : x;
            },
            [&](int t) {
                const int i = t % 4, k = (t / 4) % 6;
                const double x = a[(i + 2) % 4][(j + p[k][1]) % 4] *
                                 a[(i + 3) % 4][(j + p[k][2]) % 4];
                if (t < 24)
                    return x;
                constexpr auto mask = ~((std::uint64_t{1} << 29) - 1);
                const double hi = std::bit_cast<double>(
                    std::bit_cast<std::uint64_t>(x) & mask);
                return -limit * (t < 48 ? hi : x - hi);
            },
            0.);
    }

    // Pad smaller systems to order three with independent unit equations.
    constexpr double determinant(int n, int j, int column,
                                 double limit = 0) const {
        if (n == 4)
            return determinant4(j, column, limit);
        const int u = (j + 1) % 3, v = (j + 2) % 3;
        return retry_product<double>(
            limit == 0 ? 6 : 12,
            [&](int t) {
                const int i = t % 3;
                return t < 6 ? a[i][column] : -limit * a[i][j];
            },
            [&](int t) {
                const int r = (t + 1) % 3, s = (t + 2) % 3;
                return t % 6 < 3 ? a[r][u] * a[s][v] : -a[s][u] * a[r][v];
            },
            0.);
    }

    static constexpr bool round_ratio(double num, double d, double &value,
                                      const auto &difference) {
        constexpr double top = std::numeric_limits<float>::max();
        // An order-four ratio can exceed even the binary64 range.
        if (magnitude(num) > 0x1p128 * magnitude(d))
            return false;
        // Well below the first binary32 midpoint, even num/d can
        // underflow in double. Keep the sign from the determinants.
        if (num != 0 && magnitude(num) <= 0x1p-151 * magnitude(d)) {
            const bool negative = (num < 0) != (d < 0);
            value = std::bit_cast<double>(std::uint64_t{negative} << 63);
            return true;
        }
        const auto q = num / d;
        // Comparing the rounded quotient alone misses a true excess
        // smaller than a binary64 ulp. Test the signed difference.
        const auto mag = magnitude(q);
        if (mag >= top * (1 - 0x1p-50)) {
            const auto diff = difference(q < 0 ? -top : top);
            if (diff != 0 && (diff < 0) == (num < 0))
                return false;
            value = q < 0 ? -top : top;
            return true;
        }
        // Two rounded determinants and the division can obscure a
        // binary32 midpoint as well. At most 25 significant bits
        // are needed for a midpoint, so the same comparison works.
        const float rounded = store_float_result(mag);
        double w = widen_float_result(rounded);
        if (mag != w && !same_float_rounding(mag, mag * 0x1p-50)) {
            const auto bits = std::bit_cast<std::uint32_t>(rounded);
            const bool up = mag > w;
            const auto next = std::bit_cast<float>(up ? bits + 1 : bits - 1);
            const double mid = (w + widen_float_result(next)) / 2;
            const auto diff = difference(q < 0 ? -mid : mid);
            const bool above = (diff < 0) == (num < 0);
            if (diff == 0 ? (bits & 1) != 0 : above == up)
                w = widen_float_result(next);
        }
        value = q < 0 ? -w : w;
        return true;
    }

    constexpr bool solve(int n, double (&x)[capacity]) const {
        const auto d = determinant(n, 0, 0);
        if (d == 0)
            return false;
        for (int j = 0; j < n; ++j) {
            const auto diff = [&](double limit) {
                return determinant(n, j, capacity, limit);
            };
            if (!round_ratio(determinant(n, j, capacity), d, x[j], diff))
                return false;
        }
        return true;
    }
};

// Fast-math can elide round trips through float into wider scratch slots.
// Use the rounded value when refining a binary32 result.
constexpr float rounded_float(float value) {
    if (std::is_constant_evaluated())
        return value;
    const volatile float rounded = value;
    return rounded;
}

// Batch only columns that need a retry. A fixed tile bounds the extra
// storage independently of the number of right-hand sides.
template <std::size_t RhsRows, core::mdspan_c A, core::mdspan_c X>
struct float_solve_retry {
    using exact = exact_float_block;
    static constexpr std::size_t tile = 8;
    // The partition needs two indices per row. Small systems bypass it
    // and large ones always use the vector, so keep a minimal array there.
    static constexpr auto partition_slots = [] {
        constexpr std::size_t limit = 128;
        constexpr auto n = solve_order_v<RhsRows, A, X>;
        if constexpr (n == core::dyn)
            return limit;
        else if constexpr (n <= small_float_system::capacity || n > limit / 2)
            return std::size_t{1};
        else
            return 2 * n;
    }();

    typename X::index_type columns[tile]{};
    exact::buffer<128> values;
    exact::buffer<240> matrix;
    exact::workspace scratch;
    // Pivot indices and block lengths, shared by all RHS tiles.
    exact::buffer<partition_slots, typename A::index_type> partition;
    bool partitioned{};
};

// Both factors must already be rounded to binary32. Their product is
// exact in binary64. Account for lost terms only while their sum is
// exact too. Opposite tails can cancel even in a nonzero residual.
template <class Index>
constexpr std::optional<double> float_residual_if_exact(Index n, double rhs,
                                                        const auto &term) {
    double lost = 0;
    for (Index j = 0; j < n; ++j) {
        const double tail = add_float_product(rhs, -term(j));
        if (tail != 0 && add_float_product(lost, tail) != 0)
            return std::nullopt;
    }
    if (lost != 0)
        return std::nullopt;
    return rhs;
}

// Count homogeneous equations supported entirely on the zero components.
// With full rank these rows are independent. Only a square subsystem
// proves that every proposed zero is structural.
constexpr bool structural_zeros(auto n, auto zeros, const auto &value,
                                const auto &rhs, const auto &coefficient) {
    using I = decltype(n);
    I isolated = 0;
    for (I i = 0; i < n; ++i) {
        if (rhs(i) != 0)
            continue;
        I j = 0;
        while (j < n && (value(j) == 0 || coefficient(i, j) == 0))
            ++j;
        isolated += j == n;
    }
    return isolated == zeros;
}

// Exact residuals are rounded separately before substitution. Even on a
// well-conditioned system two rows can round to the same correction when
// their difference determines a much smaller component. Check only columns
// already flagged by LU or refinement. An outlying component has to occur
// in an active equation to warrant a further solve.
template <class Index>
constexpr bool resolve_double_tails(Index n, const auto &entry,
                                    const auto &rhs, const auto &value,
                                    const auto &residual, const auto &store) {
    using limits = std::numeric_limits<double>;
    using core::detail::fp_magnitude;
    using exact = exact_float_block;
    using bits = std::uint64_t;

    // Work on stored exponents so neither rounding nor DAZ can erase
    // a small product. A zero is below every product of finite nonzeros.
    using format = exact::format<bits>;
    constexpr int unit = limits::min_exponent - limits::digits;
    const auto exponent = [](bits m) {
        if (!m)
            return 4 * unit;
        return int(format::exponent(m)) + unit - 1 +
               int(std::bit_width(format::significand(m)));
    };
    // If a product extends below the least subnormal, even a correctly
    // rounded zero residual cannot prove that the equation holds.
    const auto last_bit = [](bits m) {
        return int(format::exponent(m)) + unit +
               std::countr_zero(format::significand(m));
    };
    struct warning {
        bool endpoint{}, underflow{}, gap{}, weak_pivot{};
        constexpr bool retry() const {
            return endpoint || ((underflow || gap) && weak_pivot);
        }
    };
    const auto inspect = [&](Index i, warning &w) {
        // Products with large exponent separation may differ by more
        // than a significand. A tiny structural block with its own scale
        // is harmless, as is a column consisting of exact zeros only.
        int lo = 2 * limits::max_exponent;
        int hi = exponent(fp_magnitude(rhs(i))), pivot = 4 * unit;
        for (Index j = 0; j < n; ++j) {
            const bits a = fp_magnitude(entry(i, j));
            if (!a)
                continue;
            const bits v = fp_magnitude(value(j));
            const int e = exponent(a) + exponent(v);
            if (v && e < unit + 2 * format::fraction &&
                last_bit(a) + last_bit(v) < unit)
                w.underflow = true;
            if (j == i)
                pivot = e;
            lo = std::min(lo, e);
            hi = std::max(hi, e);
        }
        // Substitution may round an endpoint inward as well as out.
        w.endpoint |= fp_magnitude(value(i)) >= fp_magnitude(limits::max() / 2);
        if (hi >= 2 * unit) {
            // A tiny off-diagonal alone does not imply cancellation.
            // Look for a pivot contribution obscured by larger terms
            // in its row. Each product estimate can miss a carry bit.
            w.gap |= hi - lo >= limits::digits - 2;
            w.weak_pivot |= hi - pivot > 2;
        }
    };
    warning column;
    for (Index i = 0; i < n && !column.retry(); ++i)
        inspect(i, column);
    if (!column.retry())
        return true;

    // Partition by the original nonzero pattern in pivot order. An
    // endpoint in a small block must not drag unrelated blocks through
    // exact elimination. Reuse storage across disconnected retries.
    exact::buffer<64, Index> order;
    exact::buffer<72, bits> input;
    exact::workspace scratch;
    auto *ids = order.get(n);
    for (Index i = 0; i < n; ++i)
        ids[i] = i;
    for (Index start = 0; start < n;) {
        Index end = start + 1;
        warning block;
        for (Index next = start; next < end; ++next) {
            const Index i = ids[next];
            if (!block.underflow || !block.retry())
                inspect(i, block);
            for (Index k = end; k < n; ++k) {
                const Index j = ids[k];
                if (fp_magnitude(entry(i, j)) || fp_magnitude(entry(j, i)))
                    std::swap(ids[end++], ids[k]);
            }
        }
        if (block.retry()) {
            Index k = start;
            while (!block.underflow && k < end &&
                   !fp_magnitude(residual(ids[k])))
                ++k;
            if (k < end) {
                const std::size_t m = end - start;
                if (m >= std::numeric_limits<std::size_t>::max() / m)
                    return false;
                auto *data = input.get(m * (m + 1));
                auto *out = data;
                for (Index i = start; i < end; ++i) {
                    for (Index j = start; j < end; ++j)
                        *out++ = std::bit_cast<bits>(entry(ids[i], ids[j]));
                    *out++ = std::bit_cast<bits>(rhs(ids[i]));
                }
                if (!exact::solve(data, m, 1, scratch))
                    return false;
                for (Index i = start; i < end; ++i)
                    store(ids[i], std::bit_cast<double>(data[i - start]));
            }
        }
        start = end;
    }
    return true;
}

// nullopt asks the caller to retry with extra exponent headroom after
// releasing the first workspace. Numerical failure is always false.
template <core::floating_c Calc, core::floating_c work_t, std::size_t RhsRows,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr std::optional<bool>
try_solve_columns(const A &matrix, const X &x, const auto &right,
                  const std::uint8_t *lift = nullptr) {
    constexpr bool can_widen =
        wider_solve_v<Calc> && std::same_as<Calc, work_t>;
    using index_t = typename A::index_type;
    using col_t = typename X::index_type;
    using exact = exact_float_block;
    using retry_data = float_solve_retry<RhsRows, A, X>;
    constexpr auto tile = retry_data::tile;
    constexpr auto reserved =
        std::same_as<Calc, float> ? sizeof(std::optional<retry_data>) : 0;
    const auto shape =
        solve_workspace_extents<work_t, RhsRows, reserved>(matrix, x);
    const index_t n = shape.extent(0);
    if (n == 0) {
        return true;
    }

    struct row {
        index_t source;
        work_t scale;
        work_t weight;
        work_t value;
    };
    const auto axis = core::slice_extents_from_left<1>(shape);
    auto rows = core::make_tensor<row>(axis);
    auto lu = core::make_tensor<work_t>(shape);

    // Keep float results in double scratch without flushing subnormals
    // during either conversion. Preserve the requested calculation dtype.
    const auto to_float = [](auto value) {
        if constexpr (std::same_as<decltype(value), double>)
            return store_float_result(value);
        else
            return static_cast<float>(value);
    };
    // DAZ can turn a nonzero off-diagonal into a structural zero, or
    // erase an RHS before equilibration. Retry from the original bits
    // before either decision. A wider workspace represents every binary64
    // input normally. With binary64-only arithmetic shift affected
    // equations and RHS by the same factor, rejecting an overflowing lift.
    constexpr bool binary64 =
        std::same_as<Calc, double> && core::detail::binary_float<Calc>;
    const auto read = [&](const auto &source) -> decltype(auto) {
        if constexpr (binary64 && !wider_solve_v<Calc>) {
            return [&](auto i, auto j) {
                const auto v = core::detail::fp_cast<double>(source(i, j));
                return lift && lift[i] ? core::detail::scale_up_64(v) : v;
            };
        } else {
            return (source);
        }
    };
    const auto &a = read(matrix);
    const auto &rhs = read(right);
    const auto retry_input = [](work_t v) {
        if constexpr (binary64 && std::same_as<Calc, work_t>)
            return !std::is_constant_evaluated() &&
                   core::detail::subnormal(v) &&
                   core::detail::protect_subnormals();
        return false;
    };
    const auto input = [&](auto value) {
        if constexpr (std::same_as<Calc, float>)
            return widen_float_result(to_float(value));
        else
            return core::detail::fp_cast<work_t>(
                core::detail::fp_cast<Calc>(value));
    };
    const auto rounded_value = [](auto value) {
        if constexpr (std::same_as<Calc, float>)
            return widen_float_result(store_float_result(value));
        else
            return core::detail::fp_cast<work_t>(
                core::detail::fp_cast<Calc>(value));
    };
    // Convert to the requested dtype first. Row equilibration gives small,
    // independent equations the same weight as rows with large coefficients.
    using limits = std::numeric_limits<work_t>;
    work_t norm{}, max_entry{};
    bool diagonal = true;
    // A spread of one float significand leaves little margin for
    // cancellation even with the extra precision of a double solve.
    constexpr double float_roundoff = std::numeric_limits<float>::epsilon() / 2;
    index_t mixed_rows{};
    for (index_t i = 0; i < n; ++i) {
        work_t peak{}, smallest = limits::max();
        for (index_t j = 0; j < n; ++j) {
            const work_t v = input(a(i, j));
            if (retry_input(v))
                return std::nullopt;
            if (!core::is_finite_value(v)) {
                return false;
            }
            lu(i, j) = v;
            peak = std::max(peak, magnitude(v));
            if (v != 0) {
                diagonal = diagonal && i == j;
                if constexpr (std::same_as<work_t, Calc> ||
                              std::same_as<Calc, float>) {
                    smallest = std::min(smallest, magnitude(v));
                }
            }
        }
        if (peak == 0) {
            return false;
        }
        // Even with gradual underflow, vectorizing a whole row can
        // replace v / peak by v * (1 / peak). A subnormal row scale
        // may have an infinite reciprocal. Lift the equation before
        // equilibration, using the same retry as for flushing inputs.
        if constexpr (binary64 && std::same_as<work_t, Calc>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(peak))
                return std::nullopt;
        }
        if constexpr (std::same_as<Calc, float>) {
            mixed_rows += smallest <= float_roundoff * peak;
        }
        // Retain binary scales when retrying double inputs in long double.
        using scale_t =
            std::conditional_t<std::same_as<Calc, double>, double, work_t>;
        const work_t scale = peak < std::numeric_limits<scale_t>::min()
                                 ? peak
                                 : row_scale(static_cast<scale_t>(peak));
        // Fast-math may turn repeated divisions into multiplication by
        // a reciprocal. Keep that reciprocal normal even near max().
        work_t divisor = std::min(scale, work_t{1} / limits::min());
        if (divisor > 1 && smallest < limits::min() * divisor) {
            // Use as much of the binary scale as possible while keeping
            // the smallest normal coefficient normal. Leaving the whole
            // row unscaled can overflow even a well-conditioned LU update.
            divisor = smallest < limits::min()
                          ? 1
                          : row_scale(smallest) / limits::min();
            if constexpr (can_widen) {
                if (scale / divisor > 2) {
                    return std::nullopt;
                }
            }
        }
        max_entry = std::max(max_entry, peak / scale);
        const auto weight = divisor == scale ? work_t{1} : scale / divisor;
        rows(i) = {i, divisor, weight, 0};
        work_t sum{};
        for (index_t j = 0; j < n; ++j) {
            lu(i, j) /= divisor;
            const auto v = magnitude(lu(i, j));
            sum += weight == 1 ? v : v / weight;
        }
        norm = std::max(norm, sum);
    }
    const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
    const auto store = [&](index_t i, col_t col, work_t v) {
        const auto narrow = [&] {
            if constexpr (!std::same_as<Calc, float>)
                return core::detail::fp_cast<Calc>(v);
            else if constexpr (std::same_as<typename X::value_type, float>)
                return store_float_result(v);
            else
                return widen_float_result(store_float_result(v));
        };
        const auto result =
            core::detail::fp_cast<typename X::value_type>(narrow());
        if constexpr (X::rank() == 1) {
            x(i) = result;
        } else {
            x(i, col) = result;
        }
    };
    if (diagonal) {
        // Independent equations need no shared scaling or refinement.
        // Divide once in the original units, even when a different row
        // has a very large right-hand side or the quotient is subnormal.
        for (col_t col = 0; col < count; ++col) {
            for (index_t i = 0; i < n; ++i) {
                const work_t b = input(rhs(i, col));
                if (retry_input(b))
                    return std::nullopt;
                const work_t d = input(a(i, i));
                constexpr auto top = std::numeric_limits<Calc>::max();
                if (!core::is_finite_value(b) ||
                    (magnitude(d) < 1 && magnitude(b) > top * magnitude(d))) {
                    return false;
                }
                if constexpr (binary64 && std::same_as<Calc, work_t>) {
                    if (!std::is_constant_evaluated() &&
                        core::detail::tiny_ratio_possible(b, d)) {
                        rows(i).value = core::detail::tiny_ratio(b, d);
                        continue;
                    }
                }
                rows(i).value = b / d;
            }
            for (index_t i = 0; i < n; ++i)
                store(i, col, rows(i).value);
        }
        return true;
    }
    // Compare candidates in equilibrated units even when one row
    // needs a smaller divisor.
    const auto score = [&](index_t i, index_t j) {
        const auto v = magnitude(lu(i, j));
        return rows(i).weight == 1 ? v : v / rows(i).weight;
    };
    using rank_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const work_t eps = n * std::numeric_limits<rank_t>::epsilon();
    const auto safe_pivot = [&](work_t s) {
        return s >= 1 || s * s > eps * norm;
    };
    std::optional<decltype(core::make_tensor<index_t>(axis))> columns;
    const auto column_order = [&]() -> auto & {
        if (!columns) {
            columns.emplace(axis);
            for (index_t j = 0; j < n; ++j)
                (*columns)(j) = j;
        }
        return *columns;
    };
    // Pivot singleton columns first. Their equations are solved last,
    // so their RHS cannot contaminate independent subsystems. Removing
    // a pivot row can expose another singleton. Track column counts in
    // the spare row workspace to keep the search quadratic on sparse
    // matrices. Dense columns need only a search for two nonzeros.
    index_t singletons = 0;
    for (index_t j = 0; j < n;) {
        if (singletons && rows(j).source != 1) {
            ++j;
            continue;
        }
        index_t i = 0;
        while (i < n && (lu(i, j) == 0 || rows(i).value != 0))
            ++i;
        if (i == n)
            return false;
        if (!singletons) {
            index_t k = i + 1;
            while (k < n && lu(k, j) == 0)
                ++k;
            if (k < n) {
                ++j;
                continue;
            }
        }
        if (!safe_pivot(score(i, j))) {
            ++j;
            continue;
        }
        if (!singletons) {
            // No row has moved yet. Borrow source for the number of
            // active rows per column, and value for the removed-row flag.
            for (index_t k = 0; k < n; ++k)
                rows(k).source = 0;
            for (index_t r = 0; r < n; ++r) {
                for (index_t k = 0; k < n; ++k)
                    rows(k).source += lu(r, k) != 0;
            }
        }
        rows(i).value = 1;
        for (index_t k = singletons; k < n; ++k)
            rows(k).source -= lu(i, k) != 0;
        if (singletons != j) {
            auto &order = column_order();
            for (index_t r = 0; r < n; ++r) {
                std::swap(lu(r, singletons), lu(r, j));
            }
            std::swap(order(singletons), order(j));
            std::swap(rows(singletons).source, rows(j).source);
        }
        j = ++singletons;
    }
    if (singletons) {
        for (index_t j = 0; j < n; ++j)
            rows(j).source = j;
    }
    // An isolated row introduces no fill and preserves a small RHS
    // beside a much larger one, even after eliminating a larger entry.
    const auto partial_score = [&](index_t i, index_t j) {
        const auto s = score(i, j);
        if (safe_pivot(s)) {
            for (index_t k = j + 1; k < n; ++k) {
                if (lu(i, k) != 0)
                    return s;
            }
            return limits::max();
        }
        return s;
    };
    // A tiny LU update can reappear as a normal solution component
    // after substitution. Recompute before any column has been written.
    constexpr bool check_range =
        std::same_as<work_t, double> && std::same_as<Calc, double>;
    bool tiny = factor_lu<check_range>(lu, rows, partial_score);
    if constexpr (can_widen) {
        if (tiny)
            return std::nullopt;
    }

    // Extra exponent range must not relax the original rank policy.
    work_t inverse_peak{}, growth_peak = 1;
    const auto suspect_rank = [&] {
        inverse_peak = 0;
        for (index_t i = 0; i < n; ++i) {
            const auto d = score(i, i);
            if (!core::is_finite_value(d) || (d < 1 && d * d <= eps * norm)) {
                return true;
            }
        }
        return needs_rank_check<std::same_as<Calc, float>>(
            lu, rows, eps * norm, growth_peak, inverse_peak);
    };
    const auto variable = [&](index_t j) {
        return columns ? (*columns)(j) : j;
    };
    const auto coefficient = [&](index_t i, index_t j) -> long double {
        const long double v = input(a(rows(i).source, variable(j)));
        return v / rows(i).scale;
    };
    const auto certify = [&] {
        for (index_t i = 0; i < n; ++i) {
            const auto d = score(i, i);
            if (!core::is_finite_value(d) || d <= eps) {
                return false;
            }
        }
        return resolved_rank(lu, rows, eps * norm, coefficient);
    };

    // Complete pivoting can destroy an exact cancellation. Keep the
    // partial factors if their inverse passes the independent check
    // against A. Excessive growth always warrants refactorization.
    const bool growth = excessive_growth<std::same_as<Calc, float>>(
        lu, rows, max_entry, eps * norm, growth_peak);
    bool sensitive = !growth && suspect_rank();
    if (growth || (sensitive && !certify())) {
        // Preserve structural pivots even if another block grew during
        // elimination. Each has a single nonzero and no growth of its own.
        auto &order = column_order();
        for (index_t i = 0; i < n; ++i) {
            const auto r = rows(i).source;
            for (index_t j = 0; j < n; ++j) {
                lu(i, j) = input(a(r, order(j))) / rows(i).scale;
            }
        }
        const auto complete_score = [&](index_t i, index_t j) {
            if (j < singletons && lu(i, j) != 0)
                return limits::max();
            return score(i, j);
        };
        tiny = factor_lu<check_range>(lu, rows, complete_score, &order);
        if constexpr (can_widen) {
            if (tiny)
                return std::nullopt;
        }
        const bool suspect = suspect_rank();
        if constexpr (std::same_as<Calc, float>)
            sensitive |= suspect;
        if (suspect && !certify()) {
            return false;
        }
    }
    // Even a full-rank solve can lose a component larger than half a
    // float ulp of the peak. Reuse the inverse probe to screen for
    // amplified LU roundoff. This is a retry hint, never a rank test.
    const auto cutoff_for = [&](work_t growth_hint) {
        if constexpr (std::same_as<Calc, float>) {
            // Growth in U increases the error that the inverse then
            // amplifies. Both estimates use equilibrated units. After
            // refactorization the old growth is only a separate warning:
            // the inverse estimate now belongs to different factors.
            if (!sensitive) {
                constexpr auto ratio = limits::epsilon() / float_roundoff;
                const auto risk = growth ? std::max(inverse_peak, growth_hint)
                                         : inverse_peak * growth_hint;
                return std::max(float_roundoff, ratio * risk);
            }
        }
        return float_roundoff;
    };
    const auto component_cutoff = cutoff_for(growth_peak);
    // Bound both transposed substitutions for any RHS with |s_i| <= 1.
    // Keep the individual bounds from U for the L pass. A scalar maximum
    // propagated at every step would couple independent columns.
    const auto absolute_peak = [&](index_t size, double limit, const auto &id,
                                   const auto &slot) {
        std::remove_cvref_t<decltype(slot(0))> peak = 0;
        for (index_t i = 0; i < size; ++i) {
            auto &v = slot(i);
            v = 1;
            for (index_t j = 0; j < i; ++j)
                v += magnitude(lu(id(j), id(i))) * slot(j);
            v /= magnitude(lu(id(i), id(i)));
            peak = std::max(peak, v);
            if (peak > limit)
                return peak;
        }
        for (index_t k = size; k > 0; --k) {
            auto &v = slot(k - 1);
            for (index_t j = k; j < size; ++j)
                v += magnitude(lu(id(j), id(k - 1))) * slot(j);
            peak = std::max(peak, v);
            if (peak > limit)
                break;
        }
        return peak;
    };
    // Both signed probes can cancel in the same group of rows. Absolute
    // bounds avoid that cancellation, but can grow rapidly on ordinary
    // dense matrices. Only reconsider components at least half a float
    // significand below the peak, and only for a substantial discrepancy.
    work_t extra_cutoff = 0;
    const auto tail_cutoff = [&](work_t small, work_t large) {
        constexpr double tail = 0x1p-12; // sqrt(float_roundoff)
        const auto cutoff = component_cutoff * large;
        if (n <= small_float_system::capacity || sensitive || tiny ||
            large == 0 || component_cutoff >= tail || small > tail * large)
            return cutoff;
        if (small == 0) {
            // A homogeneous zero can accompany a vulnerable nonzero tail.
            small = large;
            for (index_t i = 0; i < n; ++i) {
                const auto v = magnitude(rows(i).value);
                if (v != 0)
                    small = std::min(small, v);
            }
        }
        if (small <= cutoff || small > tail * large)
            return cutoff;
        if (extra_cutoff == 0) {
            constexpr double ratio =
                std::numeric_limits<double>::epsilon() / float_roundoff;
            const double factor = growth ? 1 : double(growth_peak);
            // Float inputs always have unit row weights. Borrow and
            // restore them once per LU without allocating RHS scratch.
            const double bound = absolute_peak(
                n, tail / (ratio * factor), [](index_t i) { return i; },
                [&](index_t i) -> auto & { return rows(i).weight; });
            for (index_t i = 0; i < n; ++i)
                rows(i).weight = 1;
            const auto hint = bound * ratio * factor;
            extra_cutoff = hint > 2 * component_cutoff ? std::min(tail, hint)
                                                       : component_cutoff;
        }
        return extra_cutoff * large;
    };
    // U can grow much faster than the dimension of the system.
    // Use its largest pivot as additional binary headroom.
    work_t peak = 1;
    for (index_t i = 0; i < n; ++i) {
        peak = std::max(peak, score(i, i));
    }
    const work_t room = 8 * row_scale(work_t(n)) * row_scale(peak);
    struct correction {
        long double value;
        long double bound;
    };
    // Only extreme right-hand sides and refinement need scratch.
    std::optional<decltype(core::make_tensor<correction>(axis))> scratch;
    const auto workspace = [&]() -> auto & {
        if (!scratch) {
            scratch.emplace(axis);
        }
        return *scratch;
    };
    // A tiny coefficient can produce a normal tail even in a well
    // conditioned system. Before rounding, test the existing substitution
    // directly against the original equations. Keep the ordinary column
    // path and every unresolved retry independent of this proposal.
    const auto certify_mixed = [&](col_t col) {
        auto *data = rows.data();
        double lo = std::numeric_limits<double>::max(), hi = 0;
        for (index_t i = 0; i < n; ++i) {
            const auto mag = magnitude(static_cast<double>(data[i].value));
            lo = std::min(lo, mag);
            hi = std::max(hi, mag);
        }
        const double cutoff = float_roundoff * hi;
        if (!(lo > 0x1p-126 && hi < 0x1p126 && lo <= cutoff))
            return false;
        // Give smaller components extra relative slack. In a homogeneous
        // row equal relative weights cannot prove strict dominance.
        // A second tier of tails (e.g. d^2 in a star inverse) needs
        // slack relative to the first tier too. Increase it with the
        // exponent drop past the screening cutoff. Check every row
        // against the original RHS, even if its scaled entries are mixed.
        const double guard = float_tail_guard(n);
        // Compute each radius once. Borrow the unit row weights as in
        // tail_cutoff(), retaining the unrounded solution in place.
        for (index_t j = 0; j < n; ++j) {
            const auto mag = magnitude(data[j].value);
            // A narrow interval may not fit a large common margin.
            // Keep headroom for the peak and its effect on each tail.
            double units = mag < hi ? 12 : 4;
            if (mag < cutoff) {
                const auto exponent = [](double v) {
                    return std::bit_cast<std::uint64_t>(v) >> 52;
                };
                units += 2 * (exponent(cutoff) - exponent(mag));
            }
            data[j].weight = mag * (units * guard);
        }
        const auto trial = [&](index_t j) {
            return correction{data[j].weight, data[j].value};
        };
        const bool certified = verify_float_tail<false>(
            n, trial,
            [&](index_t i, index_t j) {
                return input(a(data[i].source, variable(j)));
            },
            [&](index_t i) { return input(rhs(data[i].source, col)); });
        for (index_t j = 0; j < n; ++j)
            data[j].weight = 1;
        return certified;
    };
    // A signed basis vector can be certified in linear time: its
    // corresponding signed matrix column must equal the original RHS.
    // This avoids refining an entire column for exact cancellations.
    const auto exact_basis_solution = [&](col_t col) {
        index_t k = 0;
        while (k < n && rows(k).value == 0)
            ++k;
        if (k == n || magnitude(rows(k).value) != 1)
            return false;
        for (index_t j = k + 1; j < n; ++j) {
            if (rows(j).value != 0)
                return false;
        }
        const auto src = variable(k);
        for (index_t i = 0; i < n; ++i) {
            if (input(rhs(i, col)) != input(a(i, src)) * rows(k).value)
                return false;
        }
        return true;
    };
    // Test a multiple of one column or a signed pair. The approximate
    // support only proposes a solution. Exact cross products against
    // every original row certify the ratio and all proposed zeros.
    const auto proportional_rhs = [&](col_t col) {
        index_t k = 0, other = n;
        for (index_t j = 1; j < n; ++j) {
            if (magnitude(rows(j).value) > magnitude(rows(k).value))
                k = j;
        }
        const auto peak = magnitude(rows(k).value);
        for (index_t j = 0; j < n; ++j) {
            if (j == k || magnitude(rows(j).value) <= float_roundoff * peak)
                continue;
            if (other != n || magnitude(rows(j).value) != peak)
                return false;
            other = j;
        }
        const auto src = variable(k);
        const bool minus =
            other != n && (rows(k).value < 0) != (rows(other).value < 0);
        double p = 0, q = 0;
        for (index_t i = 0; i < n; ++i) {
            double v = input(a(i, src));
            if (other != n) {
                const double w = input(a(i, variable(other)));
                // Align at most 28 places so the sum is exact in double.
                // Limit its significand to 24 bits before multiplication.
                if (v != 0 && w != 0 &&
                    (magnitude(v) < magnitude(w) * 0x1p-28 ||
                     magnitude(w) < magnitude(v) * 0x1p-28))
                    return false;
                v += minus ? -w : w;
                if (std::bit_cast<std::uint64_t>(v) & ((1u << 29) - 1))
                    return false;
            }
            const double b = input(rhs(i, col));
            if (q == 0) {
                if (v == 0 && b == 0)
                    continue;
                constexpr auto top = std::numeric_limits<float>::max();
                if (b == 0 || magnitude(b) > top * magnitude(v))
                    return false;
                p = b;
                q = v;
            } else if (p * v != q * b) {
                return false;
            }
        }
        if (q == 0)
            return false;
        for (index_t j = 0; j < n; ++j)
            rows(j).value = 0;
        rows(k).value = p / q;
        if (other != n)
            rows(other).value = minus ? -rows(k).value : rows(k).value;
        return true;
    };
    // A small coupled core can feed arbitrarily many singleton equations.
    // Carry all values over the same denominator, rather than feeding a
    // rounded quotient back into the next equation. The two numerator parts
    // reuse the correction buffer. Accept this representation only if every
    // original row holds exactly, including the core equations.
    // The maximum double is outside the admissible numerator range. It
    // marks rows outside this component without a separate membership array.
    constexpr double inactive = std::numeric_limits<double>::max();
    const auto scaled_chain = [&](col_t col,
                                  auto &trial) -> std::optional<bool> {
        constexpr int cap = small_float_system::capacity;
        index_t ids[cap]{};
        int size = 0;
        double scale = 1;
        for (index_t i = 0; i < n; ++i) {
            if (trial(i).value == inactive)
                continue;
            if (i >= singletons) {
                if (size == cap)
                    return std::nullopt;
                ids[size++] = i;
            } else {
                // Include non-binary pivot factors in the common denominator.
                // A power-of-two rescaling keeps this multiplier in [1, 2).
                const double v =
                    magnitude(input(a(rows(i).source, variable(i))));
                if (v == 0)
                    return std::nullopt;
                scale *= v / row_scale(v);
                if (scale >= 2)
                    scale *= .5;
            }
        }
        small_float_system core_block{};
        core_block.a[1][1] = core_block.a[2][2] = 1;
        for (int i = 0; i < size; ++i) {
            const auto src = rows(ids[i]).source;
            core_block.a[i][cap] = input(rhs(src, col));
            for (int j = 0; j < size; ++j) {
                core_block.a[i][j] = input(a(src, variable(ids[j])));
            }
        }
        const double d =
            size ? scale * core_block.determinant(size, 0, 0) : scale;
        if (d == 0)
            return std::nullopt;
        for (int j = 0; j < size; ++j) {
            trial(ids[j]) = {scale * core_block.determinant(size, j, cap), 0};
        }
        // These bounds keep products with any float and their least
        // significant bits normal in double, even after cancellation.
        const auto safe = [](double v) {
            return v == 0 ||
                   (magnitude(v) >= 0x1p-800 && magnitude(v) <= 0x1p660);
        };
        for (index_t k = n; k > 0; --k) {
            const index_t i = k - 1, first = std::min(i, singletons);
            if (trial(i).value == inactive)
                continue;
            const auto src = rows(i).source;
            for (index_t j = 0; j < first; ++j) {
                if (coefficient(i, j) != 0)
                    return std::nullopt;
            }
            const auto count = 2 * static_cast<std::size_t>(n - first);
            const auto residual = [&] {
                return retry_product<double>(
                    count + 1,
                    [&](auto j) {
                        return j == count
                                   ? input(rhs(src, col))
                                   : -input(a(src, variable(first + j / 2)));
                    },
                    [&](auto j) {
                        if (j == count)
                            return d;
                        const auto &x = trial(first + j / 2);
                        if (x.value == inactive)
                            return 0.;
                        return static_cast<double>(j % 2 ? x.bound : x.value);
                    },
                    std::numeric_limits<double>::quiet_NaN());
            };
            if (i < singletons) {
                const double pivot = input(a(src, variable(i)));
                if (pivot == 0)
                    return std::nullopt;
                auto &v = trial(i);
                v = {};
                const double hi = residual() / pivot;
                if (!safe(hi))
                    return std::nullopt;
                v.value = hi;
                const double r = residual();
                if (r == 0)
                    continue;
                v.bound = r / pivot;
                if (!safe(v.bound))
                    return std::nullopt;
                if (residual() == 0)
                    continue;
                // The true numerator may require a third part. The
                // endpoint times d needs only two. Since all earlier
                // dependencies are exact, test the range directly there.
                constexpr double top = std::numeric_limits<float>::max();
                const double limit = (hi < 0) != (d < 0) ? -top : top;
                const double head = d * limit;
                const auto tail = retry_product<double>(
                    2, [&](int j) { return j ? -head : d; },
                    [&](int j) { return j ? 1. : limit; }, 0.);
                v = {head, tail};
                const double e = residual();
                if (e != 0 && ((e < 0) != (pivot < 0)) == (hi < 0))
                    return false;
                return std::nullopt;
            }
            if (residual() != 0)
                return std::nullopt;
        }
        for (index_t i = 0; i < n; ++i) {
            if (trial(i).value == inactive)
                continue;
            const double hi = trial(i).value, lo = trial(i).bound;
            const auto diff = [&](double limit) {
                return retry_product<double>(
                    3,
                    [&](int j) { return j == 0   ? hi
                                        : j == 1 ? lo
                                                 : -limit; },
                    [&](int j) { return j == 2 ? d : 1.; }, 0.);
            };
            double value{};
            if (!small_float_system::round_ratio(hi + lo, d, value, diff))
                return false;
            rows(i).value = value;
        }
        return true;
    };
    const auto exact_residual = [&](index_t i, col_t col, const auto &value) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(residuals);
#endif
        const auto src = rows(i).source;
        const auto length = static_cast<std::size_t>(n);
        return retry_product<double>(
            length + 1,
            [&](auto j) {
                return j == length ? input(rhs(src, col))
                                   : -input(a(src, variable(j)));
            },
            [&](auto j) {
                return j == length ? 1. : static_cast<double>(value(j));
            },
            std::numeric_limits<double>::quiet_NaN());
    };
    // Only rounded float columns can use this check. Keep full integer
    // accumulation for all other exact_residual callers.
    const auto rounded_residual = [&](index_t i, col_t col) {
        const auto src = rows(i).source;
        const auto term = [&](index_t j) {
            return input(a(src, variable(j))) * rows(j).value;
        };
        const auto r = float_residual_if_exact(n, input(rhs(src, col)), term);
        if (r)
            return *r;
        return exact_residual(i, col, [&](index_t j) { return rows(j).value; });
    };
    // Start from the first nonzero residual. Earlier rows do not
    // require a second scan of the original equations.
    const auto small_correction = [&](col_t col, bool require_exact,
                                      index_t first, double residual) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(corrections);
#endif
        auto &delta = workspace();
        const auto value = [&](index_t j) { return rows(j).value; };
        for (index_t i = 0; i < first; ++i)
            delta(i).value = 0;
        delta(first).value = residual / rows(first).scale;
        for (index_t i = first + 1; i < n; ++i)
            delta(i).value = rounded_residual(i, col) / rows(i).scale;
        substitute(lu, delta);
        if (!require_exact) {
            index_t i = 0;
            while (i < n && magnitude(delta(i).value) <=
                                float_roundoff * magnitude(value(i)))
                ++i;
            if (i == n)
                return true;
        }
        // A large update can recover a representable solution. Commit
        // it only when all original equations hold exactly. Otherwise
        // leave the rounded column intact for the usual fallback.
        for (index_t i = 0; i < n; ++i) {
            const auto next = value(i) + delta(i).value;
            // Preserve a structural zero, including its sign. Every
            // original row must still pass the exact residual check.
            if (next == 0 && value(i) == 0) {
                delta(i).bound = value(i);
                continue;
            }
            if (!(magnitude(next) >= 0x1p-126 &&
                  magnitude(next) <= std::numeric_limits<float>::max()))
                return false;
            delta(i).bound = rounded_value(static_cast<double>(next));
        }
        const auto trial = [&](index_t i) { return delta(i).bound; };
        for (index_t i = 0; i < n; ++i)
            if (exact_residual(i, col, trial) != 0)
                return false;
        for (index_t i = 0; i < n; ++i)
            rows(i).value = trial(i);
        return true;
    };
    // LU growth can flag an exact column. Prove each equation before
    // allocating scratch for a correction.
    const auto correct_if_needed = [&](col_t col, bool require_exact) {
        for (index_t i = 0; i < n; ++i) {
            const auto r = rounded_residual(i, col);
            if (r != 0)
                return small_correction(col, require_exact, i, r);
        }
        return true;
    };
    constexpr int cap = small_float_system::capacity;
    const auto small_block = [&](col_t col, int size, const index_t *ids) {
        small_float_system system{};
        system.a[1][1] = system.a[2][2] = 1;
        for (int i = 0; i < size; ++i) {
            const auto r = rows(ids[i]).source;
            system.a[i][cap] = input(rhs(r, col));
            for (int j = 0; j < size; ++j) {
                system.a[i][j] = input(a(r, variable(ids[j])));
            }
        }
        double values[cap]{};
        if (!system.solve(size, values))
            return false;
        for (int k = 0; k < size; ++k)
            rows(ids[k]).value = values[k];
        return true;
    };
    std::optional<retry_data> retry;
    std::size_t pending = 0;
    // A tile can contain both full retries and columns where only a
    // disconnected block with mixed coefficients needs another solve.
    unsigned mixed_only = 0;
    static_assert(tile <= std::numeric_limits<unsigned>::digits);
    const auto order = static_cast<std::size_t>(n);
    const auto solve_blocks = [&](col_t col) {
        if (n <= cap) {
            const index_t ids[cap]{0, 1, 2, 3};
            return small_block(col, static_cast<int>(n), ids);
        }
        if (!retry)
            retry.emplace();
        // Allocate for the tile before recording any columns. A growing
        // buffer must not invalidate an earlier column in this tile.
        auto *v = retry->values.get(order * std::min<std::size_t>(count, tile));
        for (index_t i = 0; i < n; ++i)
            v[pending * order + i] =
                std::bit_cast<std::uint32_t>(store_float_result(rows(i).value));
        retry->columns[pending++] = col;
        return true;
    };
    const auto partition = [&] {
        if (!retry)
            retry.emplace();
        auto &batch = *retry;
        // Discover independent pivot pairs once, only on a retry. A
        // sorted list lets each block use the original triangular factors
        // without copying them or assuming contiguous input rows.
        auto *members = batch.partition.get(2 * order);
        auto *lengths = members + order;
        if (!batch.partitioned) {
            auto &trial = workspace();
            for (index_t i = 0; i < n; ++i)
                trial(i).bound = 0;
            index_t end = 0;
            for (index_t i = 0; i < n; ++i) {
                if (trial(i).bound != 0)
                    continue;
                const index_t start = end;
                members[end++] = i;
                trial(i).bound = 1;
                for (index_t k = start; k < end; ++k) {
                    const index_t u = members[k];
                    for (index_t j = 0; j < n; ++j) {
                        if (trial(j).bound == 0 && (coefficient(u, j) != 0 ||
                                                    coefficient(j, u) != 0)) {
                            members[end++] = j;
                            trial(j).bound = 1;
                        }
                    }
                }
                lengths[start] = end - start;
                if (end - start > 1)
                    lengths[start + 1] = 0;
                if (end == n && start == 0) {
                    for (index_t j = 0; j < n; ++j)
                        members[j] = j;
                } else {
                    std::sort(members + start, members + end);
                }
            }
            batch.partitioned = true;
        }
        return members;
    };
    // Check the bound locally to exclude amplification in a different
    // block. Allow twofold headroom as in the signed probe screening.
    const auto amplified = [&](const index_t *ids, index_t size) {
        auto &trial = workspace();
        constexpr auto floor =
            float_roundoff * float_roundoff / limits::epsilon();
        const auto limit = floor / (2 * growth_peak);
        return absolute_peak(
                   size, limit, [&](index_t i) { return ids[i]; },
                   [&](index_t i) -> auto & { return trial(i).value; }) > limit;
    };
    // Use the second length slot in non-singleton blocks for flags
    // shared by all columns and tiles. Mixing depends on A alone.
    // Checking it during a flush must not touch the active trial rows.
    enum : index_t { uniform = 1, spread = 2, bounded = 4, high = 8 };
    const auto block_mixed = [&](index_t &flags, const index_t *ids,
                                 index_t size) {
        if (flags & (uniform | spread))
            return bool(flags & spread);
        for (index_t i = 0; i < size; ++i) {
            work_t lo = limits::max(), hi = 0;
            for (index_t j = 0; j < size; ++j) {
                const work_t mag =
                    magnitude(input(a(rows(ids[i]).source, variable(ids[j]))));
                if (mag == 0)
                    continue;
                lo = std::min(lo, mag);
                hi = std::max(hi, mag);
            }
            if (lo <= float_roundoff * hi) {
                flags |= spread;
                return true;
            }
        }
        flags |= uniform;
        return false;
    };
    // Once the zero rows are proven closed, localize the remaining
    // warnings. Do not let a disconnected homogeneous block force a
    // correction of the other components.
    const auto active_components = [&](col_t col, bool mixed, bool warned,
                                       work_t cutoff) {
        if (n <= cap || growth)
            return false;
        auto *members = partition();
        auto *lengths = members + order;
        if (lengths[0] == n)
            return false;
        bool correct_uniform = false;
        for (index_t start = 0; start < n; start += lengths[start]) {
            const index_t size = lengths[start];
            if (size == 1)
                continue;
            const auto *ids = members + start;
            bool active = false, risk = false;
            for (index_t k = 0; k < size; ++k) {
                const auto mag = magnitude(rows(ids[k]).value);
                active |= mag != 0;
                risk |= mag != 0 && mag <= cutoff;
            }
            if (!active)
                continue;
            auto &flags = lengths[start + 1];
            if (warned && risk && !(flags & (bounded | high)))
                flags |= amplified(ids, size) ? high : bounded;
            const bool spread_here = mixed && block_mixed(flags, ids, size);
            if (spread_here || (warned && risk && (flags & high))) {
                for (index_t k = 0; k < size; ++k) {
                    if (rounded_residual(ids[k], col) == 0)
                        continue;
                    if (!mixed || spread_here)
                        return false;
                    correct_uniform = true;
                    break;
                }
            }
        }
        // Every active mixed equation holds exactly. A warning in a
        // disjoint uniform block still needs its usual correction, but
        // does not require eliminating all blocks together.
        return !correct_uniform || correct_if_needed(col, false);
    };
    const auto flush = [&]() {
        auto &batch = *retry;
        auto *v = batch.values.get(order * std::min<std::size_t>(count, tile));
        const auto value = [&](std::size_t c, index_t i) {
            return widen_float_result(std::bit_cast<float>(v[c * order + i]));
        };
        auto &trial = workspace();
        auto *members = partition();
        auto *lengths = members + order;
        for (index_t i = 0; i < n; ++i)
            trial(i) = {inactive, 0};
        // Original binary32 coefficients in pivot order. The right-hand
        // sides may have different exponents and need not be adjacent.
        const auto exact_block = [&](const index_t *ids, std::size_t size,
                                     const auto &cols, std::size_t width) {
            if (size > std::numeric_limits<std::size_t>::max() / (size + width))
                return false;
            auto *data = batch.matrix.get(size * (size + width));
            std::size_t k = 0;
            for (std::size_t i = 0; i < size; ++i) {
                const auto r = rows(ids[i]).source;
                for (std::size_t j = 0; j < size; ++j)
                    data[k++] = std::bit_cast<std::uint32_t>(
                        to_float(a(r, variable(ids[j]))));
                for (std::size_t h = 0; h < width; ++h) {
                    const auto col = batch.columns[cols[h]];
                    data[k++] =
                        std::bit_cast<std::uint32_t>(to_float(rhs(r, col)));
                }
            }
            if (!exact::solve(data, size, width, batch.scratch))
                return false;
            k = 0;
            for (std::size_t i = 0; i < size; ++i)
                for (std::size_t h = 0; h < width; ++h)
                    v[cols[h] * order + ids[i]] = data[k++];
            return true;
        };
        for (index_t start = 0; start < n; start += lengths[start]) {
            const index_t size = lengths[start];
            const auto *ids = members + start;
            for (index_t j = 0; j < size; ++j)
                trial(ids[j]) = {};
            const bool independent =
                mixed_only && size > 1 &&
                !block_mixed(lengths[start + 1], ids, size);
            std::size_t cols[tile]{}, width = 0;
            for (std::size_t c = 0; c < pending; ++c) {
                if (independent && (mixed_only & (1u << c)))
                    continue;
                const auto col = batch.columns[c];
                if (size <= cap) {
                    if (!small_block(col, static_cast<int>(size), ids))
                        return false;
                } else {
                    const auto candidate = [&](index_t j) {
                        return value(c, j);
                    };
                    index_t j = 0;
                    while (j < size &&
                           exact_residual(ids[j], col, candidate) == 0)
                        ++j;
                    if (j == size)
                        continue;
                    // A sensitive neighbour does not imply this block
                    // needs exact elimination. Check its own rounding
                    // intervals against the original equations first.
                    if (size < n) {
                        const auto local = [&](index_t k) -> auto & {
                            return rows(ids[k]);
                        };
                        auto work = [&](index_t k) -> auto & {
                            return trial(ids[k]);
                        };
                        if (certify_float_tail<true>(
                                component_lu{lu, ids, size}, local, work,
                                [&](index_t r, index_t k) {
                                    return input(
                                        a(local(r).source, variable(ids[k])));
                                },
                                [&](index_t r) {
                                    return input(rhs(local(r).source, col));
                                })) {
                            for (index_t k = 0; k < size; ++k)
                                v[c * order + ids[k]] =
                                    std::bit_cast<std::uint32_t>(
                                        store_float_result(work(k).bound));
                            continue;
                        }
                    }
                    // Keep the linear-storage shortcut for singleton chains.
                    if (singletons != 0 || size < n)
                        for (index_t k = 0; k < size; ++k)
                            trial(ids[k]) = {};
                    const auto ok = scaled_chain(col, trial);
                    if (!ok) {
                        cols[width++] = c;
                        continue;
                    }
                    if (!*ok)
                        return false;
                }
                for (index_t j = 0; j < size; ++j)
                    v[c * order + ids[j]] = std::bit_cast<std::uint32_t>(
                        store_float_result(rows(ids[j]).value));
            }
            if (width && !exact_block(ids, size, cols, width))
                return false;
            for (index_t j = 0; j < size; ++j)
                trial(ids[j]).value = inactive;
        }
        for (std::size_t c = 0; c < pending; ++c)
            for (index_t i = 0; i < n; ++i)
                store(variable(i), batch.columns[c], value(c, i));
        pending = 0;
        mixed_only = 0;
        return true;
    };
    const auto tol = (2.L * n + 1) * std::numeric_limits<Calc>::epsilon();
    // A rank certificate alone does not select the most accurate solution.
    // On sensitive systems form b - A*x with one final rounding, including
    // the RHS in the same exact dot product. Keep the best iterate even
    // when rounding temporarily increases the residual. Reuse the correction
    // buffer for the trial solution and its update, one column at a time.
    const auto refine_sensitive = [&](col_t col) {
        // A cancelled component can be hundreds of exponents smaller
        // than its first estimate. Allow enough steps to recover two
        // binary64 exponent ranges at nearly a significand per step.
        // Exact or unchanged iterates still terminate immediately.
        constexpr int max_corrections = std::same_as<Calc, double> ? 48 : 16;
        auto &trial = workspace();
        // The bound field holds the candidate until verify() needs it.
        for (index_t j = 0; j < n; ++j) {
            trial(j).bound = rows(j).value;
        }
        long double best = std::numeric_limits<long double>::infinity();
        long double best_change = 1;
        index_t best_nonzero = n;
        for (int step = 0; step <= max_corrections; ++step) {
            long double error{};
            index_t nonzero{};
            for (index_t i = 0; i < n; ++i) {
                const auto r = exact_residual(
                    i, col, [&](index_t j) { return trial(j).bound; });
                if (!core::is_finite_value(r))
                    return;
                nonzero += r != 0;
                trial(i).value = static_cast<long double>(r) / rows(i).scale;
                if (r != 0) {
                    // Compare row-wise backward errors. A large equation
                    // can have an irreducible residual exceeding the entire
                    // RHS of a different equation. Use the same headroom
                    // as substitution on binary64-only platforms.
                    const long double scale = rows(i).scale * rows(i).weight;
                    const long double down =
                        wider_solve_v<Calc> ? 1.L : 1.L / room;
                    const auto src = rows(i).source;
                    long double bound = magnitude(scaled_rhs(
                        static_cast<long double>(input(rhs(src, col))), scale,
                        down));
                    for (index_t j = 0; j < n; ++j) {
                        bound += magnitude(coefficient(i, j) / rows(i).weight) *
                                 (magnitude(trial(j).bound) * down);
                    }
                    const auto residual = magnitude(
                        scaled_rhs(static_cast<long double>(r), scale, down));
                    error =
                        std::max(error, bound == 0 ? 1.L : residual / bound);
                }
            }
            // A large component can have an irreducible rounding error.
            // Among candidates with acceptable row errors, prefer the
            // smallest relative correction. Enforcing an extra exact row
            // may otherwise change the sign of a much smaller component.
            long double change = 0;
            if (error != 0) {
                substitute(lu, trial);
                if constexpr (std::same_as<Calc, double>) {
                    // A homogeneous equation can retain relative error 1
                    // while its components converge rapidly to zero. Try
                    // removing just those cancelled by their correction,
                    // and accept only if *all* original equations agree.
                    if (step != 0 && error > tol && !tiny) {
                        const auto candidate = [&](index_t j) {
                            const auto &t = trial(j);
                            return magnitude(t.bound + t.value) <=
                                           0x1p-26 * magnitude(t.bound)
                                       ? 0.L
                                       : t.bound;
                        };
                        index_t i = 0;
                        while (i < n && exact_residual(i, col, candidate) == 0)
                            ++i;
                        if (i == n) {
                            for (index_t j = 0; j < n; ++j) {
                                rows(j).value = candidate(j);
                            }
                            return;
                        }
                    }
                }
                if (error <= tol) {
                    for (index_t j = 0; j < n; ++j) {
                        const auto d = magnitude(trial(j).value);
                        if (d == 0)
                            continue;
                        // A component converging to zero may be entirely
                        // cancellation noise.
                        // Measure a binary64 correction in the current
                        // units. An obsolete, much larger estimate can
                        // make a still-incorrect sign look converged.
                        auto base = magnitude(trial(j).bound);
                        if constexpr (std::same_as<Calc, float>)
                            base = std::max<long double>(
                                base, magnitude(rows(j).value));
                        if (d > 0x1p-26 * base) {
                            long double local{};
                            for (index_t k = j + 1; k < n; ++k) {
                                const auto v = lu(j, k) * trial(k).value;
                                local = std::max(local, magnitude(v));
                            }
                            const auto floor =
                                local * 0x1p-26 / magnitude(lu(j, j));
                            base = std::max(base, floor);
                        }
                        change = std::max(change, d >= base ? 1.L : d / base);
                    }
                } else {
                    change = 1;
                }
            }
            if (change < best_change ||
                (change == best_change &&
                 (error < best || (error == best && nonzero < best_nonzero)))) {
                if (step != 0) {
                    for (index_t j = 0; j < n; ++j) {
                        rows(j).value = trial(j).bound;
                    }
                }
                best = error;
                best_change = change;
                best_nonzero = nonzero;
            }
            if (best == 0 || step == max_corrections)
                return;
            bool changed = false;
            for (index_t j = 0; j < n; ++j) {
                auto &t = trial(j);
                // Refinement can add zero to a subnormal trial on
                // platforms with binary64 long double.
                const auto v = core::detail::fp_sum(t.bound, t.value);
                if (!core::is_finite_value(v) ||
                    magnitude(v) > std::numeric_limits<Calc>::max())
                    return;
                auto next = static_cast<Calc>(rhs_precision<true>(v));
                if constexpr (std::same_as<Calc, float>) {
                    next = rounded_float(next);
                }
                changed |= next != t.bound;
                t.bound = next;
            }
            if (!changed)
                return;
        }
    };
    const auto verify = [&](col_t col, long double shrink,
                            bool allow_correction = true) {
        const auto residual = [&](index_t i) {
            const long double b = input(rhs(rows(i).source, col));
            const long double scale = rows(i).scale;
            if constexpr (std::same_as<Calc, float>) {
                // Binary32 products fit exactly in double. Accumulate
                // before scaling, without one division per coefficient.
                double r = b, bound = magnitude(b);
                for (index_t j = 0; j < n; ++j) {
                    const auto aij = input(a(rows(i).source, variable(j)));
                    const double term = aij * rows(j).value;
                    r -= term;
                    bound += magnitude(term);
                }
                return correction{r / scale, bound / scale};
            }
            auto r = scaled_rhs(b, scale, shrink);
            auto bound = magnitude(r);
            for (index_t j = 0; j < n; ++j) {
                const auto term = coefficient(i, j) * (rows(j).value * shrink);
                r -= term;
                bound += magnitude(term);
            }
            if constexpr (!wider_solve_v<Calc> && std::same_as<Calc, double> &&
                          binary64_product<Calc>) {
                // With no extra exponent range the verification itself
                // can lose several products below the subnormal floor.
                // Preserve their combined contribution before correcting x.
                if (bound < std::numeric_limits<Calc>::min() /
                                std::numeric_limits<Calc>::epsilon()) {
                    const auto exact = exact_residual(
                        i, col, [&](index_t j) { return rows(j).value; });
                    // An unscaled residual may underflow even when the
                    // equilibrated residual is normal. Preserve the latter.
                    constexpr auto normal = std::numeric_limits<Calc>::min();
                    if (core::is_finite_value(exact) &&
                        (scale >= 1 || magnitude(exact) >= normal)) {
                        r = scaled_rhs(static_cast<long double>(exact), scale,
                                       shrink);
                    }
                }
            }
            return correction{r, bound};
        };
        const auto acceptable = [&](index_t i, const correction &r) {
            const auto relative = tol * r.bound;
            if (magnitude(r.value) <= relative)
                return true;
            // Rounding a solution component below the normal range can
            // cost half a subnormal unit. Apply that allowance only to
            // equations containing the component, in residual units.
            using result_limits = std::numeric_limits<Calc>;
            long double weight{};
            for (index_t j = 0; j < n; ++j) {
                if (magnitude(rows(j).value) < result_limits::min()) {
                    weight += magnitude(coefficient(i, j));
                }
            }
            const auto rounding =
                weight * shrink * result_limits::denorm_min() / 2;
            return magnitude(r.value) <= relative + rounding;
        };
        for (index_t i = 0; i < n; ++i) {
            const auto r = residual(i);
            if (!core::is_finite_value(r.value)) {
                return false;
            }
            if (acceptable(i, r)) {
                continue;
            }
            if (!allow_correction)
                return false;
            // A correction can move an error to a formerly exact row.
            // Recompute every denominator at the current solution. Only
            // correct unresolved rows, so an unavoidable rounding error
            // in a large equation cannot swamp a smaller equation.
            auto &delta = workspace();
            // A well-conditioned block can start with an error as large
            // as the largest RHS even when its own RHS is nearly zero.
            // Budget half a working significand of progress per step
            // across the result type's full exponent range. Stop as soon
            // as the correction no longer changes the rounded result.
            using result_limits = std::numeric_limits<Calc>;
            constexpr int span = result_limits::max_exponent -
                                 result_limits::min_exponent +
                                 result_limits::digits;
            constexpr int max_corrections =
                std::max(24, 2 + span / (limits::digits / 2));
            for (int step = 0; step <= max_corrections; ++step) {
                bool converged = true;
                for (index_t j = 0; j < n; ++j) {
                    auto &d = delta(j);
                    d = residual(j);
                    if (!core::is_finite_value(d.value))
                        return false;
                    if (acceptable(j, d))
                        d.value = 0;
                    else
                        converged = false;
                }
                if (converged)
                    return true;
                if (step == max_corrections)
                    break;

                // Refinement can shrink a homogeneous subsystem towards
                // zero forever without decreasing its relative residual.
                // Try zeroing just the variables in failing homogeneous
                // rows. Keep this candidate only if every equation passes.
                if (step == 1) {
                    for (index_t j = 0; j < n; ++j) {
                        delta(j).bound = rows(j).value;
                    }
                    // Clearing a variable can expose a dependency in a
                    // previously satisfied homogeneous equation. Each
                    // additional pass clears at least one more variable.
                    for (index_t pass = 0;; ++pass) {
                        bool changed = false, valid = true;
                        for (index_t j = 0; j < n; ++j) {
                            if (pass == 0) {
                                if (delta(j).value == 0)
                                    continue;
                            } else {
                                const auto test = residual(j);
                                if (core::is_finite_value(test.value) &&
                                    acceptable(j, test))
                                    continue;
                            }
                            valid = false;
                            if (pass == n ||
                                input(rhs(rows(j).source, col)) != 0) {
                                continue;
                            }
                            for (index_t k = 0; k < n; ++k) {
                                if (coefficient(j, k) != 0) {
                                    rows(k).value = 0;
                                    changed = true;
                                }
                            }
                        }
                        if (valid)
                            return true;
                        if (!changed)
                            break;
                    }
                    for (index_t j = 0; j < n; ++j) {
                        rows(j).value = delta(j).bound;
                    }
                }
                substitute(lu, delta);
                bool changed = false;
                for (index_t j = 0; j < n; ++j) {
                    const auto v = rows(j).value + delta(j).value / shrink;
                    if (!core::is_finite_value(v) ||
                        magnitude(v) > std::numeric_limits<Calc>::max()) {
                        return false;
                    }
                    const auto next = rounded_value(v);
                    changed |= next != rows(j).value;
                    rows(j).value = next;
                }
                if (!changed && step != 0)
                    return false;
            }
            return false;
        }
        return true;
    };
    for (col_t col = 0; col < count; ++col) {
        // A normalized RHS can exceed max() even when every component of
        // the solution fits. Leave room for sums of n normalized terms.
        work_t down = 1;
        bool small_rhs = lift != nullptr;
        const auto needs_scale = [&](index_t i) {
            const auto scale = rows(i).scale;
            return scale < room &&
                   magnitude(rows(i).value) > (limits::max() / room) * scale;
        };
        for (index_t i = 0; i < n; ++i) {
            const work_t b = input(rhs(rows(i).source, col));
            if (retry_input(b))
                return std::nullopt;
            if (!core::is_finite_value(b)) {
                return false;
            }
            rows(i).value = b;
            if constexpr (std::same_as<work_t, Calc>) {
                if (needs_scale(i)) {
                    down = 1 / room;
                }
            }
            if constexpr (std::same_as<work_t, Calc> &&
                          std::same_as<Calc, double>) {
                if (!small_rhs && b != 0) {
                    // A normal equilibrated RHS can still lose a product,
                    // difference or quotient in substitution. Detect this
                    // before choosing between widening and a binary lift.
                    const auto scale = rows(i).scale;
                    constexpr auto low = limits::min() * 0x1p64;
                    small_rhs =
                        (scale > 1 && magnitude(b) < limits::min() * scale) ||
                        (magnitude(b) <= low * std::max(1., scale) &&
                         (!can_widen || core::detail::protect_subnormals()));
                }
            }
        }
        // Without a wider exponent range, one RHS can require both a
        // downward shift and a lift in disconnected LU blocks. Propagate
        // each constraint through the block before changing any values.
        constexpr bool local = !can_widen && std::same_as<work_t, Calc>;
        bool lift_all = false, lift_blocks = false;
        if constexpr (local) {
            // A negative mark is pending. Reuse correction storage until
            // substitution has restored the original units.
            const auto spread = [&](work_t from, work_t to, bool directed) {
                auto &marks = workspace();
                for (;;) {
                    index_t i = 0;
                    while (i < n && marks(i).bound >= 0)
                        ++i;
                    if (i == n)
                        break;
                    marks(i).bound = to;
                    for (index_t j = 0; j < n; ++j) {
                        if (marks(j).bound == from &&
                            (lu(j, i) != 0 || (!directed && lu(i, j) != 0)))
                            marks(j).bound = -1;
                    }
                }
            };
            if (down != 1) {
                auto &marks = workspace();
                for (index_t i = 0; i < n; ++i)
                    marks(i).bound = needs_scale(i) ? -1 : 1;
                // In mixed columns a large dependent must not shrink
                // the tiny inputs it consumes. Scale downstream only.
                spread(1, down, small_rhs);
                if constexpr (binary64) {
                    if (small_rhs) {
                        // A connected block with both extreme scales cannot
                        // use a common downshift. Try its original units.
                        for (index_t i = 0; i < n; ++i) {
                            const auto v = magnitude(rows(i).value);
                            if (marks(i).bound == down && v != 0 &&
                                v < (limits::min() / down) * rows(i).scale)
                                marks(i).bound = -1;
                        }
                        spread(down, 1, false);
                    }
                }
            }
            if constexpr (binary64) {
                if (small_rhs) {
                    // Keep the equilibrated entries bounded by one.
                    // Raw entries above one can still be lifted safely
                    // when the row divisor is large enough.
                    const auto bounded = [&](index_t i) {
                        return magnitude(rows(i).value) <=
                               std::min(limits::max() * 0x1p-64, rows(i).scale);
                    };
                    lift_all = down == 1;
                    for (index_t i = 0; i < n && lift_all; ++i)
                        lift_all = bounded(i);
                    if (!lift_all) {
                        auto &marks = workspace();
                        for (index_t i = 0; i < n; ++i) {
                            if (down == 1 || marks(i).bound == 1)
                                marks(i).bound = bounded(i) ? 0x1p64 : -1;
                        }
                        spread(0x1p64, 1, true);
                        lift_blocks = true;
                    }
                    for (index_t i = 0; i < n; ++i) {
                        if (lift_all || workspace()(i).bound > 1)
                            rows(i).value *= 0x1p64;
                    }
                }
            }
        }
        const auto solve_one = [&]<typename T>(auto &values, T factor) {
            constexpr bool wide_rhs = !std::same_as<T, work_t>;
            const auto factor_for = [&](index_t i) -> T {
                if constexpr (local) {
                    if (factor != 1) {
                        const auto shift = static_cast<T>(workspace()(i).bound);
                        return std::min(T{1}, shift);
                    }
                }
                return factor;
            };
            T smallest = std::numeric_limits<T>::max(), largest{};
            for (index_t i = 0; i < n; ++i) {
                const T b = rows(i).value, scale = rows(i).scale;
                const T shrink = factor_for(i);
                if (scale < 1 && magnitude(b) * shrink >
                                     std::numeric_limits<T>::max() * scale) {
                    return false;
                }
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_blocks && shrink == 1) {
                        values(i).value = mixed_divide(b, scale);
                        continue;
                    }
                }
                values(i).value =
                    rhs_precision<wide_rhs>(scaled_rhs(b, scale, shrink));
                if constexpr (std::same_as<Calc, float>) {
                    const T mag = magnitude(values(i).value);
                    if (mag != 0)
                        smallest = std::min(smallest, mag);
                    largest = std::max(largest, mag);
                }
            }
            // Float systems use a double LU, whose substitutions can
            // still lose every bit of a smaller, independent equation.
            // Recheck suspect columns after rounding to the result type.
            constexpr bool check =
                binary64_product<double> &&
                (std::same_as<Calc, double> || std::same_as<Calc, float>);
            constexpr bool watch = check && std::same_as<Calc, double>;
            bool lost = [&] {
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_blocks) {
                        return substitute_mixed(lu, values, workspace());
                    }
                }
                return substitute<wide_rhs, watch>(lu, values);
            }();
            const bool mixed_rhs = smallest <= float_roundoff * largest;
            bool mixed = mixed_rows != 0 || mixed_rhs;
            if constexpr (check && std::same_as<Calc, float> && !wide_rhs) {
                // A mixed RHS alone can leave a normal tail. Certify
                // against the original equations before rounding it.
                if (mixed && !growth && !sensitive && !tiny && n > cap &&
                    certify_mixed(col))
                    return true;
            }
            smallest = std::numeric_limits<T>::max();
            largest = 0;
            index_t zeros = 0;
            bool boundary = false;
            for (index_t i = 0; i < n; ++i) {
                auto v = values(i).value;
                if constexpr (local && binary64 && !wide_rhs) {
                    if (lift_all || (lift_blocks && workspace()(i).bound > 1))
                        v = core::detail::scale_down_64(v);
                }
                const T shrink = factor_for(i);
                constexpr auto top = std::numeric_limits<Calc>::max();
                if (!core::is_finite_value(v)) {
                    // A finite input can overflow in substitution even
                    // when the exact solution fits. Use a finite sentinel
                    // and check the original block before accepting it.
                    if constexpr (check && binary64) {
                        rows(i).value = top;
                        boundary = true;
                        continue;
                    }
                    return false;
                }
                const T limit = top * shrink;
                if (magnitude(v) > limit) {
                    // LU can overshoot the true endpoint. Clamp only
                    // the trial and decide from the original equations.
                    if constexpr (check && (binary64 || !std::same_as<T, Calc>)) {
                        rows(i).value = v < 0 ? -top : top;
                        boundary = true;
                    } else {
                        return false;
                    }
                } else {
                    // Even division by one can flush a restored result.
                    const auto estimate = shrink == 1 ? v : v / shrink;
                    rows(i).value = rounded_value(estimate);
                    if constexpr (std::same_as<Calc, double>) {
                        const T mag = magnitude(rows(i).value);
                        zeros += mag == 0;
                        if (mag != 0)
                            smallest = std::min(smallest, mag);
                        largest = std::max(largest, mag);
                    }
                    if constexpr (std::same_as<Calc, float>) {
                        // Every component can round to zero at once. Such
                        // a column has no nonzero peak to trigger lost.
                        boundary |=
                            estimate != 0 && magnitude(estimate) <= 0x1p-126;
                        const T mag = magnitude(rows(i).value);
                        smallest = std::min(smallest, mag);
                        largest = std::max(largest, mag);
                    }
                }
            }
            if constexpr (check) {
                if constexpr (std::same_as<Calc, float>) {
                    const T cutoff = tail_cutoff(smallest, largest);
                    lost = largest != 0 && smallest <= cutoff;
                    constexpr auto top = std::numeric_limits<Calc>::max();
                    if (lost && proportional_rhs(col))
                        return true;
                    const bool normal = lost && n > cap && !sensitive &&
                                        !tiny && !boundary && smallest > 0 &&
                                        largest < top / 2;
                    if (normal && smallest > float_roundoff * largest) {
                        // A warning from discarded factors must not force
                        // exact elimination of an unrelated normal block.
                        // Keep the original complete-pivot checks when the
                        // inverse alone signals risk, and verify every row.
                        const bool require_exact =
                            growth && smallest <= cutoff_for(1) * largest;
                        if (correct_if_needed(col, require_exact))
                            return !growth || verify(col, factor);
                    }
                    if (normal && !growth) {
                        auto &trial = workspace();
                        if (certify_float_tail(
                                lu, rows, trial,
                                [&](index_t i, index_t j) {
                                    return input(
                                        a(rows(i).source, variable(j)));
                                },
                                [&](index_t i) {
                                    return input(rhs(rows(i).source, col));
                                })) {
                            for (index_t i = 0; i < n; ++i)
                                rows(i).value =
                                    static_cast<double>(trial(i).bound);
                            return true;
                        }
                    }
                    // A uniform RHS can leave tiny noise or cancel a true
                    // component to zero. Skip the zeros only when their
                    // paired pivot rows form a closed homogeneous subsystem.
                    const auto needs_blocks = [&] {
                        if (smallest != 0 || mixed_rhs)
                            return true;
                        // Match the normal-column test above. After complete
                        // pivoting keep the independent inverse warning.
                        const T floor =
                            (growth ? cutoff_for(1) : float_roundoff) * largest;
                        bool needs_correction = false;
                        index_t mixed_zeros{};
                        for (index_t i = 0; i < n; ++i) {
                            const auto v = magnitude(rows(i).value);
                            if (v != 0) {
                                if (v <= floor)
                                    return true;
                                needs_correction |= v <= cutoff;
                                continue;
                            }
                            const auto src = rows(i).source;
                            if (input(rhs(src, col)) != 0)
                                return true;
                            // Recount mixed rows while proving closure. A
                            // spread confined to this homogeneous subsystem
                            // cannot affect the nonzero solution.
                            double lo = limits::max(), hi = 0;
                            for (index_t j = 0; j < n; ++j) {
                                const bool active = rows(j).value != 0;
                                if (!active && mixed_zeros == mixed_rows)
                                    continue;
                                const auto mag =
                                    magnitude(input(a(src, variable(j))));
                                if (mag == 0)
                                    continue;
                                if (active)
                                    return true;
                                lo = std::min(lo, mag);
                                hi = std::max(hi, mag);
                            }
                            mixed_zeros += lo <= float_roundoff * hi;
                        }
                        const bool active_mixed = mixed_zeros != mixed_rows;
                        if ((active_mixed || needs_correction) &&
                            active_components(col, active_mixed,
                                              needs_correction, cutoff))
                            needs_correction = false;
                        else if (active_mixed) {
                            // A mixed block may have a non-representable
                            // solution. Preserve its full retry. Resolve
                            // warnings in independent uniform blocks just
                            // as for a normal column, then verify every
                            // equation without further refinement.
                            if (!growth && n > cap &&
                                (!needs_correction ||
                                 correct_if_needed(col, false)) &&
                                verify(col, factor, false))
                                mixed_only |= 1u << pending;
                            return true;
                        }
                        mixed = false;
                        // Every zero is structural. As for a normal
                        // column, retain verify() after complete pivoting.
                        if (needs_correction) {
                            if (n <= cap || !correct_if_needed(col, false))
                                return true;
                            lost = false;
                        }
                        return false;
                    };
                    // A small row residual need not bound a component
                    // hidden by cancellation, even after refinement. A
                    // sensitive column can also err inwards at max().
                    if (sensitive || tiny || boundary || largest == top ||
                        (largest >= top / 2 && (growth || lost)) ||
                        (lost && needs_blocks())) {
                        return solve_blocks(col);
                    }
                }
                if constexpr (std::same_as<Calc, double>) {
                    // Cancellation in factorization precedes both
                    // substitutions and can therefore evade their tests.
                    lost |= largest != 0 && smallest <= largest * 0x1p-20;
                    if (!lost && zeros && largest != 0)
                        lost = !structural_zeros(
                            n, zeros, [&](auto j) { return rows(j).value; },
                            [&](auto i) { return input(rhs(i, col)); },
                            [&](auto i, auto j) {
                                return input(a(i, variable(j)));
                            });
                }
                if (lost && !sensitive && !tiny && !growth) {
                    lost = !exact_basis_solution(col);
                }
                // Refine from A and b. Recombining rounded LU entries can
                // turn an exact cancellation into a spurious residual.
                // After growth, verify() already performs row-wise refinement.
                // Widened float products retain the full significand of
                // both operands. Ordinary columns need only verification,
                // unless the coefficients or scaled RHS span many orders.
                const bool refine = std::same_as<Calc, double> || mixed;
                if (!boundary &&
                    (sensitive || tiny || (lost && !growth && refine)))
                    refine_sensitive(col);
                if constexpr (binary64) {
                    constexpr auto high = std::numeric_limits<Calc>::max() / 2;
                    if (boundary || largest >= high ||
                        sensitive || tiny || growth || lost) {
                        // Use original unlifted bits and pivot coordinates.
                        const auto value = [&](index_t j) {
                            return core::detail::fp_cast<double>(rows(j).value);
                        };
                        const bool ok = resolve_double_tails(
                            n,
                            [&](index_t i, index_t j) {
                                return core::detail::fp_cast<double>(
                                    matrix(rows(i).source, variable(j)));
                            },
                            [&](index_t i) {
                                return core::detail::fp_cast<double>(
                                    right(rows(i).source, col));
                            },
                            value,
                            [&](index_t i) {
                                return exact_residual(i, col, value);
                            },
                            [&](index_t j, double v) {
                                rows(j).value = core::detail::fp_cast<work_t>(v);
                            });
                        if (!ok)
                            return false;
                    }
                }
            }
            return !(growth || sensitive || wide_rhs || tiny || boundary ||
                     lost) ||
                   verify(col, factor);
        };
        // The inputs alone cannot predict underflow of a product in
        // substitution. Keep the LU precision but extend the exponent
        // range for the entire at-risk column when the platform allows.
        // Apply the same binary headroom in wide storage. Unscaled
        // intermediates above double::max() otherwise bypass the normal
        // rounding of LU updates and can push a finite solution out of range.
        const auto before = pending;
        if (!(can_widen && (down != 1 || small_rhs)
                  ? solve_one(workspace(), static_cast<long double>(down))
                  : solve_one(rows, down))) {
            return false;
        }
        if constexpr (std::same_as<Calc, float>) {
            if (before != pending) {
                if (pending == tile && !flush())
                    return false;
                continue;
            }
        }
        for (index_t i = 0; i < n; ++i)
            store(variable(i), col, rows(i).value);
    }
    if constexpr (std::same_as<Calc, float>)
        return !pending || flush();
    return true;
}

template <core::floating_c Calc, std::size_t RhsRows, core::mdspan_c A,
          core::mdspan_c X>
[[nodiscard]] constexpr bool accurate_solve_columns(const A &a, const X &x,
                                                    const auto &rhs) {
    using work_t = std::conditional_t<std::same_as<Calc, float>, double, Calc>;
    const auto result = try_solve_columns<Calc, work_t, RhsRows>(a, x, rhs);
    if (!result.has_value()) {
        if constexpr (wider_solve_v<Calc>)
            return *try_solve_columns<Calc, long double, RhsRows>(a, x, rhs);
        else if constexpr (std::same_as<Calc, double>) {
            // Do not lift unrelated rows: their normal entries could
            // already be close to max(). This mask exists only on retry.
            using index_t = typename A::index_type;
            using col_t = typename X::index_type;
            const col_t count = X::rank() == 1 ? col_t{1} : x.extent(1);
            auto lift = core::make_tensor<std::uint8_t>(
                core::extents<index_t, core::dyn>{a.extent(0)});
            const auto tiny = [](auto v) {
                return core::detail::subnormal(core::detail::fp_cast<Calc>(v));
            };
            for (index_t i = 0; i < a.extent(0); ++i) {
                bool shift = false;
                for (index_t j = 0; j < a.extent(0) && !shift; ++j)
                    shift = tiny(a(i, j));
                for (col_t j = 0; j < count && !shift; ++j)
                    shift = tiny(rhs(i, j));
                lift(i) = shift;
            }
            return try_solve_columns<Calc, work_t, RhsRows>(a, x, rhs,
                                                            lift.data())
                .value_or(false);
        }
    }
    return *result;
}

// Recognize independent equations before factoring or allocating scratch.
// Test stored bits so DAZ never hides an off-diagonal. A nonzero input
// that rounds to zero in the calculation dtype can take the general path.
constexpr bool diagonal_matrix(const auto &a) {
    using I = typename std::remove_cvref_t<decltype(a)>::index_type;
    for (I i = 0; i < a.extent(0); ++i)
        for (I j = 0; j < a.extent(1); ++j)
            if (i != j && core::detail::truth(a(i, j)))
                return false;
    return true;
}

// Solve adjacent right-hand sides together in a small fixed working
// set. The inner dimension can be vectorized independently of pivots.
// A conservative screen may decline a panel. The ordinary column pass
// then reuses the same LU and provides structural-zero and retry checks.
template <class Calc, std::size_t N, std::size_t K>
bool solve_panel(const auto &lu, const auto &rows, const auto &rhs,
                 const auto &input, const auto &a, const auto &x,
                 double cutoff) {
    constexpr double limit = 0x1p256;
    constexpr double epsilon = std::numeric_limits<Calc>::epsilon();
    using lane = std::array<double, K>;
    std::array<lane, N> values{};
    lane biggest{}, smallest{};
    smallest.fill(std::numeric_limits<double>::max());
    bool risk = false;
    for (std::size_t i = 0; i < N; ++i) {
        const auto &r = rows(i);
        for (std::size_t k = 0; k < K; ++k) {
            const double b = input(rhs(r.source, k));
            if (!core::is_finite_value(b) || core::detail::subnormal(b) ||
                (r.scale > 1 && std::abs(b) > limit / r.scale))
                return false;
            const double v = b * r.scale;
            values[i][k] = v;
            if (b != 0) {
                biggest[k] = std::max(biggest[k], std::abs(v));
                smallest[k] = std::min(smallest[k], std::abs(v));
            }
        }
    }
    for (std::size_t k = 0; k < K; ++k)
        if (biggest[k] > limit || smallest[k] < 1 / limit ||
            smallest[k] <= epsilon / 2 * biggest[k])
            return false;
    const auto update = [&](std::size_t i, std::size_t first, std::size_t end) {
        auto &v = values[i];
        lane peak{};
        for (std::size_t k = 0; k < K; ++k)
            peak[k] = std::abs(v[k]);
        for (std::size_t j = first; j < end; ++j) {
            const double factor = lu(i, j);
            for (std::size_t k = 0; k < K; ++k) {
                v[k] -= factor * values[j][k];
                risk |= v[k] == 0 && factor != 0 && values[j][k] != 0;
                peak[k] = std::max(peak[k], std::abs(v[k]));
            }
        }
        for (std::size_t k = 0; k < K; ++k)
            risk |= std::abs(v[k]) <= 0x1p-26 * peak[k] && peak[k] != 0;
    };
    for (std::size_t i = 0; i < N; ++i)
        update(i, 0, i);
    biggest.fill(0);
    smallest.fill(std::numeric_limits<double>::max());
    for (std::size_t i = N; i-- > 0;) {
        update(i, i + 1, N);
        for (std::size_t k = 0; k < K; ++k) {
            const double v = values[i][k] / lu(i, i);
            risk |= !core::is_finite_value(v);
            biggest[k] = std::max(biggest[k], std::abs(v));
            smallest[k] = std::min(smallest[k], std::abs(v));
            values[i][k] = v;
        }
    }
    using Limits = std::numeric_limits<Calc>;
    for (std::size_t k = 0; k < K; ++k)
        if (risk || biggest[k] >= Limits::max() || biggest[k] > limit * limit ||
            smallest[k] <
                std::max<double>(Limits::min(), 1 / (limit * limit)) ||
            smallest[k] <= cutoff * biggest[k])
            return false;
    // Leave ample margin for both accumulation error and narrowing
    // a normal result to float at the destination.
    for (std::size_t i = 0; i < N; ++i) {
        const auto &r = rows(i);
        lane error{}, scale{};
        for (std::size_t k = 0; k < K; ++k) {
            error[k] = input(rhs(r.source, k)) * r.scale;
            scale[k] = std::abs(error[k]);
        }
        for (std::size_t j = 0; j < N; ++j) {
            const double factor = input(a(r.source, j)) * r.scale;
            for (std::size_t k = 0; k < K; ++k) {
                const double term = factor * values[j][k];
                error[k] -= term;
                scale[k] += std::abs(term);
            }
        }
        for (std::size_t k = 0; k < K; ++k)
            risk |= std::abs(error[k]) > 2 * N * epsilon * scale[k];
    }
    if (risk)
        return false;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t k = 0; k < K; ++k)
            x(i, k) = static_cast<Calc>(values[i][k]);
    return true;
}

// FAST and the common BALANCED path share a pivoted LU and substitution.
// The working range keeps residual products normal even under FTZ. A failed
// screen is final for FAST. BALANCED retries with the adaptive solver.
template <core::floating_c Calc, std::size_t RhsRows, bool Balanced,
          core::mdspan_c A, core::mdspan_c X>
[[nodiscard]] constexpr bool bounded_solve_columns(const A &a, const X &x,
                                                   const auto &rhs) {
    using Work =
        std::conditional_t<Balanced && std::same_as<Calc, float>, double, Calc>;
    using Check = std::conditional_t<Balanced && std::same_as<Calc, double>,
                                     long double, Work>;
    using I = typename A::index_type;
    using J = typename X::index_type;
    struct Row {
        I source;
        Work scale, weight, value, estimate;
    };
    const auto shape = solve_workspace_extents<Work, RhsRows>(a, x);
    const I n = shape.extent(0);
    if (!n)
        return true;
    const J count = X::rank() == 1 ? J{1} : x.extent(1);
    const auto store = [&](I i, J col, Work v) {
        const auto result = core::detail::fp_cast<typename X::value_type>(v);
        if constexpr (X::rank() == 1)
            x(i) = result;
        else
            x(i, col) = result;
    };

    // Reserve at most a quarter of the exponent range for each coefficient
    // and RHS, and half for a solution. A residual term times epsilon stays
    // normal. Work in row units to allow large common equation scales.
    constexpr Work limit = std::same_as<Work, float> ? 0x1p32 : 0x1p256;
    const auto input = [](auto value) {
        if constexpr (std::same_as<Calc, float> && Balanced &&
                      std::same_as<decltype(value), double>)
            return widen_float_result(rounded_float(store_float_result(value)));
        else
            return core::detail::fp_cast<Work>(
                core::detail::fp_cast<Calc>(value));
    };
    using Limits = std::numeric_limits<Work>;
    if constexpr (Balanced) {
        if (diagonal_matrix(a)) {
            // The only arithmetic is one division, so each operand can
            // span nearly half the exponent range. Leave binary64
            // subnormal rounding to the adaptive diagonal kernel.
            constexpr Work edge = 0x1p480;
            for (I i = 0; i < n; ++i) {
                const Work d = input(a(i, i));
                if (!core::is_finite_value(d) || magnitude(d) < 1 / edge ||
                    magnitude(d) > edge)
                    return false;
                for (J col = 0; col < count; ++col) {
                    const Work b = input(rhs(i, col));
                    if (!core::is_finite_value(b) || magnitude(b) > edge ||
                        (core::detail::truth(b) && magnitude(b) < 1 / edge))
                        return false;
                    const Work v = b / d;
                    if constexpr (std::same_as<Calc, float>) {
                        if (magnitude(v) >= std::numeric_limits<Calc>::max())
                            return false;
                    }
                    store(i, col, input(v));
                }
            }
            return true;
        }
    }
    auto lu = core::make_tensor<Work>(shape);
    auto rows = core::make_tensor<Row>(core::slice_extents_from_left<1>(shape));
    Work norm{};
    [[maybe_unused]] bool mixed_scales = false;
    [[maybe_unused]] bool dense = true;
    for (I i = 0; i < n; ++i) {
        Work peak{}, least = Limits::max();
        for (I j = 0; j < n; ++j) {
            const Work v = input(a(i, j));
            if (!core::is_finite_value(v) || core::detail::subnormal(v))
                return false;
            lu(i, j) = v;
            peak = std::max(peak, magnitude(v));
            dense &= v != 0;
            if (v != 0)
                least = std::min(least, magnitude(v));
        }
        if (peak < Limits::min())
            return false;
        // Use an exact binary scale where available. Clamp at the top
        // binade to keep its reciprocal normal even with FTZ enabled.
        using Scale =
            std::conditional_t<std::same_as<Work, float>, double, Work>;
        const Work divisor = static_cast<Work>(row_scale(Scale(peak)));
        const Work scale = 1 / std::min(divisor, Work{1} / Limits::min());
        if (least * scale < 1 / limit)
            return false;
        if constexpr (Balanced) {
            // Retain the original equations for highly disparate coefficients.
            if (least <= peak * (std::numeric_limits<Calc>::epsilon() / 2))
                return false;
        } else if constexpr (std::same_as<Calc, double>) {
            // Two small factors can create an entire component below
            // roundoff in an otherwise ordinary equation.
            mixed_scales |= least <= peak * 0x1p-20;
        }
        rows(i) = {i, scale, 1, 0, 0};
        Work sum{};
        for (I j = 0; j < n; ++j) {
            lu(i, j) *= scale;
            sum += magnitude(lu(i, j));
        }
        norm = std::max(norm, sum);
    }
    const auto score = [&](I i, I j) { return magnitude(lu(i, j)); };
    factor_lu(lu, rows, score);
    // Screen in work precision. A zero RHS does not establish full rank.
    const Work threshold = n * std::numeric_limits<Work>::epsilon() * norm;
    for (I i = 0; i < n; ++i) {
        const auto d = score(i, i);
        if (!core::is_finite_value(d) || (d < 1 && d * d <= threshold))
            return false;
    }
    // A small residual can hide large component error. Track growth and
    // both triangular amplification estimates before narrowing to float.
    constexpr bool narrow = Balanced && std::same_as<Calc, float>;
    Work growth = 1, inverse{};
    if (excessive_growth<Balanced>(lu, rows, Work{4}, threshold, growth) ||
        needs_rank_check<narrow>(lu, rows, threshold, growth, inverse))
        return false;

    constexpr Work roundoff = std::numeric_limits<Calc>::epsilon() / 2;
    const Check tolerance = (Balanced ? 8 : 32) * Check(n) * roundoff;
    // U may already contain a rounded cancellation before either
    // substitution. In double, guard against losing more than 20
    // significand bits in a component, allowing for amplification.
    const Work cutoff = narrow
                            ? std::max(roundoff, Limits::epsilon() / roundoff *
                                                     inverse * growth)
                            : 0x1p-20 * std::max(Work{1}, inverse * growth);
#if !defined(__OPTIMIZE_SIZE__)
    if constexpr (Balanced && X::rank() == 2 && std::same_as<Work, double> &&
                  std::same_as<typename X::value_type, Calc>) {
        constexpr auto N = solve_order_v<RhsRows, A, X>;
        constexpr auto K = X::static_extent(1);
        // Bound scratch including temporary lanes. Sparse systems
        // often need the column pass to certify structural zeros.
        if constexpr (N >= 2 && N <= 16 && K >= 2 && K <= 16 &&
                      (N + 4) * K <= 2048 / sizeof(Work)) {
            if (dense &&
                solve_panel<Calc, N, K>(lu, rows, rhs, input, a, x, cutoff))
                return true;
        }
    }
#endif
    for (J col = 0; col < count; ++col) {
        Work biggest{}, smallest = Limits::max();
        for (I i = 0; i < n; ++i) {
            auto &r = rows(i);
            const Work b = input(rhs(r.source, col));
            if (!core::is_finite_value(b) || core::detail::subnormal(b) ||
                (r.scale > 1 && magnitude(b) > limit / r.scale))
                return false;
            r.value = b * r.scale;
            if (magnitude(r.value) > limit ||
                (b != 0 && magnitude(r.value) < 1 / limit))
                return false;
            if constexpr (Balanced) {
                if (b != 0) {
                    smallest = std::min(smallest, magnitude(r.value));
                    biggest = std::max(biggest, magnitude(r.value));
                }
            }
        }
        // An RHS term smaller than roundoff in a neighbouring equation
        // can be the entire solution after elimination. Keep these columns
        // and cancellations in either triangular solve on the adaptive path.
        if (Balanced && smallest <= roundoff * biggest)
            return false;
        if (substitute<false, Balanced>(lu, rows)) {
            // A column of A as RHS has an exact basis solution. Verify
            // every equation before dropping elimination noise.
            I k = 0;
            for (I i = 1; i < n; ++i)
                if (magnitude(rows(i).value) > magnitude(rows(k).value))
                    k = i;
            const Work sign = rows(k).value < 0 ? -1 : 1;
            for (I i = 0; i < n; ++i)
                if (input(rhs(i, col)) != sign * input(a(i, k)))
                    return false;
            for (I i = 0; i < n; ++i)
                store(i, col, i == k ? sign : Work{0});
            continue;
        }
        // Check the rounded result in the original equations. Reuse the RHS
        // workspace for at most one correction, still in pivot order.
        for (int pass = 0;; ++pass) {
            Work low = Limits::max(), high{};
            I zeros = 0;
            for (I i = 0; i < n; ++i) {
                auto &r = rows(i);
                const Work v = pass ? r.estimate + r.value : r.value;
                // An apparent endpoint may mask an out-of-range solution.
                // A disappearing component can be hidden in a row residual.
                // Leave subnormal rounding to the adaptive path.
                constexpr Work bound = limit * limit;
                if (!core::is_finite_value(v) ||
                    magnitude(v) >= std::numeric_limits<Calc>::max() ||
                    magnitude(v) > bound ||
                    (core::detail::truth(v) && magnitude(v) < 1 / bound))
                    return false;
                if constexpr (Balanced || std::same_as<Calc, double>) {
                    zeros += v == 0;
                    if (v != 0)
                        low = std::min(low, magnitude(v));
                    high = std::max(high, magnitude(v));
                }
                r.estimate = input(v);
            }
            if constexpr (Balanced) {
                if ((high == 0 && biggest != 0) ||
                    (high != 0 && (low <= high * cutoff ||
                                   low < std::numeric_limits<Calc>::min())))
                    return false;
            } else if constexpr (std::same_as<Calc, double>) {
                // FAST cannot refine a binary64 component hidden in the
                // rounding error of its neighbours. Decline the column.
                if (mixed_scales && low <= 0x1p-26 * high)
                    return false;
            }
            if ((Balanced || mixed_scales) && zeros && high != 0 &&
                !structural_zeros(
                    n, zeros, [&](I j) { return rows(j).estimate; },
                    [&](I i) { return input(rhs(i, col)); },
                    [&](I i, I j) { return input(a(i, j)); }))
                return false;
            const auto residual = [&]<typename T, bool Screen = false>() {
                bool ok = true;
                for (I i = 0; i < n; ++i) {
                    auto &r = rows(i);
                    T error = input(rhs(r.source, col)) * r.scale;
                    T scale = magnitude(error);
                    for (I j = 0; j < n; ++j) {
                        const Work coeff = input(a(r.source, j)) * r.scale;
                        const T term = T(coeff) * rows(j).estimate;
                        error -= term;
                        scale += magnitude(term);
                    }
                    constexpr int divisor = Screen ? 2 : 1;
                    ok &= magnitude(error) <= T(tolerance / divisor) * scale;
                    if constexpr (Balanced && !Screen)
                        r.value = static_cast<Work>(error);
                }
                return ok;
            };
            if constexpr (Balanced && std::same_as<Calc, double> &&
                          std::numeric_limits<Check>::digits > Limits::digits) {
                // Each scaled term is normal or zero. Reserve half of the
                // 4*n*epsilon budget for n additions and one product on
                // the longest path. Only an uncertain column needs the
                // extended residual and an optional correction.
                if (!pass && residual.template operator()<Work, true>())
                    break;
            }
            if (residual.template operator()<Check>())
                break;
            if (!Balanced || pass) {
                if constexpr (std::same_as<Calc, float>) {
                    // A homogeneous row can reveal rounding noise in
                    // coordinates that are exactly zero. Certify a proposed
                    // one-column solution in O(n) before clearing any noise.
                    // Each product of two binary32 values is exact in double.
                    I k = 0;
                    for (I j = 1; j < n; ++j)
                        if (magnitude(rows(j).estimate) >
                            magnitude(rows(k).estimate))
                            k = j;
                    const double value = rows(k).estimate;
                    for (I i = 0; i < n; ++i)
                        if (value * input(a(i, k)) != input(rhs(i, col)))
                            return false;
                    for (I j = 0; j < n; ++j)
                        if (j != k)
                            rows(j).estimate = 0;
                    break;
                }
                return false;
            }
            substitute(lu, rows);
        }
        for (I i = 0; i < n; ++i)
            store(i, col, rows(i).estimate);
    }
    return true;
}

template <core::floating_c Calc, std::size_t RhsRows,
          core::Accuracy Accuracy = core::Policy<>::accuracy, core::mdspan_c A,
          core::mdspan_c X>
[[nodiscard]] constexpr bool solve_columns(const A &a, const X &x,
                                           const auto &rhs) {
    if constexpr (Accuracy == core::Accuracy::FAST) {
        return bounded_solve_columns<Calc, RhsRows, false>(a, x, rhs);
    } else {
        if constexpr (Accuracy == core::Accuracy::BALANCED &&
                      core::detail::direct_view<X>) {
            // Reuse the adaptive diagonal kernel for a singleton. During
            // constant evaluation avoid paying for two factorizations.
            // Multi-RHS retries can replace earlier columns. Alias staging
            // has already protected all input values, and only direct,
            // nonvolatile output permits replacing a provisional result.
            if (!std::is_constant_evaluated() && a.extent(0) > 1 &&
                bounded_solve_columns<Calc, RhsRows, true>(a, x, rhs))
                return true;
        }
        return accurate_solve_columns<Calc, RhsRows>(a, x, rhs);
    }
}

} // namespace mdtensor::linalg::detail
//END_FILE_INCLUDE: mdtensor/linalg/detail/solve.hpp

namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr bool inv_ufunc_native(auto &&in, auto &&out) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    // Generate the identity on demand. Its order also equals the output
    // column count, which can be the only statically known dimension.
    return detail::solve_columns<calc_t, decltype(out_mds)::static_extent(1),
                                 accuracy>(
        in_mds, out_mds,
        [](std::size_t i, std::size_t col) { return i == col; });
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto inv(P, auto &&in,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    constexpr auto policy = core::alias_mode_v<out_t>;
    const auto run = [&](const auto &matrix) {
        core::batch<P::backend, policy>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::inv_ufunc_native<calc_t, P::accuracy>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, matrix, out_md,
            core::detail::scratch_output{valid});
    };

    // Reuse the same values for pivots, residuals and precision retries.
    // AUTO and ALWAYS_COPY already stage non-direct inputs. A broadcast
    // with no systems must not read even a singleton operand.
    if (!core::to_mdspan(valid).empty()) {
        if constexpr (policy == core::AliasMode::NO_ALIAS)
            core::detail::with_stable_input(in_mds, run);
        else
            run(in_mds);
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto inv(auto &&in, out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    return mdtensor::linalg::inv<dtype>(exec::default_policy,
                                        std::forward<decltype(in)>(in),
                                        std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/inv.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/lu.hpp
/**
 * @file
 * @brief LU decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <limits>
#include <stdexcept>
#include <tuple>



namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void lu_p_indices_ufunc(auto &&in, auto &&p_indices, auto &&l,
                                  auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_indices_mds =
        core::to_output_mdspan(std::forward<decltype(p_indices)>(p_indices));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using p_indices_mds_t = decltype(p_indices_mds);

    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    assert(p_indices_mds.extent(0) == m);
    assert(l_mds.extent(0) == m);
    assert(l_mds.extent(1) == k);
    assert(u_mds.extent(0) == k);
    assert(u_mds.extent(1) == n);

    // initialize
    auto in_copy = mdtensor::copy<calc_t>(in_mds);
    auto row_order = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});
    for (index_t i = 0; i < m; i++) {
        row_order(i) = i;
    }

    detail::factor_lu(in_copy, row_order);

    // Generate P
    for (index_t i = 0; i < m; i++) {
        p_indices_mds(row_order(i)) =
            static_cast<typename p_indices_mds_t::value_type>(i);
    }

    // Generate L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            if (i > j) {
                using out_t = typename decltype(l_mds)::value_type;
                l_mds(i, j) = core::detail::fp_cast<out_t>(in_copy(i, j));

            } else if (i == j) {
                l_mds(i, j) = 1;

            } else {
                l_mds(i, j) = 0;
            }
        }
    }

    // Generate U
    for (index_t i = 0; i < k; i++) {
        for (index_t j = 0; j < n; j++) {
            if (i <= j) {
                using out_t = typename decltype(u_mds)::value_type;
                u_mds(i, j) = core::detail::fp_cast<out_t>(in_copy(i, j));

            } else {
                u_mds(i, j) = 0;
            }
        }
    }
}

template <core::floating_c calc_t>
constexpr void lu_full_ufunc(auto &&in, auto &&p, auto &&l, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto p_mds = core::to_output_mdspan(std::forward<decltype(p)>(p));
    const auto l_mds = core::to_output_mdspan(std::forward<decltype(l)>(l));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);

    const index_t m = in_mds.extent(0);

    auto p_indices = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});

    ufunc::lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l_mds, u_mds);

    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < m; j++) {
            p_mds(i, j) = (j == p_indices(i) ? 1 : 0);
        }
    }
}

template <core::floating_c calc_t>
constexpr void lu_permute_l_ufunc(auto &&in, auto &&pl, auto &&u) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto pl_mds = core::to_output_mdspan(std::forward<decltype(pl)>(pl));
    const auto u_mds = core::to_output_mdspan(std::forward<decltype(u)>(u));

    using in_mds_t = decltype(in_mds);
    using pl_mds_t = decltype(pl_mds);

    using index_t = typename in_mds_t::index_type;
    using value_t = typename pl_mds_t::value_type;

    constexpr std::size_t m_s = in_mds_t::static_extent(0);
    constexpr std::size_t n_s = in_mds_t::static_extent(1);
    constexpr std::size_t k_s = [] {
        if constexpr (m_s == dyn || n_s == dyn) {
            return dyn;

        } else {
            return m_s < n_s ? m_s : n_s;
        }
    }();

    const index_t m = in_mds.extent(0);
    const index_t n = in_mds.extent(1);
    const index_t k = m < n ? m : n;

    auto p_indices = mdtensor::empty<index_t>(core::extents<index_t, m_s>{m});
    auto l = mdtensor::empty<value_t>(core::extents<index_t, m_s, k_s>{m, k});

    ufunc::lu_p_indices_ufunc<calc_t>(in_mds, p_indices, l, u_mds);

    // Apply the permutation to L
    for (index_t i = 0; i < m; i++) {
        for (index_t j = 0; j < k; j++) {
            pl_mds(i, j) = l(p_indices(i), j);
        }
    }
}

} // namespace ufunc

namespace detail {

template <class View> struct lu_sizes {
    static constexpr auto m = View::static_extent(View::rank() - 2);
    static constexpr auto n = View::static_extent(View::rank() - 1);
    static constexpr auto k = m == dyn || n == dyn ? dyn : std::min(m, n);
};

template <class... Out> [[nodiscard]] consteval bool lu_tags_compatible() {
    constexpr auto has = [](core::AliasMode mode) {
        return (
            (core::alias_output_c<Out> && core::alias_mode_v<Out> == mode) ||
            ...);
    };
    return !(has(core::AliasMode::NO_ALIAS) &&
             has(core::AliasMode::ALWAYS_COPY));
}

template <class Tuple, std::size_t I>
using lu_element_t = decltype(std::get<I>(std::declval<Tuple>()));

// A dynamic input dimension can be fixed by any supplied factor. Unify
// those dimensions across the tuple before checking k = min(m, n).
template <class Out> constexpr std::size_t lu_axis(std::size_t axis) {
    if constexpr (core::nullopt_t_c<Out>)
        return core::dyn;
    else
        return core::output_view_t<Out>::static_extent(axis);
}

template <class View, bool Indices, class P, class L, class U>
[[nodiscard]] consteval bool lu_factors_match() {
    const auto match = [](std::size_t &known, std::size_t axis) {
        if (known == core::dyn)
            known = axis;
        return axis == core::dyn || known == axis;
    };
    constexpr auto row = View::rank() - 2;
    for (std::size_t i = 0; i < row; ++i) {
        auto dim = View::static_extent(i);
        if (!match(dim, lu_axis<P>(i)) || !match(dim, lu_axis<L>(i)) ||
            !match(dim, lu_axis<U>(i)))
            return false;
    }
    auto m = lu_sizes<View>::m;
    auto n = lu_sizes<View>::n;
    auto k = lu_axis<L>(row + 1);
    if (!match(m, lu_axis<P>(row)) ||
        (!Indices && !match(m, lu_axis<P>(row + 1))) ||
        !match(m, lu_axis<L>(row)) || !match(n, lu_axis<U>(row + 1)) ||
        !match(k, lu_axis<U>(row)))
        return false;
    if (k != core::dyn &&
        (k > m || k > n ||
         (m != core::dyn && n != core::dyn && k != std::min(m, n))))
        return false;
    return lu_tags_compatible<P, L, U>();
}

// Inspect each element in its original value category. A temporary tuple
// of references or tagged views is valid, a tuple of temporary owners is not.
template <bool Permute, bool Indices, class D, class View, class Tuple>
[[nodiscard]] consteval bool lu_outputs_match() {
    using tuple_t = std::remove_cvref_t<Tuple>;
    if constexpr (core::nullopt_t_c<Tuple>) {
        return true;
    } else if constexpr (!requires { std::tuple_size<tuple_t>::value; }) {
        return false;
    } else if constexpr (std::tuple_size_v<tuple_t> != (Permute ? 2 : 3)) {
        return false;
    } else if constexpr (!requires { std::get<0>(std::declval<Tuple>()); }) {
        return false;
    } else {
        using calc_t = factorization_type_t<D, View>;
        using sizes = lu_sizes<View>;
        using index_t = typename View::index_type;
        using batch =
            core::slice_extents_from_left_t<View::rank() - 2,
                                            typename View::extents_type>;
        using l = core::extents<index_t, sizes::m, sizes::k>;
        using u = core::extents<index_t, sizes::k, sizes::n>;
        using L = lu_element_t<Tuple, Permute ? 0 : 1>;
        using U = lu_element_t<Tuple, Permute ? 1 : 2>;
        using lower = decltype(core::compose_extents(batch{}, l{}));
        using upper = decltype(core::compose_extents(batch{}, u{}));
        if constexpr (!factor_output_c<L, calc_t, lower> ||
                      !factor_output_c<U, calc_t, upper>) {
            return false;
        } else if constexpr (Permute) {
            return lu_factors_match<View, false, std::nullopt_t, L, U>();
        } else {
            using P = lu_element_t<Tuple, 0>;
            using p =
                std::conditional_t<Indices, core::extents<index_t, sizes::m>,
                                   core::extents<index_t, sizes::m, sizes::m>>;
            using shape = decltype(core::compose_extents(batch{}, p{}));
            if constexpr (!factor_output_c<P, bool, shape>) {
                return false;
            } else {
                if constexpr (Indices && !core::nullopt_t_c<P>) {
                    using value_t = typename core::output_view_t<P>::value_type;
                    if constexpr (core::bool_c<value_t>)
                        return false;
                }
                return lu_factors_match<View, Indices, P, L, U>();
            }
        }
    }
}

template <bool Permute, bool Indices, class D, class In, class Tuple>
concept lu_call_c =
    !(Permute && Indices) && core::ufunc_dtype_c<D> && factor_input_c<In> &&
    core::arithmetic_md_c<decltype(core::to_mdspan(std::declval<In>()))> &&
    (decltype(core::to_mdspan(std::declval<In>()))::rank() >= 2) &&
    lu_outputs_match<Permute, Indices, D,
                     decltype(core::to_mdspan(std::declval<In>())), Tuple>();

// Preserve the value category of each output so a temporary tuple of
// owning tensors cannot leave dangling views in the result.
template <typename T> [[nodiscard]] constexpr auto lu_output(T &&out) {
    if constexpr (core::nullopt_t_c<T>) {
        return std::nullopt;

    } else {
        return core::to_output_mdspan(core::forward_output<T>(out));
    }
}

// Row numbers are independent of the scalar type used for L and U.
// Retain caller-supplied numeric buffers if every row index fits exactly.
template <typename index_t>
[[nodiscard]] constexpr auto lu_indices(auto &out, const auto &exts,
                                        index_t m) {
    if constexpr (core::nullopt_t_c<decltype(out)>) {
        return core::make_tensor<index_t>(exts);
    } else {
        using value_t = typename std::remove_cvref_t<decltype(out)>::value_type;
        static_assert(!core::bool_c<value_t>,
                      "LU permutation indices require a numeric buffer.");
        using limits = std::numeric_limits<value_t>;
        if constexpr (limits::digits < std::numeric_limits<index_t>::digits) {
            constexpr auto last = [] {
                if constexpr (limits::is_integer) {
                    return static_cast<index_t>(limits::max());
                } else {
                    return index_t{1} << limits::digits;
                }
            }();
            if (m > 0 && m - 1 > last) {
                throw std::invalid_argument(
                    "LU permutation index out of range.");
            }
        }
        return core::resolve_output<value_t>(out, exts);
    }
}

// Resolve P independently of the numerical factors. A permutation matrix
// only stores zeros and ones, while an index vector must hold every row.
template <typename calc_t, core::extents_c p_exts_t>
[[nodiscard]] constexpr auto lu_factors(const auto &outputs, const auto &batch,
                                        const p_exts_t &p, const auto &l,
                                        const auto &u) {
    auto [p_out, l_out, u_out] = [&] {
        if constexpr (core::nullopt_t_c<decltype(outputs)>) {
            return std::tuple{std::nullopt, std::nullopt, std::nullopt};
        } else {
            return outputs;
        }
    }();

    auto perm = [&](auto &dst) {
        const auto exts = core::compose_extents(batch, p);
        if constexpr (p_exts_t::rank() == 1) {
            return lu_indices(dst, exts, p.extent(0));
        } else if constexpr (core::nullopt_t_c<decltype(dst)>) {
            return core::make_tensor<calc_t>(exts);
        } else {
            return core::resolve_output<bool>(dst, exts);
        }
    }(p_out);

    return std::tuple{
        std::move(perm),
        core::resolve_output<calc_t>(l_out, core::compose_extents(batch, l)),
        core::resolve_output<calc_t>(u_out, core::compose_extents(batch, u))};
}

// Snapshot the source for any always_copy request. Skip overlap checks
// only when every supplied destination promises to be disjoint. A fresh
// slot has no prior storage and contributes NO_ALIAS to this decision.
template <class Input> [[nodiscard]] constexpr auto lu_outputs(auto &&outputs) {
    if constexpr (core::nullopt_t_c<decltype(outputs)>) {
        constexpr auto policy = core::alias_mode_v<std::nullopt_t>;
        return std::pair{std::integral_constant<core::AliasMode, policy>{},
                         std::nullopt};

    } else {
        return std::apply(
            []<typename... Out>(Out &&...out) {
                // A disjoint destination cannot waive checked input
                // conversions. Finish those before any batch writes.
                using enum core::AliasMode;
                constexpr auto mode = [] {
                    if constexpr (((core::alias_mode_v<Out> == NO_ALIAS) &&
                                   ...))
                        return NO_ALIAS;
                    else if constexpr (((core::alias_mode_v<Out> ==
                                         ALWAYS_COPY) ||
                                        ...))
                        return ALWAYS_COPY;
                    else
                        return AUTO;
                }();
                constexpr auto policy =
                    core::detail::checked_input_policy<mode, false, Input>;
                return std::pair{
                    std::integral_constant<core::AliasMode, policy>{},
                    std::tuple{lu_output(std::forward<Out>(out))...}};
            },
            std::forward<decltype(outputs)>(outputs));
    }
}

} // namespace detail

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(P, auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, true, dtype, decltype(in), out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [p_indices_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s>{m}, core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<P::backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_p_indices_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds,
        p_indices_md, l_md, u_md);

    return std::tuple{std::move(p_indices_md), std::move(l_md),
                      std::move(u_md)};
}

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_p_indices(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, true, dtype, decltype(in), out_tuple_t>
{
    return mdtensor::linalg::lu_p_indices<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(P, auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, false, dtype, decltype(in), out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [p_md, l_md, u_md] = detail::lu_factors<calc_t>(
        outputs, core::slice_extents_from_left<rank - 2>(in_mds.extents()),
        core::extents<index_t, m_s, m_s>{m, m},
        core::extents<index_t, m_s, k_s>{m, k},
        core::extents<index_t, k_s, n_s>{k, n});

    core::batch<P::backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_full_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2, 2>{},
        std::integer_sequence<bool, true, false, false, false>{}, in_mds, p_md,
        l_md, u_md);

    return std::tuple{std::move(p_md), std::move(l_md), std::move(u_md)};
}

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_full(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<false, false, dtype, decltype(in), out_tuple_t>
{
    return mdtensor::linalg::lu_full<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <typename dtype = void, core::policy_c P,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(P, auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<true, false, dtype, decltype(in), out_tuple_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using in_mds_t = decltype(in_mds);
    using index_t = typename in_mds_t::index_type;

    constexpr std::size_t rank = in_mds_t::rank();

    constexpr auto m_s = detail::lu_sizes<in_mds_t>::m;
    constexpr auto n_s = detail::lu_sizes<in_mds_t>::n;
    constexpr auto k_s = detail::lu_sizes<in_mds_t>::k;

    const index_t m = in_mds.extent(rank - 2);
    const index_t n = in_mds.extent(rank - 1);
    const index_t k = m < n ? m : n;

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto [policy, outputs] =
        detail::lu_outputs<in_mds_t>(std::forward<out_tuple_t>(out_tuple));
    auto [pl_md, u_md] = core::resolve_broadcasted_outputs<calc_t>(
        outputs, std::index_sequence<2>{},
        std::tuple{core::extents<index_t, m_s, k_s>{m, k},
                   core::extents<index_t, k_s, n_s>{k, n}},
        in_mds);

    core::batch<P::backend, decltype(policy)::value>(
        [](auto &&...elems) {
            ufunc::lu_permute_l_ufunc<calc_t>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 2, 2>{},
        std::integer_sequence<bool, true, false, false>{}, in_mds, pl_md, u_md);

    return std::tuple{std::move(pl_md), std::move(u_md)};
}

template <typename dtype = void, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu_permute_l(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<true, false, dtype, decltype(in), out_tuple_t>
{
    return mdtensor::linalg::lu_permute_l<dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          core::policy_c P, typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(P exec, auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<permute_l, p_indices, dtype, decltype(in),
                               out_tuple_t>
{
    if constexpr (permute_l) {
        return mdtensor::linalg::lu_permute_l<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else if constexpr (p_indices) {
        return mdtensor::linalg::lu_p_indices<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));

    } else {
        return mdtensor::linalg::lu_full<dtype>(
            exec, std::forward<decltype(in)>(in),
            std::forward<decltype(out_tuple)>(out_tuple));
    }
}

template <bool permute_l = false, bool p_indices = false, typename dtype = void,
          typename out_tuple_t = std::nullopt_t>
[[nodiscard]] constexpr auto
lu(auto &&in, out_tuple_t &&out_tuple = out_tuple_t{std::nullopt})
    requires detail::lu_call_c<permute_l, p_indices, dtype, decltype(in),
                               out_tuple_t>
{
    return mdtensor::linalg::lu<permute_l, p_indices, dtype>(
        exec::default_policy, std::forward<decltype(in)>(in),
        std::forward<out_tuple_t>(out_tuple));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/lu.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/matmul.hpp
/**
 * @file
 * @brief Matrix-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstddef>
#include <limits>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/core/ufunc/parallel_rows.hpp
/**
 * @file
 * @brief Select independent batch axes for built-in row kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cstddef>


#ifdef MDTENSOR_USE_OPENMP

namespace mdtensor::core::detail {

// Use only as many independent axes as needed to fill this team. All
// dimensions are from a validated nonempty shape, so every prefix fits.
// For fixed shapes the possible prefix sizes are compile-time constants.
template <std::size_t Axes>
[[nodiscard]] constexpr std::size_t split_count(const auto &shape,
                                                std::size_t workers) {
    std::size_t tasks = shape.extent(0);
    for (std::size_t i = 1; i < Axes && tasks < workers; ++i) {
        tasks *= shape.extent(i);
    }
    return tasks;
}

// Decode the worker's contiguous interval once per short prefix, not once
// per row. Slice every staged view at the same coordinate, including seeds,
// broadcast masks and strided outputs. Leave the suffix to its native loop.
template <std::size_t Axes>
inline void split_range(std::size_t tasks, std::size_t begin, std::size_t end,
                        const auto &run, const auto &first,
                        const auto &...rest) {
    if constexpr (Axes > 1) {
        const std::size_t outer = first.extent(0);
        if (tasks > outer) {
            const auto width = tasks / outer;
            auto i = begin / width;
            auto offset = begin % width;
            while (begin < end) {
                const auto n = std::min(width - offset, end - begin);
                split_range<Axes - 1>(width, offset, offset + n, run,
                                      submdspan_from_left(first, i),
                                      submdspan_from_left(rest, i)...);
                ++i;
                begin += n;
                offset = 0;
            }
            return;
        }
    }
    run.template operator()<Axes>(begin, end, first, rest...);
}

// Only built-in kernels opt in. User callbacks keep their traversal.
template <std::size_t Axes>
inline void split_batch(const auto &run, const auto &first,
                        const auto &...rest) {
    static_assert(Axes > 0);
#pragma omp parallel
    {
        const std::size_t workers = omp_get_num_threads();
        const auto tasks = split_count<Axes>(first.extents(), workers);
        const auto [begin, end] = worker_interval(tasks, workers);
        if (begin < end) {
            split_range<Axes>(tasks, begin, end, run, first, rest...);
        }
    }
}

template <std::size_t Rank>
inline void batch_range(auto &op, std::size_t begin, std::size_t end,
                        const auto &...views) {
    for (auto i = begin; i < end; ++i) {
        batch_impl_native<Rank - 1, false>(op,
                                           submdspan_from_left(views, i)...);
    }
}

} // namespace mdtensor::core::detail

#endif
//END_FILE_INCLUDE: mdtensor/core/ufunc/parallel_rows.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/matvec.hpp
/**
 * @file
 * @brief Matrix-vector multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::linalg {
namespace detail {

// Interleave independent rows, using the same block length and rounding
// bound as contract<float>. Keep the four partial sums in fixed storage.
template <int Rows, bool protect, class Index>
constexpr void matvec_float_rows_impl(const auto &a, const auto &b,
                                      const auto &out, Index i) {
    using acc_t = product_accumulator<float, protect>;
    const auto n = a.extent(1);
    using col_t = typename std::remove_cvref_t<decltype(a)>::index_type;
    const auto accumulate = [&](auto &sums, col_t first, col_t last) {
        for (col_t j = first; j < last; ++j) {
            const auto y = b(j);
            for (int r = 0; r < Rows; ++r)
                sums[r].add(a(i + r, j), y);
        }
    };
    acc_t sums[Rows]{};
    const auto len = std::size_t(n);
    col_t first = static_cast<col_t>(std::min(acc_t::block_size, len));
    accumulate(sums, 0, first);
    while (first < n) {
        acc_t part[Rows]{};
        const auto count =
            std::min(acc_t::block_size, len - std::size_t(first));
        const auto last = static_cast<col_t>(first + count);
        accumulate(part, first, last);
        for (int r = 0; r < Rows; ++r)
            sums[r].merge(part[r]);
        first = last;
    }
    for (int r = 0; r < Rows; ++r) {
        const auto result = sums[r].value(
            n, [&](auto j) { return a(i + r, j); }, b,
            acc_t::blocked_depth(len));
        using storage_t =
            typename std::remove_cvref_t<decltype(out)>::value_type;
        out(i + r) = product_result<storage_t>(result);
    }
}

template <int Rows, class Index>
constexpr void matvec_float_rows(const auto &a, const auto &b, const auto &out,
                                 Index i) {
    if (core::detail::protect_subnormals())
        matvec_float_rows_impl<Rows, true>(a, b, out, i);
    else
        matvec_float_rows_impl<Rows, false>(a, b, out, i);
}

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void matvec_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using storage_t = typename decltype(out_mds)::value_type;

    out_index_t i = 0;
    if constexpr (accuracy == core::Accuracy::ACCURATE &&
                  std::is_same_v<calc_t, float> &&
                  core::detail::direct_view<decltype(in1_mds)> &&
                  core::detail::direct_view<decltype(in2_mds)> &&
                  core::detail::direct_view<decltype(out_mds)>) {
        constexpr int rows = 4;
        for (; out_mds.extent(0) - i >= rows; i += rows) {
            detail::matvec_float_rows<rows>(in1_mds, in2_mds, out_mds, i);
        }
    }

    for (; i < out_mds.extent(0); i++) {
        out_mds(i) = detail::contract<calc_t, storage_t, accuracy>(
            in1_mds.extent(1),
            [&](auto j) { return detail::product_element(in1_mds, i, j); },
            [&](auto j) { return detail::product_element(in2_mds, j); });
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(P, auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matvec, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    core::assert_same_extents(
        core::slice_extents_from_right<1>(in1_mds.extents()),
        core::slice_extents_from_right<1>(in2_mds.extents()));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_left<1>(
        core::slice_extents_from_right<2>(in1_mds.extents()));

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<2, 1>{},
        uout_exts, in1_mds, in2_mds);

    detail::product_batch<P::backend, core::alias_mode_v<out_t>>(
        [](auto &&...elems) {
            ufunc::matvec_ufunc_native<calc_t, P::accuracy>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<2, 1, 1>{}, in1_mds, in2_mds, out_md);

    return out_md;
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matvec(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matvec, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::matvec<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/matvec.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/vecmat.hpp
/**
 * @file
 * @brief Vector-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::linalg {
namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void vecmat_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using storage_t = typename decltype(out_mds)::value_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        out_mds(i) = detail::contract<calc_t, storage_t, accuracy>(
            in1_mds.extent(0),
            [&](auto j) { return detail::product_element(in1_mds, j); },
            [&](auto j) { return detail::product_element(in2_mds, j, i); });
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(P, auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::vecmat, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    core::assert_same_extents(
        core::slice_extents_from_right<1>(in1_mds.extents()),
        core::slice_extents_from_left<1>(
            core::slice_extents_from_right<2>(in2_mds.extents())));

    using calc_t =
        core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

    const auto uout_exts = core::slice_extents_from_right<1>(in2_mds.extents());

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<1, 2>{},
        uout_exts, in1_mds, in2_mds);

    detail::product_batch<P::backend, core::alias_mode_v<out_t>>(
        [](auto &&...elems) {
            ufunc::vecmat_ufunc_native<calc_t, P::accuracy>(
                std::forward<decltype(elems)>(elems)...);
        },
        std::index_sequence<1, 2, 1>{}, in1_mds, in2_mds, out_md);

    return out_md;
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto vecmat(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::vecmat, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::vecmat<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/vecmat.hpp

namespace mdtensor::linalg {
namespace detail {

// Use the same policy for serial rows, parallel rows and batches. With
// ordinary strided views, cache offsets instead of invoking two mappings
// per product. Keep indexing inside the lambdas so empty inputs need no
// pointer arithmetic, including when their handles are null.
template <class Calc, core::Accuracy accuracy, class A, class B, class C>
constexpr void matmul_row(const A &a, const B &b, const C &out,
                          typename C::index_type i) {
    if constexpr (core::detail::direct_view<A> &&
                  core::detail::direct_view<B>) {
        const auto *x = a.data_handle();
        const auto *y = b.data_handle();
        const std::size_t row = std::size_t(i) * a.stride(0);
        const std::size_t sx = a.stride(1), sy = b.stride(0);
        for (typename C::index_type j = 0; j < out.extent(1); ++j) {
            const std::size_t col = std::size_t(j) * b.stride(1);
            out(i, j) = contract<Calc, typename C::value_type, accuracy>(
                a.extent(1), [&](auto k) { return x[row + k * sx]; },
                [&](auto k) { return y[k * sy + col]; });
        }
    } else {
        for (typename C::index_type j = 0; j < out.extent(1); ++j) {
            out(i, j) = contract<Calc, typename C::value_type, accuracy>(
                a.extent(1), [&](auto k) { return product_element(a, i, k); },
                [&](auto k) { return product_element(b, k, j); });
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

// Batches and rows are independent. Keep each inner product ordered.
// Estimate work in scalar products, saturating before multiplication.
template <core::Backend backend, class C>
[[nodiscard]] bool parallel_matmul(std::size_t n, const C &out) {
    if (!n || out.empty() || !out.is_unique())
        return false;
    const auto count = core::extents_size(out.extents());
    const auto cols = static_cast<std::size_t>(out.extent(C::rank() - 1));
    if (count <= cols)
        return false;
    const auto rows =
        C::rank() == 2 ? static_cast<std::size_t>(out.extent(0)) : count / cols;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    const auto work = count > max / n ? max : count * n;
    if constexpr (backend == core::Backend::AUTO) {
        // Team startup can dominate a single 64^3 product. Apply a larger
        // minimum here before the common per-worker and nesting checks.
        return work >= 1048576 &&
               core::detail::select_elementwise_backend(
                   backend, rows, n, work) == core::Backend::OPENMP;
    } else {
        // Keep the existing explicit batch path for small matrices.
        const bool batches = rows > std::size_t(out.extent(C::rank() - 2));
        return (batches || work >= 32768) && !omp_in_parallel() &&
               omp_get_max_threads() > 1;
    }
}

#endif

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
constexpr void matmul_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        detail::matmul_row<calc_t, accuracy>(in1_mds, in2_mds, out_mds, i);
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(P exec, auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matmul, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    constexpr auto backend = P::backend;
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr bool is_in1_mds_1d = (decltype(in1_mds)::rank() == 1);
    constexpr bool is_in2_mds_1d = (decltype(in2_mds)::rank() == 1);

    if constexpr (is_in1_mds_1d && is_in2_mds_1d) {
        return mdtensor::linalg::dot<dtype>(exec, in1_mds, in2_mds,
                                            std::forward<out_t>(out));

    } else if constexpr (is_in1_mds_1d && !is_in2_mds_1d) {
        return mdtensor::linalg::vecmat<dtype>(exec, in1_mds, in2_mds,
                                               std::forward<out_t>(out));

    } else if constexpr (!is_in1_mds_1d && is_in2_mds_1d) {
        return mdtensor::linalg::matvec<dtype>(exec, in1_mds, in2_mds,
                                               std::forward<out_t>(out));

    } else {
        using calc_t =
            core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

        const auto uin1_exts =
            core::slice_extents_from_right<2>(in1_mds.extents());
        const auto uin2_exts =
            core::slice_extents_from_right<2>(in2_mds.extents());

        core::assert_same_extents(core::slice_extents_from_right<1>(uin1_exts),
                                  core::slice_extents_from_left<1>(uin2_exts));

        const auto uout_exts =
            core::compose_extents(core::slice_extents_from_left<1>(uin1_exts),
                                  core::slice_extents_from_right<1>(uin2_exts));

        auto out_md = core::resolve_broadcasted_output<calc_t>(
            core::forward_output<out_t>(out), std::index_sequence<2, 2>{},
            uout_exts, in1_mds, in2_mds);

        constexpr auto policy = core::alias_mode_v<out_t>;
        constexpr std::index_sequence<2, 2, 2> ranks{};
        const auto product = [](const auto &a, const auto &b, const auto &dst) {
            ufunc::matmul_ufunc_native<calc_t, P::accuracy>(a, b, dst);
        };
#ifdef MDTENSOR_USE_OPENMP
        if constexpr ((backend == core::Backend::AUTO ||
                       backend == core::Backend::OPENMP) &&
                      core::detail::direct_view<decltype(in1_mds)> &&
                      core::detail::direct_view<decltype(in2_mds)> &&
                      core::detail::direct_view<decltype(core::to_mdspan(
                          out_md))>) {
            if (!std::is_constant_evaluated() &&
                detail::parallel_matmul<backend>(uin1_exts.extent(1),
                                                 core::to_mdspan(out_md))) {
                // Use the full output rank before reference capture. Stage
                // aliases before partitioning independent batches and rows.
                using result_type = std::remove_cvref_t<decltype(out_md)>;
                const auto split =
                    [&]<std::size_t Axes>(std::size_t begin, std::size_t end,
                                          const auto &a, const auto &b,
                                          const auto &dst) {
                        if constexpr (Axes > 1) {
                            core::detail::batch_range<Axes - 1>(product, begin,
                                                                end, a, b, dst);
                        } else {
                            for (auto i = begin; i < end; ++i) {
                                detail::matmul_row<calc_t, P::accuracy>(a, b,
                                                                        dst, i);
                            }
                        }
                    };
                constexpr std::integer_sequence<bool, true, true, false>
                    flags{};
                const auto staged = [&](auto &&...args) {
                    const auto views = core::broadcast(ranks, flags, args...);
                    const auto &items = std::get<0>(views);
                    core::detail::split_batch<result_type::rank() - 1>(
                        split, std::get<0>(items), std::get<1>(items),
                        std::get<2>(items));
                };
                core::detail::with_safe_ios<false, policy>(
                    flags, staged, in1_mds, in2_mds, out_md);
                return out_md;
            }
        }
        constexpr auto fallback =
            backend == core::Backend::OPENMP ? core::Backend::NATIVE : backend;
#else
        constexpr auto fallback = backend;
#endif
        detail::product_batch<fallback, policy>(product, ranks, in1_mds,
                                                in2_mds, out_md);

        return out_md;
    }
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::matmul, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::matmul<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/matmul.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/norm.hpp
/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/detail/pairwise_sum.hpp
/**
 * @file
 * @brief Pairwise floating-point accumulation shared by reductions and norms.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <cstddef>


namespace mdtensor::detail {

inline constexpr std::size_t sum_block_size = 128;

// Dispatch on the worker's denormal mode outside the accumulation loop.
// The ordinary path retains native arithmetic and vectorizable loads.
template <bool Protect, core::floating_c T>
[[nodiscard]] constexpr T sum_pair(T a, T b) {
#if defined(__clang__)
    // The reduction tree also depends on this out-of-line addition.
#pragma clang fp reassociate(off)
#endif
    if constexpr (Protect)
        return core::detail::fp_sum(a, b);
    else
        return a + b;
}

template <typename Calc, bool Protect>
[[nodiscard]] constexpr Calc sum_term(const auto &value) {
    if constexpr (Protect)
        return core::detail::fp_cast<Calc>(value);
    else
        return static_cast<Calc>(value);
}

// Keep independent partial sums within a block, then add blocks in a
// balanced tree. The default eight lanes preserve the reference order.
// Wider leaves use more independent vectors to bound the
// length of each serial chain without changing the accumulator precision.
template <core::floating_c Calc, bool single_block = false,
          bool Protect = false, std::size_t block = sum_block_size, typename T>
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC)
__attribute__((optimize("no-associative-math")))
#endif
[[nodiscard]] constexpr Calc
pairwise_sum(const T &data, std::size_t first, std::size_t n) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    if constexpr (!single_block) {
        static_assert(block >= 16);
        if (n > block) {
            const std::size_t mid = n / 2 / 8 * 8;
            const auto left =
                pairwise_sum<Calc, false, Protect, block>(data, first, mid);
            const auto right = pairwise_sum<Calc, false, Protect, block>(
                data, first + mid, n - mid);
            return sum_pair<Protect>(left, right);
        }
    }
    std::size_t i = 0;
    // A negative-zero initial and only negative zeros must retain the sign.
    Calc total = -Calc{0};
    if (n >= 8) {
        constexpr std::size_t lanes = block >= 1024  ? 32
                                      : block >= 256 ? 16
                                                     : 8;
        std::array<Calc, lanes> part{};
        part.fill(-Calc{0});
        for (; i + part.size() <= n; i += part.size()) {
            for (std::size_t j = 0; j < part.size(); ++j) {
                part[j] = sum_pair<Protect>(
                    part[j], sum_term<Calc, Protect>(data[first + i + j]));
            }
        }
        if constexpr (lanes > 8) {
            // Use several independent vectors before merging to eight lanes.
            for (auto len = lanes / 2; len >= 8; len /= 2) {
                for (std::size_t j = 0; j < len; ++j)
                    part[j] = sum_pair<Protect>(part[j], part[j + len]);
            }
            for (; i + 8 <= n; i += 8) {
                for (std::size_t j = 0; j < 8; ++j)
                    part[j] = sum_pair<Protect>(
                        part[j], sum_term<Calc, Protect>(data[first + i + j]));
            }
        }
        // Reassociation can overflow intermediate sums even if each
        // pair and the final result are finite. Preserve the tree order.
        const auto add = sum_pair<Protect, Calc>;
        total = add(add(add(part[0], part[1]), add(part[2], part[3])),
                    add(add(part[4], part[5]), add(part[6], part[7])));
    }
    for (; i < n; ++i) {
        const auto value = sum_term<Calc, Protect>(data[first + i]);
        total = sum_pair<Protect>(total, value);
    }
    return total;
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/math/detail/pairwise_sum.hpp


namespace mdtensor::linalg {
namespace detail {

template <typename D, typename View, typename Out>
concept norm_inputs_c =
    (std::same_as<D, void> || core::arithmetic_c<D>) &&
    core::arithmetic_md_c<View> && (View::rank() >= 1) &&
    factor_output_c<Out, factorization_type_t<D, View>,
                    core::slice_extents_from_left_t<
                        View::rank() - 1, typename View::extents_type>>;

// Square on access, preserving the view's mapping and accessor. Convert
// before the product so integral inputs never square in the integer type.
template <core::floating_c Calc, typename View> struct norm_squares {
    const View &view;

    [[nodiscard]] constexpr Calc operator[](std::size_t i) const {
        const auto x = core::detail::fp_cast<Calc>(
            static_cast<typename View::value_type>(view(i)));
        return x * x;
    }
};

// Keep a common power-of-two scale across the pairwise tree. For a
// subnormal square, adding min() inside an FMA rounds once at exactly
// denorm_min() spacing. Recover that integer count without reading the
// subnormal value through a floating-point instruction.
template <core::detail::binary_float T> struct norm_block {
    static constexpr T scale = sizeof(T) == 4 ? T{0x1p12} : T{0x1p27};
    T sum;
    bool scaled;

    T unscaled() const { return scaled ? sum / (scale * scale) : sum; }

    // Keep the rounding boundary even if the compiler unrolls the retry
    // and folds the scratch array into the reduction.
    static T rounded_square(T x) {
#if defined(REAL_GCC) && REAL_GCC >= 12
        return __builtin_assoc_barrier(x * x);
#else
        const volatile T value = x * x;
        return value;
#endif
    }

    static T square(T x) {
        constexpr T floor = std::numeric_limits<T>::min();
        constexpr T unit = sizeof(T) == 4 ? 2 * floor : 4 * floor;
        constexpr T limit =
            sizeof(T) == 4 ? static_cast<T>(0x1p-63) : static_cast<T>(0x1p-511);
        if (std::abs(x) < limit) {
            if (std::abs(x) <= floor)
                return T{0};
            const auto biased = std::fma(x, x, floor);
            const auto count = core::detail::fp_magnitude(biased) -
                               core::detail::fp_magnitude(floor);
            return static_cast<T>(count) * unit;
        }
        return rounded_square(x * scale);
    }

    // Bound scratch by one pairwise block, including for a stateful
    // accessor that must be read just once. A value of magnitude >= 1
    // makes any subnormal contribution negligible even at SIZE_MAX.
    template <class View>
    static norm_block reduce(const View &v, std::size_t i, std::size_t n,
                             T *values) {
        constexpr auto block = mdtensor::detail::sum_block_size;
        if (n > block) {
            const auto m = n / 2 / 8 * 8;
            const auto a = reduce(v, i, m, values);
            const auto b = reduce(v, i + m, n - m, values);
            if (a.scaled && b.scaled)
                return {a.sum + b.sum, true};
            return {a.unscaled() + b.unscaled(), false};
        }
        bool small = true;
        for (std::size_t j = 0; j < n; ++j) {
            values[j] = core::detail::fp_cast<T>(
                static_cast<typename View::value_type>(v(i + j)));
            small &= std::abs(values[j]) < T{1};
        }
        for (std::size_t j = 0; j < n; ++j) {
            const T x = values[j];
            values[j] = small ? square(x) : rounded_square(x);
        }
        return {mdtensor::detail::pairwise_sum<T, true>(values, 0, n), small};
    }
};

// A fused multiply-add can skip rounding one square. At the lower end
// that can erase a subnormal unit, at the upper end it can change a
// finite sum to infinity or vice versa. Replay only those ranges.
template <core::detail::binary_float T>
[[nodiscard]] constexpr bool retry_norm(T sum, std::size_t n) {
    using limits = std::numeric_limits<T>;
    return sum <= T(n) * (limits::min() / limits::epsilon()) ||
           sum >= limits::max() / 2;
}

// Bound the length of a sequential sum. For 64 ordinary finite
// squares the relative accumulation error is at most about 64 unit
// roundoffs. Retain the protected reduction whenever FTZ or DAZ is on.
template <core::Accuracy A>
[[nodiscard]] constexpr bool use_direct_norm(std::size_t n) {
    return A == core::Accuracy::FAST && n != 0 && n <= 64 &&
           !core::detail::protect_subnormals();
}

} // namespace detail

namespace ufunc {

template <core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr auto norm_ufunc_native(auto &&in) {
    const auto v = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto n = static_cast<std::size_t>(v.extent(0));
    if (n == 0) {
        return calc_t{0}; // pairwise_sum uses a negative-zero identity.
    }

    // The same eight independent lanes vectorize without an unbounded
    // SIMD reduction. Small fixed extents need no recursive splitting.
    constexpr bool small =
        decltype(v)::static_extent(0) <= mdtensor::detail::sum_block_size;
    const detail::norm_squares<calc_t, decltype(v)> squares{v};
    const auto sum = [&] {
        if constexpr (accuracy == core::Accuracy::FAST &&
                      core::detail::binary_float<calc_t> &&
                      core::detail::direct_view<decltype(v)>) {
            if (detail::use_direct_norm<accuracy>(n)) {
                calc_t total{};
                for (std::size_t i = 0; i < n; ++i)
                    total += squares[i];
                return total;
            }
        }
        return mdtensor::detail::pairwise_sum<calc_t, small>(squares, 0, n);
    };
    // Explicit float calculation can put even an integer row near
    // overflow. Elide the guard when every possible integer sum of
    // squares for this index width is well inside the normal range.
    using input_t = typename decltype(v)::value_type;
    constexpr bool wide =
        2 * std::numeric_limits<input_t>::digits +
            std::numeric_limits<std::size_t>::digits >=
        std::numeric_limits<calc_t>::max_exponent - 1;
    if constexpr (core::detail::binary_float<calc_t> &&
                  (std::floating_point<input_t> || wide)) {
        if (!std::is_constant_evaluated()) {
            if constexpr (core::detail::direct_view<decltype(v)>) {
                const auto s = sum();
                if (!detail::retry_norm(s, n))
                    return sqrt(s);
            }
            constexpr auto block = mdtensor::detail::sum_block_size;
            constexpr auto size = decltype(v)::static_extent(0);
            std::array<calc_t, small ? size : block> scratch;
            const auto result =
                detail::norm_block<calc_t>::reduce(v, 0, n, scratch.data());
            const auto norm = sqrt(result.sum);
            return result.scaled ? norm / result.scale : norm;
        }
    }
    return sqrt(sum());
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(P, auto &&in,
                                  out_t &&out = out_t{std::nullopt})
    requires detail::factor_input_c<decltype(in)> &&
             detail::norm_inputs_c<dtype, decltype(core::to_mdspan(in)), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    // Promote integers before squaring, including on the SIMD path.
    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<1>{},
        core::extents<std::uint8_t>{}, in_mds);

    if (core::to_mdspan(out_md).empty())
        return out_md;

    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(in_mds)>;
    // Reduce one vector at a time even for SIMD. A separate multiply and
    // sum would allocate both a tensor of squares and an initialization mask.
    core::batch<P::backend, policy>(
        [](auto &&in, auto &&out) {
            out = ufunc::norm_ufunc_native<calc_t, P::accuracy>(
                std::forward<decltype(in)>(in));
        },
        std::index_sequence<1, 0>{}, std::integer_sequence<bool, true, false>{},
        in_mds, out_md);

    return out_md;
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(auto &&in, out_t &&out = out_t{std::nullopt})
    requires detail::factor_input_c<decltype(in)> &&
             detail::norm_inputs_c<dtype, decltype(core::to_mdspan(in)), out_t>
{
    return mdtensor::linalg::norm<dtype>(exec::default_policy,
                                         std::forward<decltype(in)>(in),
                                         std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/norm.hpp
//BEGIN_FILE_INCLUDE: mdtensor/linalg/solve.hpp
/**
 * @file
 * @brief Linear system solve utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <utility>


namespace mdtensor::linalg {
namespace ufunc {

template <core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr bool solve_ufunc(auto &&a, auto &&b, auto &&x) {
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    const auto x_mds = core::to_output_mdspan(std::forward<decltype(x)>(x));

    return detail::solve_columns<calc_t, decltype(b_mds)::static_extent(0),
                                 accuracy>(a_mds, x_mds, [&](auto i, auto col) {
        if constexpr (decltype(b_mds)::rank() == 1) {
            return b_mds(i);
        } else {
            return b_mds(i, col);
        }
    });
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(P, auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt})
    requires detail::solve_call_c<dtype, decltype(a), decltype(b), out_t>
{
    const auto a_mds = core::to_const_mdspan(std::forward<decltype(a)>(a));
    const auto b_mds = core::to_const_mdspan(std::forward<decltype(b)>(b));
    detail::check_square(a_mds, b_mds);

    using calc_t =
        detail::factorization_type_t<dtype, decltype(a_mds), decltype(b_mds)>;

    constexpr auto rhs_rank = detail::rhs_rank_v<decltype(b_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<2, rhs_rank>{},
        core::slice_extents_from_right<rhs_rank>(b_mds.extents()), a_mds,
        b_mds);

    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2, rhs_rank>{}, core::extents<std::uint8_t>{},
        a_mds, b_mds);

    constexpr auto policy = core::alias_mode_v<out_t>;
    const auto run = [&](const auto &lhs, const auto &rhs) {
        core::batch<P::backend, policy>(
            [](auto &&a, auto &&b, auto &&o, auto &&valid) {
                valid = ufunc::solve_ufunc<calc_t, P::accuracy>(
                    std::forward<decltype(a)>(a), std::forward<decltype(b)>(b),
                    std::forward<decltype(o)>(o));
            },
            std::index_sequence<2, rhs_rank, rhs_rank, 0>{},
            std::integer_sequence<bool, true, true, false, false>{}, lhs, rhs,
            out_md, core::detail::scratch_output{valid});
    };

    // Reuse the same values for pivots, residuals and precision retries.
    // AUTO and ALWAYS_COPY already stage non-direct inputs. A broadcast
    // with no systems must not read even a singleton operand.
    if (!core::to_mdspan(valid).empty()) {
        if constexpr (policy == core::AliasMode::NO_ALIAS)
            core::detail::with_stable_inputs(a_mds, b_mds, run);
        else
            run(a_mds, b_mds);
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto solve(auto &&a, auto &&b,
                                   out_t &&out = out_t{std::nullopt})
    requires detail::solve_call_c<dtype, decltype(a), decltype(b), out_t>
{
    return mdtensor::linalg::solve<dtype>(
        exec::default_policy, std::forward<decltype(a)>(a),
        std::forward<decltype(b)>(b), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
//END_FILE_INCLUDE: mdtensor/linalg/solve.hpp

namespace mdtensor {

using linalg::dot;
using linalg::matmul;
using linalg::matvec;
using linalg::vecmat;

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/linalg/linalg.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/logic.hpp
/**
 * @file
 * @brief Comparison and logical utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/logic/all.hpp
/**
 * @file
 * @brief Logical all-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/logic/detail/reduction.hpp
/**
 * @file
 * @brief Logical reductions with independent output slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cstddef>
#include <type_traits>

//BEGIN_FILE_INCLUDE: mdtensor/util/reduction_views.hpp
/**
 * @file
 * @brief Align independent output axes and their reduction slices.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::detail {

// Move the reduced axes to the end of a view.
template <auto Reduced, typename View>
[[nodiscard]] constexpr auto reduction_rows(const View &view) {
    constexpr auto rank = View::rank();
    constexpr auto order = [&] {
        std::array<std::size_t, rank> axes{};
        std::size_t n = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            if (!core::detail::contains(Reduced, i)) {
                axes[n++] = i;
            }
        }
        for (auto axis : Reduced) {
            axes[n++] = axis;
        }
        return axes;
    }();
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (((order[I] == I) && ...)) {
            return view;
        } else {
            return transpose(view, std::index_sequence<order[I]...>{});
        }
    }(std::make_index_sequence<rank>{});
}

// The output and its initial values have one element per reduction row.
// Strip any retained singleton axes from both views for the batch loop.
template <bool Keep, auto Reduced, typename View>
[[nodiscard]] constexpr auto reduction_batch_view(const View &view) {
    if constexpr (!Keep) {
        return view;
    } else {
        const auto slice = []<std::size_t I>() {
            if constexpr (core::detail::contains(Reduced, I)) {
                return 0;
            } else {
                return core::full_extent;
            }
        };
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return core::submdspan(view, slice.template operator()<I>()...);
        }(std::make_index_sequence<View::rank()>{});
    }
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/util/reduction_views.hpp

namespace mdtensor::detail {

#ifdef MDTENSOR_USE_OPENMP

// Traverse adjacent columns together. Each worker owns its output interval
// from initialization through the last row, with no barriers between rows.
template <bool Identity>
inline void logical_columns(const auto &src, const auto &out) {
    const auto run = [&]<std::size_t>(std::size_t begin, std::size_t end,
                                      const auto &view) {
        auto *dst = view.data_handle();
        std::fill(dst + begin, dst + end, Identity);
        for (decltype(src.extent(0)) i = 0; i < src.extent(0); ++i) {
            const auto *row = &src(i, 0);
#pragma omp simd
            for (auto j = begin; j < end; ++j) {
                if constexpr (Identity) {
                    dst[j] &= core::detail::truth(row[j]);
                } else {
                    dst[j] |= core::detail::truth(row[j]);
                }
            }
        }
    };
    core::detail::split_batch<1>(run, out);
}

template <bool Identity, bool Keep, auto Reduced, typename Input, typename Mask>
inline void parallel_logical_reduce(const Input &src, const auto &dst,
                                    const Mask &mask) {
    constexpr auto rank = Input::rank() - Reduced.size();
    const auto results = reduction_batch_view<Keep, Reduced>(dst);
    if constexpr (Input::rank() == 2 && rank == 1 && Reduced[0] == 0 &&
                  core::nullopt_t_c<typename Mask::value_type> &&
                  core::bool_c<typename decltype(results)::value_type>) {
        if (src.stride(1) == 1 && results.stride(0) == 1) {
            return logical_columns<Identity>(src, results);
        }
    }

    // Check the mask before accessing a value. An empty selection leaves
    // the identity unchanged. Stop a slice at its first decisive value.
    const auto reduce = []<class Row>(const Row &row, auto &result,
                                      const auto &selected) {
        const bool unchanged =
            core::detail::batch_impl_native<Row::rank(), true, true>(
                [](const auto &x, const auto &) {
                    return core::detail::truth(x) == Identity;
                },
                row, selected);
        result = unchanged ? Identity : !Identity;
    };
    const auto rows = reduction_rows<Reduced>(src);
    const auto masks =
        reduction_rows<Reduced>(core::broadcast_to(mask, src.extents()));
    core::detail::split_batch<rank>(
        [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                              const auto &...views) {
            core::detail::batch_range<Rank>(reduce, begin, end, views...);
        },
        rows, results, masks);
}

#endif

template <bool Identity, bool Keep, core::Backend Backend, core::AliasMode Mode,
          typename Input, typename Mask>
constexpr void logical_reduce(auto axes, const Input &in, auto &out,
                              const Mask &mask, auto op) {
    const auto dest = core::to_mdspan(out);
    using flags = std::integer_sequence<bool, true, false, true>;

    // Shapes have already been checked. With no input values to read,
    // initializing a nonempty result cannot clobber a later read.
    if (dest.empty())
        return;
    if (in.empty()) {
        mdtensor::fill(exec::native, out, Identity);
        return;
    }

#ifdef MDTENSOR_USE_OPENMP
    constexpr auto reduced =
        core::detail::reduction_axes<Input::rank(), true>(axes);
    if constexpr (Backend == core::Backend::OPENMP &&
                  Input::rank() > reduced.size() &&
                  core::detail::direct_view<Input> &&
                  core::detail::direct_view<Mask> &&
                  core::detail::direct_view<decltype(dest)> &&
                  decltype(dest)::is_always_unique() &&
                  !std::is_volatile_v<typename Input::element_type> &&
                  !std::is_volatile_v<typename Mask::element_type>) {
        if (!std::is_constant_evaluated() && !omp_in_parallel()) {
            // Protect both sources before writing. Snapshot a mask in its
            // original shape and broadcast it only after staging.
            const auto run = [&](const auto &src, const auto &dst,
                                 const auto &use) {
                parallel_logical_reduce<Identity, Keep, reduced>(src, dst, use);
            };
            return core::detail::with_safe_ios<false, Mode, true>(
                flags{}, run, in, dest, mask);
        }
    }
#endif

    // Keep ordered, mask-first traversal for custom accessors, scalar
    // reductions, nested calls, constant evaluation and serial backends.
    core::detail::reduce_masked<Keep, core::Backend::NATIVE, Mode>(
        [&] { mdtensor::fill(exec::native, out, Identity); }, op, axes, flags{},
        in, dest, mask);
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/logic/detail/reduction.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/logical_and.hpp
/**
 * @file
 * @brief Element-wise logical AND utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
logical_and_ufunc(const core::arithmetic_c auto &in1,
                  const core::arithmetic_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::detail::truth(in1) && core::detail::truth(in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_and(P, const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::logical_and_ufunc(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_and(const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::logical_and(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/logical_and.hpp

namespace mdtensor {

template <bool keepdims = false, core::policy_c P, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
all(P, auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    using value_t = typename decltype(in_mds)::value_type;
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    static_cast<void>(core::broadcast_to(where_mds, in_mds.extents()));

    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(in_mds),
        decltype(where_mds)>;
    if constexpr (sizeof...(axes) == 0 && !keepdims &&
                  core::nullopt_t_c<out_t>) {
        return core::masked_batch_while<policy>(
            [](const auto &in_u, const auto &where_u) {
                if constexpr (!core::nullopt_t_c<decltype(where_u)>) {
                    if (!core::detail::truth(where_u)) {
                        return true;
                    }
                }

                return core::detail::truth(static_cast<value_t>(in_u));
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);
    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            core::forward_output<out_t>(out), dims,
            core::extents<std::uint8_t>{}, in_mds);

        detail::logical_reduce<true, keepdims, P::backend, policy>(
            dims, in_mds, out_md, where_mds,
            [](const auto &in_u, auto &out_u, const auto &where_u) {
                const auto value = static_cast<value_t>(in_u);
                ufunc::logical_and_ufunc(value, out_u, out_u, where_u);
            });
        return out_md;
    }
}

template <core::policy_c P, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool all(P execution,
                                 core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::all(execution, std::forward<decltype(in)>(in), axes<>{},
                         std::nullopt, std::forward<where_t>(where));
}

template <bool keepdims = false, std::integral axes_t, axes_t... axes,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
all(auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    return mdtensor::all<keepdims>(
        exec::default_policy, std::forward<decltype(in)>(in), dims,
        std::forward<out_t>(out), std::forward<where_t>(where));
}

template <typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool all(core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::all(exec::default_policy, std::forward<decltype(in)>(in),
                         axes<>{}, std::nullopt, std::forward<where_t>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/all.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/allclose.hpp
/**
 * @file
 * @brief All-close comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/logic/isclose.hpp
/**
 * @file
 * @brief Element-wise approximate equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/absolute.hpp
/**
 * @file
 * @brief Element-wise absolute value utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
absolute_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto value = core::detail::fp_cast<calc_t>(in);

    if constexpr (!std::is_signed_v<calc_t>) {
        out = value;

    } else if constexpr (core::integral_c<calc_t>) {
        // Keep the signed minimum in its original width without overflowing.
        using unsigned_t = std::make_unsigned_t<decltype(-value)>;

        out = value < 0 ? static_cast<calc_t>(-static_cast<unsigned_t>(value))
                        : value;

    } else if (std::is_constant_evaluated()) {
        // std::abs is not required to be constexpr in C++20.
        out = value == 0 ? calc_t{0} : (value < 0 ? -value : value);

    } else {
        core::detail::store_result(out, std::abs(value));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
absolute(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::absolute_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto absolute(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::absolute<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/absolute.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/isinf.hpp
/**
 * @file
 * @brief Element-wise isinf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
isinf_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using limits = std::numeric_limits<std::remove_cvref_t<decltype(in)>>;

    if constexpr (!limits::has_infinity) {
        out = false;

    } else if (std::is_constant_evaluated()) {
        out = in == limits::infinity() || in == -limits::infinity();

    } else {
        out = std::isinf(in);
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isinf(P, const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isinf_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isinf(const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isinf(exec::default_policy, in, std::forward<out_t>(out),
                           where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isinf.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/isnan.hpp
/**
 * @file
 * @brief Element-wise isnan check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace detail {

// Reductions and element-wise kernels need a scalar test without building
// a mask. Fast-math may fold floating comparisons against NaNs to false.
template <core::arithmetic_c T>
[[nodiscard]] constexpr bool is_nan(const T &value) noexcept {
    using limits = std::numeric_limits<T>;
    if constexpr (core::integral_c<T>) {
        return false;

    } else if constexpr (limits::is_iec559 &&
                         (sizeof(T) == 4 || sizeof(T) == 8)) {
        using bits_t =
            std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr auto infinity = std::bit_cast<bits_t>(limits::infinity());
        constexpr auto magnitude = std::numeric_limits<bits_t>::max() >> 1;
        return (std::bit_cast<bits_t>(value) & magnitude) > infinity;

    } else if constexpr (limits::is_iec559 && limits::max_exponent == 16384 &&
                         (limits::digits == 64 || limits::digits == 113) &&
                         std::endian::native == std::endian::little) {
        // x87 extended and binary128 have a 15-bit exponent. Inspect only
        // the value bytes, skipping x87 padding and the explicit integer bit.
        constexpr std::size_t n = limits::digits == 64 ? 8 : 14;
        const auto bytes =
            std::bit_cast<std::array<unsigned char, sizeof(T)>>(value);

        if ((bytes[n + 1] & 0x7f) != 0x7f || bytes[n] != 0xff) {
            return false;
        }

        for (std::size_t i = 0; i < n - 1; ++i) {
            if (bytes[i] != 0) {
                return true;
            }
        }

        constexpr auto mask = limits::digits == 64 ? 0x7f : 0xff;
        return (bytes[n - 1] & mask) != 0;

    } else {
        return std::is_constant_evaluated() ? value != value
                                            : std::isnan(value);
    }
}

} // namespace detail

namespace ufunc {

constexpr void
isnan_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = mdtensor::detail::is_nan(in);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isnan(P, const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isnan_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isnan(const core::arithmetic_tensor_c auto &in,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isnan(exec::default_policy, in, std::forward<out_t>(out),
                           where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isnan.hpp

namespace mdtensor {
namespace detail {

// np.result_type(b, 1.) keeps a floating reference and converts integers
// (including bool) to float64 before both subtraction and equality.
template <typename B>
using close_reference_t =
    std::conditional_t<core::integral_c<B>, double, std::remove_cvref_t<B>>;

// NumPy's defaults are Python floats. They adopt the dtype of the operand
// at each step. Explicit C++ scalars and tensors retain their own dtype.
struct default_tolerance {
    double value;
};

// Constrain both entry points before any view conversion. A misplaced
// execution policy must not bind as an operand or an explicit tolerance.
template <class T>
concept close_operand_c = core::readable_operand_c<T>;

template <class T>
concept tolerance_c = close_operand_c<T> ||
                      std::same_as<std::remove_cvref_t<T>, default_tolerance>;

template <typename T, typename Tol>
[[nodiscard]] constexpr decltype(auto) close_tolerance(Tol &tol) {
    if constexpr (std::is_same_v<std::remove_cv_t<Tol>, default_tolerance>) {
        return static_cast<T>(tol.value);

    } else {
        return (tol);
    }
}

// Infer dtypes from the views so adapters only need to_mdspan(). Keep
// default tolerance values alive for the entire batch.
[[nodiscard]] constexpr auto with_close_inputs(auto &in1, auto &in2, auto &rtol,
                                               auto &atol, auto &&run) {
    const auto in1_mds = core::detail::kernel_input(in1);
    const auto in2_mds = core::detail::kernel_input(in2);
    using ref_t = close_reference_t<typename decltype(in2_mds)::value_type>;

    auto &&relative_tol = close_tolerance<ref_t>(rtol);
    const auto rtol_mds = core::detail::kernel_input(relative_tol);
    using scale_t =
        core::promote_type_t<ref_t, typename decltype(rtol_mds)::value_type>;
    auto &&absolute_tol = close_tolerance<scale_t>(atol);
    const auto atol_mds = core::detail::kernel_input(absolute_tol);

    return run(in1_mds, in2_mds, rtol_mds, atol_mds);
}

// C++20 rejects overflowing and invalid operations in constant expressions.
// Reproduce the rounded result of each NumPy operation in its own dtype.
template <core::floating_c T>
[[nodiscard]] constexpr T close_add(T a, T b) noexcept {
    if (std::is_constant_evaluated()) {
        using limits = std::numeric_limits<T>;
        constexpr T inf = limits::infinity();
        if (a != a || b != b || ((a == inf || a == -inf) && b == -a)) {
            return limits::quiet_NaN();
        }

        // A half-sized sum retains the rounding boundary at the top of
        // the binary range, including max + a small finite increment.
        constexpr T half_max = limits::max() / 2;
        const T half = a / 2 + b / 2;
        if (half > half_max) {
            return inf;
        }
        if (half < -half_max) {
            return -inf;
        }
    }
    return core::detail::fp_sum(a, b);
}

// The reference is finite here and magnitude is its absolute value.
template <core::floating_c T>
[[nodiscard]] constexpr T close_product(T rtol, T magnitude) noexcept {
    if (std::is_constant_evaluated()) {
        using limits = std::numeric_limits<T>;
        constexpr T inf = limits::infinity();
        const T r = rtol < 0 ? -rtol : rtol;
        if (rtol != rtol || (r == inf && magnitude == 0)) {
            return limits::quiet_NaN();
        }

        if (r > 1 && magnitude > 1) {
            // Avoid overflowing even the half product. Division alone
            // cannot decide the boundary because its result is rounded.
            const T half = r / 2;
            if (half >= limits::max() / magnitude ||
                half * magnitude > limits::max() / 2) {
                return rtol < 0 ? -inf : inf;
            }
        }
    }
    return core::detail::fp_product(rtol, magnitude);
}

} // namespace detail

namespace ufunc {

template <bool protect = true>
constexpr void isclose_ufunc(auto &&in1, auto &&in2, auto &&out, auto &&rtol,
                             auto &&atol, const bool equal_nan) {
    using ref_t = mdtensor::detail::close_reference_t<decltype(in2)>;
    using diff_t = core::promote_type_t<decltype(in1), ref_t>;
    using scale_t = core::promote_type_t<decltype(rtol), ref_t>;
    using tol_t = core::promote_type_t<decltype(atol), scale_t>;

    // Gradual underflow is selected once for a whole worker or SIMD
    // loop. Keep all three NumPy rounding points in their own dtypes.
    if constexpr (!protect) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const diff_t x = static_cast<diff_t>(in1);
        const ref_t y = static_cast<ref_t>(in2);
        if (x == y || !std::isfinite(y)) {
            out = x == y || (equal_nan && std::isnan(x) && std::isnan(y));
            return;
        }
        const diff_t distance = std::abs(x - static_cast<diff_t>(y));
        const scale_t product =
            static_cast<scale_t>(rtol) * static_cast<scale_t>(std::abs(y));
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
        const auto scaled = __builtin_assoc_barrier(product);
#else
        const auto scaled = product;
#endif
        const tol_t bound =
            static_cast<tol_t>(atol) + static_cast<tol_t>(scaled);
        out = distance <= bound;
        return;
    }

    const auto x = core::detail::fp_cast<diff_t>(in1);
    const auto y = core::detail::fp_cast<ref_t>(in2);
    // Finite-only optimizations can turn unordered comparisons into equality.
    const bool x_nan = mdtensor::detail::is_nan(x);
    const bool y_nan = mdtensor::detail::is_nan(y);
    if (x_nan || y_nan) {
        out = equal_nan && x_nan && y_nan;
        return;
    }
    if (core::cmp_equal(x, y)) {
        out = true; // Includes equal infinities, even at zero tolerance.
        return;
    }
    if (isinf(y)) {
        out = false;
        return;
    }

    // Match the separate NumPy ufuncs. The tolerances do not widen x - y,
    // and atol does not widen the product rtol * abs(y).
    const auto distance = absolute(
        mdtensor::detail::close_add(x, -core::detail::fp_cast<diff_t>(y)));
    const auto product = mdtensor::detail::close_product(
        core::detail::fp_cast<scale_t>(rtol),
        core::detail::fp_cast<scale_t>(absolute(y)));
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 12
    // GCC can otherwise contract across statements into a single FMA.
    const auto scaled = __builtin_assoc_barrier(product);
#else
    const auto scaled = product;
#endif
    const auto tolerance =
        mdtensor::detail::close_add(core::detail::fp_cast<tol_t>(atol),
                                    core::detail::fp_cast<tol_t>(scaled));
    out = core::cmp_less_equal(distance, tolerance);
}

} // namespace ufunc

template <core::policy_c P,
          detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(P, detail::close_operand_c auto &&in1,
        detail::close_operand_c auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
        atol_t &&atol = atol_t{1e-08}, out_t &&out = out_t{std::nullopt},
        const bool equal_nan = false)
    requires core::ufunc_output_c<out_t, bool>
{
    const auto run = [&](const auto &x, const auto &y, const auto &r,
                         const auto &a) {
        using ref_t = detail::close_reference_t<
            typename std::remove_cvref_t<decltype(y)>::value_type>;
        const auto op = [equal_nan]<bool protect>(
                            const auto &left, const auto &right, const auto &rt,
                            const auto &at, auto &dst, const auto &) {
            ufunc::isclose_ufunc<protect>(left, right, dst, rt, at, equal_nan);
        };
        return core::detail::apply_elementwise<bool, P::backend>(
            core::detail::arithmetic_kernel<ref_t>(op),
            std::forward<out_t>(out), std::nullopt, x, y, r, a);
    };
    return detail::with_close_inputs(in1, in2, rtol, atol, run);
}

template <detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isclose(detail::close_operand_c auto &&in1, detail::close_operand_c auto &&in2,
        rtol_t &&rtol = rtol_t{1e-05}, atol_t &&atol = atol_t{1e-08},
        out_t &&out = out_t{std::nullopt}, const bool equal_nan = false)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isclose(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<rtol_t>(rtol),
        std::forward<atol_t>(atol), std::forward<out_t>(out), equal_nan);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isclose.hpp

namespace mdtensor {

template <core::policy_c P,
          detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance>
[[nodiscard]] constexpr bool
allclose(P, detail::close_operand_c auto &&in1,
         detail::close_operand_c auto &&in2, rtol_t &&rtol = rtol_t{1e-05},
         atol_t &&atol = atol_t{1e-08}, const bool equal_nan = false) {
    const auto run = [equal_nan](const auto &...inputs) {
        return core::batch_while(
            [equal_nan](const auto &x, const auto &y, const auto &r,
                        const auto &a) {
                bool out;
                ufunc::isclose_ufunc(x, y, out, r, a, equal_nan);
                return out;
            },
            std::integer_sequence<bool, true, true, true, true>{}, inputs...);
    };
    return detail::with_close_inputs(in1, in2, rtol, atol, run);
}

template <detail::tolerance_c rtol_t = detail::default_tolerance,
          detail::tolerance_c atol_t = detail::default_tolerance>
[[nodiscard]] constexpr bool
allclose(detail::close_operand_c auto &&in1, detail::close_operand_c auto &&in2,
         rtol_t &&rtol = rtol_t{1e-05}, atol_t &&atol = atol_t{1e-08},
         const bool equal_nan = false) {
    return mdtensor::allclose(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<rtol_t>(rtol),
        std::forward<atol_t>(atol), equal_nan);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/allclose.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/any.hpp
/**
 * @file
 * @brief Logical any-reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/logic/logical_or.hpp
/**
 * @file
 * @brief Element-wise logical OR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
logical_or_ufunc(const core::arithmetic_c auto &in1,
                 const core::arithmetic_c auto &in2,
                 core::arithmetic_c auto &out,
                 const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::detail::truth(in1) || core::detail::truth(in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_or(P, const core::arithmetic_tensor_c auto &in1,
           const core::arithmetic_tensor_c auto &in2,
           out_t &&out = out_t{std::nullopt},
           const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::logical_or_ufunc(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_or(const core::arithmetic_tensor_c auto &in1,
           const core::arithmetic_tensor_c auto &in2,
           out_t &&out = out_t{std::nullopt},
           const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::logical_or(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/logical_or.hpp

namespace mdtensor {

template <bool keepdims = false, core::policy_c P, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
any(P, auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    using value_t = typename decltype(in_mds)::value_type;
    const auto where_mds =
        core::to_const_mdspan(std::forward<decltype(where)>(where));

    static_cast<void>(core::broadcast_to(where_mds, in_mds.extents()));

    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(in_mds),
        decltype(where_mds)>;
    if constexpr (sizeof...(axes) == 0 && !keepdims &&
                  core::nullopt_t_c<out_t>) {
        return !core::masked_batch_while<policy>(
            [](const auto &in_u, const auto &where_u) {
                if constexpr (!core::nullopt_t_c<decltype(where_u)>) {
                    if (!core::detail::truth(where_u)) {
                        return true;
                    }
                }

                return !core::detail::truth(static_cast<value_t>(in_u));
            },
            std::integer_sequence<bool, true, true>{}, in_mds, where_mds);
    } else {
        auto out_md = core::resolve_reduced_output<bool, keepdims>(
            core::forward_output<out_t>(out), dims,
            core::extents<std::uint8_t>{}, in_mds);

        detail::logical_reduce<false, keepdims, P::backend, policy>(
            dims, in_mds, out_md, where_mds,
            [](const auto &in_u, auto &out_u, const auto &where_u) {
                const auto value = static_cast<value_t>(in_u);
                ufunc::logical_or_ufunc(value, out_u, out_u, where_u);
            });
        return out_md;
    }
}

template <core::policy_c P, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool any(P execution,
                                 core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::any(execution, std::forward<decltype(in)>(in), axes<>{},
                         std::nullopt, std::forward<where_t>(where));
}

template <bool keepdims = false, std::integral axes_t, axes_t... axes,
          typename out_t = std::nullopt_t, typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
any(auto &&in, std::integer_sequence<axes_t, axes...> dims,
    out_t &&out = out_t{std::nullopt}, where_t &&where = where_t{std::nullopt})
    requires(core::ufunc_output_c<out_t, bool> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t>)
{
    return mdtensor::any<keepdims>(
        exec::default_policy, std::forward<decltype(in)>(in), dims,
        std::forward<out_t>(out), std::forward<where_t>(where));
}

template <typename where_t = std::nullopt_t>
[[nodiscard]] constexpr bool any(core::arithmetic_tensor_c auto &&in,
                                 where_t &&where = where_t{std::nullopt})
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t>
{
    return mdtensor::any(exec::default_policy, std::forward<decltype(in)>(in),
                         axes<>{}, std::nullopt, std::forward<where_t>(where));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/any.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/array_equal.hpp
/**
 * @file
 * @brief Exact array equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace ufunc {

template <bool equal_nan>
constexpr bool array_equal_ufunc(auto &&in1, auto &&in2) {
    if constexpr (equal_nan) {
        if (isnan(in1) && isnan(in2)) {
            return true;
        }
    }

    return core::cmp_equal(in1, in2);
}

} // namespace ufunc

[[nodiscard]] constexpr bool array_equal(core::readable_operand_c auto &&in1,
                                         core::readable_operand_c auto &&in2,
                                         const bool equal_nan = false) {
    const auto in1_mds = core::detail::kernel_input(in1);
    const auto in2_mds = core::detail::kernel_input(in2);

    if constexpr (core::is_always_different_extents<
                      decltype(in1_mds.extents()),
                      decltype(in2_mds.extents())>()) {
        return false;

    } else {
        if (!core::is_same_extents(in1_mds.extents(), in2_mds.extents())) {
            return false;
        }

        const auto run_batch = [&]<bool equal_nan_v>() {
            return core::batch_while(
                [](auto &&...elems) {
                    return ufunc::array_equal_ufunc<equal_nan_v>(
                        std::forward<decltype(elems)>(elems)...);
                },
                in1_mds, in2_mds);
        };

        if (equal_nan) {
            return run_batch.template operator()<true>();

        } else {
            return run_batch.template operator()<false>();
        }
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/array_equal.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/array_equiv.hpp
/**
 * @file
 * @brief Array equivalence utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

[[nodiscard]] constexpr bool array_equiv(core::readable_operand_c auto &&in1,
                                         core::readable_operand_c auto &&in2) {
    if constexpr (core::always_cannot_broadcast(
                      std::index_sequence<0, 0>{},
                      std::integer_sequence<bool, true, true>{},
                      std::type_identity<decltype(in1)>{},
                      std::type_identity<decltype(in2)>{})) {
        return false;

    } else {
        constexpr auto ranks = std::index_sequence<0, 0>{};
        constexpr auto inputs = std::integer_sequence<bool, true, true>{};
        if (!core::can_broadcast(ranks, inputs, in1, in2))
            return false;

        // A failed element access is not a shape mismatch.
        const auto [a, b] =
            std::get<0>(core::broadcast(ranks, inputs, in1, in2));
        return array_equal(a, b);
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/array_equiv.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/equal.hpp
/**
 * @file
 * @brief Element-wise equality utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
equal_ufunc(const core::arithmetic_c auto &in1,
            const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_equal(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(P, const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::equal_ufunc(elems...); },
            std::equal_to<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto equal(const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::equal(exec::default_policy, in1, in2,
                           std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator==(const in1_t &in1, const in2_t &in2) {
    return mdtensor::equal(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/equal.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/greater.hpp
/**
 * @file
 * @brief Element-wise greater-than comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
greater_ufunc(const core::arithmetic_c auto &in1,
              const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
              const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_greater(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
greater(P, const core::arithmetic_tensor_c auto &in1,
        const core::arithmetic_tensor_c auto &in2,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::greater_ufunc(elems...); },
            std::greater<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto greater(const core::arithmetic_tensor_c auto &in1,
                                     const core::arithmetic_tensor_c auto &in2,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::greater(exec::default_policy, in1, in2,
                             std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator>(const in1_t &in1, const in2_t &in2) {
    return mdtensor::greater(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/greater.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/greater_equal.hpp
/**
 * @file
 * @brief Element-wise greater-or-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void greater_equal_ufunc(
    const core::arithmetic_c auto &in1, const core::arithmetic_c auto &in2,
    core::arithmetic_c auto &out,
    const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_greater_equal(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
greater_equal(P, const core::arithmetic_tensor_c auto &in1,
              const core::arithmetic_tensor_c auto &in2,
              out_t &&out = out_t{std::nullopt},
              const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::greater_equal_ufunc(elems...); },
            std::greater_equal<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
greater_equal(const core::arithmetic_tensor_c auto &in1,
              const core::arithmetic_tensor_c auto &in2,
              out_t &&out = out_t{std::nullopt},
              const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::greater_equal(exec::default_policy, in1, in2,
                                   std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator>=(const in1_t &in1, const in2_t &in2) {
    return mdtensor::greater_equal(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/greater_equal.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/isfinite.hpp
/**
 * @file
 * @brief Element-wise isfinite check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
isfinite_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    if constexpr (core::integral_c<decltype(in)>) {
        out = true;

    } else if (std::is_constant_evaluated()) {
        using limits = std::numeric_limits<std::remove_cvref_t<decltype(in)>>;
        out = in >= limits::lowest() && in <= limits::max();

    } else {
        out = std::isfinite(in);
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isfinite(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isfinite_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isfinite(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isfinite(exec::default_policy, in,
                              std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isfinite.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/isneginf.hpp
/**
 * @file
 * @brief Element-wise isneginf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
isneginf_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using limits = std::numeric_limits<std::remove_cvref_t<decltype(in)>>;

    if constexpr (limits::has_infinity) {
        out = in == -limits::infinity();

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isneginf(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isneginf_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isneginf(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isneginf(exec::default_policy, in,
                              std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isneginf.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/isposinf.hpp
/**
 * @file
 * @brief Element-wise isposinf check for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
isposinf_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    using limits = std::numeric_limits<std::remove_cvref_t<decltype(in)>>;

    if constexpr (limits::has_infinity) {
        out = in == limits::infinity();

    } else {
        out = false;
    }
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
isposinf(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::isposinf_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto isposinf(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::isposinf(exec::default_policy, in,
                              std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/isposinf.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/less.hpp
/**
 * @file
 * @brief Element-wise less-than comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
less_ufunc(const core::arithmetic_c auto &in1,
           const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_less(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto less(P, const core::arithmetic_tensor_c auto &in1,
                                  const core::arithmetic_tensor_c auto &in2,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::less_ufunc(elems...); },
            std::less<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto less(const core::arithmetic_tensor_c auto &in1,
                                  const core::arithmetic_tensor_c auto &in2,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::less(exec::default_policy, in1, in2,
                          std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator<(const in1_t &in1, const in2_t &in2) {
    return mdtensor::less(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/less.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/less_equal.hpp
/**
 * @file
 * @brief Element-wise less-or-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
less_equal_ufunc(const core::arithmetic_c auto &in1,
                 const core::arithmetic_c auto &in2,
                 core::arithmetic_c auto &out,
                 const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_less_equal(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
less_equal(P, const core::arithmetic_tensor_c auto &in1,
           const core::arithmetic_tensor_c auto &in2,
           out_t &&out = out_t{std::nullopt},
           const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::less_equal_ufunc(elems...); },
            std::less_equal<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
less_equal(const core::arithmetic_tensor_c auto &in1,
           const core::arithmetic_tensor_c auto &in2,
           out_t &&out = out_t{std::nullopt},
           const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::less_equal(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator<=(const in1_t &in1, const in2_t &in2) {
    return mdtensor::less_equal(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/less_equal.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/logical_not.hpp
/**
 * @file
 * @brief Element-wise logical NOT utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
logical_not_ufunc(const core::arithmetic_c auto &in,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = !core::detail::truth(in);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_not(P, const core::arithmetic_tensor_c auto &in,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::logical_not_ufunc(elems...); },
        std::forward<out_t>(out), where, in);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_not(const core::arithmetic_tensor_c auto &in,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::logical_not(exec::default_policy, in,
                                 std::forward<out_t>(out), where);
}

namespace operators {

[[nodiscard]] constexpr auto operator!(const core::arithmetic_md_c auto &in) {
    return mdtensor::logical_not(in);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/logical_not.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/logical_xor.hpp
/**
 * @file
 * @brief Element-wise logical XOR utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
logical_xor_ufunc(const core::arithmetic_c auto &in1,
                  const core::arithmetic_c auto &in2,
                  core::arithmetic_c auto &out,
                  const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::detail::truth(in1) != core::detail::truth(in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_xor(P, const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        [](auto &&...elems) { ufunc::logical_xor_ufunc(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
logical_xor(const core::arithmetic_tensor_c auto &in1,
            const core::arithmetic_tensor_c auto &in2,
            out_t &&out = out_t{std::nullopt},
            const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::logical_xor(exec::default_policy, in1, in2,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/logical_xor.hpp
//BEGIN_FILE_INCLUDE: mdtensor/logic/not_equal.hpp
/**
 * @file
 * @brief Element-wise not-equal comparison utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

constexpr void
not_equal_ufunc(const core::arithmetic_c auto &in1,
                const core::arithmetic_c auto &in2,
                core::arithmetic_c auto &out,
                const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = core::cmp_not_equal(in1, in2);
}

} // namespace ufunc

template <core::policy_c P, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
not_equal(P, const core::arithmetic_tensor_c auto &in1,
          const core::arithmetic_tensor_c auto &in2,
          out_t &&out = out_t{std::nullopt},
          const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return core::detail::apply_elementwise<bool, P::backend>(
        core::detail::comparison_kernel<decltype(in1), decltype(in2)>(
            [](auto &&...elems) { ufunc::not_equal_ufunc(elems...); },
            std::not_equal_to<>{}),
        std::forward<out_t>(out), where, in1, in2);
}

template <typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
not_equal(const core::arithmetic_tensor_c auto &in1,
          const core::arithmetic_tensor_c auto &in2,
          out_t &&out = out_t{std::nullopt},
          const where_t &where = std::nullopt)
    requires core::ufunc_output_c<out_t, bool>
{
    return mdtensor::not_equal(exec::default_policy, in1, in2,
                               std::forward<out_t>(out), where);
}

namespace operators {

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator!=(const in1_t &in1, const in2_t &in2) {
    return mdtensor::not_equal(in1, in2);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/logic/not_equal.hpp
//END_FILE_INCLUDE: mdtensor/logic/logic.hpp
//BEGIN_FILE_INCLUDE: mdtensor/manipulation/manipulation.hpp
/**
 * @file
 * @brief Manipulation utilities header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/manipulation/broadcast.hpp
/**
 * @file
 * @brief Broadcast utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

[[nodiscard]] constexpr auto
broadcast(core::detail::borrowed_input auto &&...ins) {
    return std::get<0>([&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return core::broadcast(
            std::index_sequence<((void)Is, 0)...>{},
            std::integer_sequence<bool, (void(Is), true)...>{},
            std::forward<decltype(ins)>(ins)...);
    }(std::make_index_sequence<sizeof...(ins)>{}));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/broadcast.hpp
//BEGIN_FILE_INCLUDE: mdtensor/manipulation/broadcast_to.hpp
/**
 * @file
 * @brief Broadcast_to utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

using core::broadcast_to;

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/broadcast_to.hpp
//BEGIN_FILE_INCLUDE: mdtensor/manipulation/concatenate.hpp
/**
 * @file
 * @brief Concatenation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {
namespace detail {

template <typename... Sizes>
[[nodiscard]] constexpr std::size_t concatenate_length(Sizes... sizes) {
    std::size_t total = 0;
    const auto add = [&](std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() - total) {
            throw std::length_error("Concatenated axis is too large.");
        }
        total += n;
    };
    (add(static_cast<std::size_t>(sizes)), ...);
    return total;
}

template <bool concatenate, std::size_t... Extents>
[[nodiscard]] consteval std::size_t concatenate_static_extent() noexcept {
    static_assert(sizeof...(Extents) > 0,
                  "At least one extent must be provided for concatenation.");

    if constexpr (concatenate) {
        if constexpr (((Extents == core::dyn) || ...)) {
            return core::dyn;

        } else {
            constexpr auto sum = concatenate_length(Extents...);
            static_assert(sum != core::dyn, "Static extent is too large.");
            return sum;
        }

    } else {
        if constexpr (((Extents == core::dyn) && ...)) {
            return core::dyn;

        } else {
            constexpr std::size_t cext =
                std::max({((Extents != core::dyn) ? Extents : 0)...});

            static_assert(((Extents == cext || Extents == core::dyn) && ...),
                          "Incompatible static extents for concatenation.");

            return cext;
        }
    }
}

template <bool concatenate, typename index_t,
          std::convertible_to<index_t>... exts_t>
[[nodiscard]] constexpr index_t concatenate_extent(exts_t &&...exts) {
    static_assert(sizeof...(exts) > 0,
                  "At least one extent must be provided for concatenation.");

    if constexpr (concatenate) {
        return concatenate_length(exts...);

    } else {
        const index_t cext = std::get<0>(std::forward_as_tuple(exts...));

        if (((cext != static_cast<index_t>(exts)) || ...)) {
            throw std::invalid_argument(
                "Incompatible extents for concatenation.");
        }

        return cext;
    }
}

template <std::int64_t axis, core::extents_c... ins_t>
[[nodiscard]] constexpr auto concatenate_extents(ins_t &&...ins) {
    static_assert(sizeof...(ins) > 0,
                  "At least one extents must be provided for concatenation.");

    // Concatenation can increase even a one-dimensional extent.
    using index_t = std::size_t;

    constexpr std::size_t rank = std::remove_cvref_t<
        std::tuple_element_t<0, std::tuple<ins_t...>>>::rank();

    static_assert(((std::remove_cvref_t<ins_t>::rank() == rank) && ...),
                  "All input extents must have the same rank.");

    if constexpr (rank == 0) {
        static_assert(rank > 0, "Cannot concatenate zero-dimensional inputs.");

    } else {
        constexpr std::size_t baxis =
            static_cast<std::size_t>(core::bounding_index(axis, rank - 1));

        return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto static_extent_at = [&]<std::size_t I>() {
                return concatenate_static_extent<
                    I == baxis,
                    std::remove_cvref_t<ins_t>::static_extent(I)...>();
            };

            const auto extent_at = [&]<std::size_t I>() {
                return concatenate_extent<I == baxis, index_t>(
                    ins.extent(I)...);
            };

            return core::extents<
                index_t, static_extent_at.template operator()<Is>()...> {
                extent_at.template operator()<Is>()...
            };
        }(std::make_index_sequence<rank>{});
    }
}

} // namespace detail

template <std::int64_t axis = 0, typename dtype = void>
[[nodiscard]] constexpr auto
concatenate(core::detail::data_operand auto &&...ins) {
    if constexpr ((!core::mdspan_c<decltype(ins)> || ...)) {
        return concatenate<axis, dtype>(
            core::to_const_mdspan(std::forward<decltype(ins)>(ins))...);

    } else {
        constexpr std::size_t rank = std::remove_cvref_t<
            std::tuple_element_t<0, std::tuple<decltype(ins)...>>>::rank();
        constexpr std::size_t baxis =
            static_cast<std::size_t>(core::bounding_index(axis, rank - 1));

        // generate out extents
        const auto out_extents =
            detail::concatenate_extents<axis>(ins.extents()...);

        // generate out
        using value_t = core::calc_type_t<
            dtype, typename std::remove_cvref_t<decltype(ins)>::value_type...>;
        auto out = empty<value_t>(out_extents);

        // concatenate
        using index_t = typename decltype(out_extents)::index_type;
        index_t offset = 0;

        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (([&] {
                 const auto in = std::get<Is>(std::forward_as_tuple(
                     std::forward<decltype(ins)>(ins)...));

                 const index_t extent = static_cast<index_t>(in.extent(baxis));

                 // The caller may explicitly request a conversion such as
                 // concatenate<0, bool> on integer tensors.
                 detail::copy_fresh<value_t>(
                     core::submdspan_from_left<baxis>(
                         out, core::stdex::extent_slice{offset, extent, 1}),
                     core::detail::kernel_input(in));

                 offset += extent;
             })(),
             ...);
        }(std::make_index_sequence<sizeof...(ins)>{});

        return out;
    }
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/concatenate.hpp
//BEGIN_FILE_INCLUDE: mdtensor/manipulation/expand_dims.hpp
/**
 * @file
 * @brief Dimension expansion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

using core::expand_dims;

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/expand_dims.hpp
//BEGIN_FILE_INCLUDE: mdtensor/manipulation/flatten.hpp
/**
 * @file
 * @brief Flatten utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/manipulation/reshape.hpp
/**
 * @file
 * @brief Reshape utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

using core::reshape;

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/reshape.hpp

namespace mdtensor {
namespace detail {

template <core::extents_c Shape>
[[nodiscard]] constexpr auto flatten_extents(const Shape &in) {
    using index_t =
        core::derived_index_t<Shape::rank(), typename Shape::index_type>;
    if constexpr (Shape::rank_dynamic() == 0) {
        // The empty product of a scalar shape is one.
        return core::extents<index_t, core::extents_size(Shape{})>{};
    } else {
        return core::dims<1, index_t>{
            static_cast<index_t>(core::extents_size(in))};
    }
}

} // namespace detail

[[nodiscard]] constexpr auto flatten(core::detail::data_operand auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    return reshape<core::CopyMode::TRUE>(
        in_mds, detail::flatten_extents(in_mds.extents()));
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/manipulation/flatten.hpp
//END_FILE_INCLUDE: mdtensor/manipulation/manipulation.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/math.hpp
/**
 * @file
 * @brief Math utilities header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/math/atan2.hpp
/**
 * @file
 * @brief Element-wise atan2 utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
atan2_ufunc(const core::arithmetic_c auto &in1,
            const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
            const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto y = core::detail::fp_cast<calc_t>(in1);
    const auto x = core::detail::fp_cast<calc_t>(in2);
    if constexpr (core::detail::binary_float<calc_t>) {
        if (!std::is_constant_evaluated() && !core::detail::fp_negative(x) &&
            core::detail::tiny_ratio_possible(y, x)) {
            core::detail::store_result(out, core::detail::tiny_ratio(y, x));
            return;
        }
        // Only apply a common shift when it fits. At a larger exponent
        // gap the direction rounds to an axis. Take the quadrant from
        // the bits, since even libm can lose the sign of y under DAZ.
        if (core::detail::subnormal(y) || core::detail::subnormal(x)) {
            constexpr auto upper =
                std::numeric_limits<calc_t>::max() * calc_t{0x1p-64};
            const auto ax = core::detail::fp_magnitude(x);
            const auto ay = core::detail::fp_magnitude(y);
            const auto limit = core::detail::fp_magnitude(upper);
            const auto inf = core::detail::fp_magnitude(
                std::numeric_limits<calc_t>::infinity());
            if (ax <= limit && ay <= limit) {
                core::detail::store_result(
                    out, std::atan2(core::detail::scale_up_64(y),
                                    core::detail::scale_up_64(x)));
                return;
            }
            if (ax <= inf && ay <= inf) {
                constexpr auto pi = std::numbers::pi_v<calc_t>;
                const calc_t angle = ay > limit                     ? pi / 2
                                     : core::detail::fp_negative(x) ? pi
                                                                    : calc_t{};
                using U = core::detail::fp_uint<calc_t>;
                const U sign = std::bit_cast<U>(y) ^ ay;
                out = std::bit_cast<calc_t>(std::bit_cast<U>(angle) | sign);
                return;
            }
        }
    }
    core::detail::store_result(out, std::atan2(y, x));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(P, const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t =
        core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::atan2_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto atan2(const core::arithmetic_tensor_c auto &in1,
                                   const core::arithmetic_tensor_c auto &in2,
                                   out_t &&out = out_t{std::nullopt},
                                   const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::atan2<dtype>(exec::default_policy, in1, in2,
                                  std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/atan2.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/clip.hpp
/**
 * @file
 * @brief Element-wise clipping utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/maximum.hpp
/**
 * @file
 * @brief Element-wise maximum utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
maximum_ufunc(const core::arithmetic_c auto &in1,
              const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
              const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    // Propagate a NaN from either side. Equal values use the second
    // operand so the sign of zero follows the NumPy element-wise loop.
    if constexpr (core::floating_c<calc_t>) {
        if (mdtensor::detail::is_nan(in1_casted)) {
            out = in1_casted;
            return;
        }
        if (mdtensor::detail::is_nan(in2_casted)) {
            out = in2_casted;
            return;
        }
    }
    const auto selected =
        core::cmp_greater(in1_casted, in2_casted) ? in1_casted : in2_casted;
    core::detail::store_result(out, selected);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
maximum(P, const core::arithmetic_tensor_c auto &in1,
        const core::arithmetic_tensor_c auto &in2,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::maximum_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto maximum(const core::arithmetic_tensor_c auto &in1,
                                     const core::arithmetic_tensor_c auto &in2,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::maximum<dtype>(exec::default_policy, in1, in2,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/maximum.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/minimum.hpp
/**
 * @file
 * @brief Element-wise minimum utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
minimum_ufunc(const core::arithmetic_c auto &in1,
              const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
              const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    // Propagate a NaN from either side. Equal values use the second
    // operand so the sign of zero follows the NumPy element-wise loop.
    if constexpr (core::floating_c<calc_t>) {
        if (mdtensor::detail::is_nan(in1_casted)) {
            out = in1_casted;
            return;
        }
        if (mdtensor::detail::is_nan(in2_casted)) {
            out = in2_casted;
            return;
        }
    }
    const auto selected =
        core::cmp_less(in1_casted, in2_casted) ? in1_casted : in2_casted;
    core::detail::store_result(out, selected);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
minimum(P, const core::arithmetic_tensor_c auto &in1,
        const core::arithmetic_tensor_c auto &in2,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::minimum_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto minimum(const core::arithmetic_tensor_c auto &in1,
                                     const core::arithmetic_tensor_c auto &in2,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::minimum<dtype>(exec::default_policy, in1, in2,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/minimum.hpp

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
clip_ufunc(const core::arithmetic_c auto &in,
           const core::arithmetic_or_nullopt_t_c auto &min,
           const core::arithmetic_or_nullopt_t_c auto &max,
           core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    // NumPy's two-sided clip keeps the input on equality, including signed
    // zero. A single bound delegates to maximum/minimum and wins the tie.
    // Applying the upper bound last also handles reversed limits.
    constexpr bool lower = !core::nullopt_t_c<decltype(min)>;
    constexpr bool upper = !core::nullopt_t_c<decltype(max)>;
    auto value = core::detail::fp_cast<calc_t>(in);
    if constexpr (lower && upper) {
        maximum_ufunc<calc_t>(min, value, value, std::nullopt);
        minimum_ufunc<calc_t>(max, value, value, std::nullopt);
    } else if constexpr (lower) {
        maximum_ufunc<calc_t>(value, min, value, std::nullopt);
    } else if constexpr (upper) {
        minimum_ufunc<calc_t>(value, max, value, std::nullopt);
    }
    core::detail::store_result(out, value);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          core::ufunc_optional_input_c min_t = std::nullopt_t,
          core::ufunc_optional_input_c max_t = std::nullopt_t,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
clip(P, const core::arithmetic_tensor_c auto &in,
     const min_t &min = std::nullopt, const max_t &max = std::nullopt,
     out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in), min_t, max_t> &&
             // With no bounds, NumPy uses positive, which has no bool loop.
             (!(core::nullopt_t_c<min_t> && core::nullopt_t_c<max_t> &&
                core::bool_c<core::calc_type_t<dtype, decltype(in)>>)) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in), min_t, max_t>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in), min_t, max_t>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::clip_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in, min, max);
}

template <core::ufunc_dtype_c dtype = void,
          core::ufunc_optional_input_c min_t = std::nullopt_t,
          core::ufunc_optional_input_c max_t = std::nullopt_t,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
clip(const core::arithmetic_tensor_c auto &in, const min_t &min = std::nullopt,
     const max_t &max = std::nullopt, out_t &&out = out_t{std::nullopt},
     const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in), min_t, max_t> &&
             // With no bounds, NumPy uses positive, which has no bool loop.
             (!(core::nullopt_t_c<min_t> && core::nullopt_t_c<max_t> &&
                core::bool_c<core::calc_type_t<dtype, decltype(in)>>)) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in), min_t, max_t>>
{
    return mdtensor::clip<dtype>(exec::default_policy, in, min, max,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/clip.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/cos.hpp
/**
 * @file
 * @brief Element-wise cosine utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
cos_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    out = std::cos(core::detail::fp_cast<calc_t>(in));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto cos(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::cos_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto cos(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::cos<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/cos.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/deg2rad.hpp
/**
 * @file
 * @brief Degree-to-radian conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <numbers>
#include <optional>
#include <utility>


namespace mdtensor {

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
deg2rad(P, const core::arithmetic_tensor_c auto &in,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    constexpr calc_t D2R = std::numbers::pi_v<calc_t> / calc_t{180};

    return mdtensor::multiply<calc_t>(P{}, in, D2R, std::forward<out_t>(out),
                                      where);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto deg2rad(const core::arithmetic_tensor_c auto &in,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::deg2rad<dtype>(exec::default_policy, in,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/deg2rad.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/divide.hpp
/**
 * @file
 * @brief Element-wise division utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace detail {

template <core::floating_c T>
[[nodiscard]] constexpr T divide_quotient(T x, T y) noexcept {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#elif defined(__RECIPROCAL_MATH__) || defined(__ASSOCIATIVE_MATH__) ||         \
    defined(__FAST_MATH__) || defined(_M_FP_FAST)
    // A shared reciprocal may overflow, flush to zero or round max()
    // to infinity. In those ranges a zero numerator can instead divide
    // by a signed unit. Keep zero and NaN divisors intact. The resulting
    // lane-dependent divisor lets GCC vectorize the division directly.
    if (!std::is_constant_evaluated()) {
        constexpr T limit = T{1} / std::numeric_limits<T>::min();
        const T a = std::abs(y);
        const bool risky = (a > T{0} && a < T{1}) || a >= limit;
        const T den = risky && x == T{0} ? std::copysign(T{1}, y) : y;
        return x / den;
    }
#endif
    return x / y;
}

} // namespace detail

namespace ufunc {

template <core::floating_c calc_t, bool protect = true>
constexpr void
divide_ufunc(const core::arithmetic_c auto &in1,
             const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
             const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#endif
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto x = core::detail::fp_cast<calc_t>(in1);
    const auto y = core::detail::fp_cast<calc_t>(in2);
    if constexpr (protect && core::detail::binary_float<calc_t>) {
        if (!std::is_constant_evaluated()) {
            if (core::detail::tiny_ratio_possible(x, y)) {
                core::detail::store_result(out, core::detail::tiny_ratio(x, y));
                return;
            }
            if (core::detail::subnormal(y)) {
                out = mdtensor::detail::divide_quotient(
                    core::detail::scale_up_64(x), core::detail::scale_up_64(y));
                return;
            }
            if (core::detail::subnormal(x)) {
                out = core::detail::scale_down_64(core::detail::scale_up_64(x) /
                                                  y);
                return;
            }
        }
    }
    out = mdtensor::detail::divide_quotient(x, y);
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
divide(P, const core::arithmetic_tensor_c auto &in1,
       const core::arithmetic_tensor_c auto &in2,
       out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t =
        core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::divide_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto divide(const core::arithmetic_tensor_c auto &in1,
                                    const core::arithmetic_tensor_c auto &in2,
                                    out_t &&out = out_t{std::nullopt},
                                    const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::divide_calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::divide<dtype>(exec::default_policy, in1, in2,
                                   std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto divide_assign = compound_assignment(
    [](auto &...args) { return mdtensor::divide(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator/(const in1_t &in1, const in2_t &in2) {
    return mdtensor::divide(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires(core::floating_md_c<in1_t> &&
             detail::compound_assignable_c<in1_t, in2_t>)
constexpr in1_t &operator/=(in1_t &in1, const in2_t &in2) {
    return detail::divide_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator/=(v, r); }
constexpr auto operator/=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::divide_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/divide.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/log.hpp
/**
 * @file
 * @brief Element-wise logarithm utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {
namespace detail {

template <std::floating_point calc_t>
using log_work_type_t = std::conditional_t<
    (std::numeric_limits<calc_t>::digits < std::numeric_limits<double>::digits),
    double,
    std::conditional_t<(std::numeric_limits<calc_t>::digits <
                        std::numeric_limits<long double>::digits),
                       long double, calc_t>>;

template <std::floating_point calc_t>
[[nodiscard]]
constexpr calc_t log_constexpr_impl(calc_t x) noexcept {
    using limits = std::numeric_limits<calc_t>;

    static_assert(limits::radix == 2);
    static_assert(limits::has_infinity && limits::has_quiet_NaN);

    if (x != x) {
        return x;
    }

    if (x == calc_t{0}) {
        return -limits::infinity();
    }

    if (x < calc_t{0}) {
        return limits::quiet_NaN();
    }

    if (x == limits::infinity()) {
        return x;
    }

    int exponent = 0;

    while (x >= calc_t{0x1p32}) {
        x *= calc_t{0x1p-32};
        exponent += 32;
    }

    while (x < calc_t{0x1p-32}) {
        x *= calc_t{0x1p32};
        exponent -= 32;
    }

    constexpr calc_t sqrt2 = std::numbers::sqrt2_v<calc_t>;

    while (x >= sqrt2) {
        x *= calc_t{0.5};
        ++exponent;
    }

    while (x < sqrt2 / calc_t{2}) {
        x *= calc_t{2};
        --exponent;
    }

    const calc_t z = (x - calc_t{1}) / (x + calc_t{1});
    const calc_t z2 = z * z;

    calc_t power = z;
    calc_t sum = z;

    for (std::size_t n = 1; n < limits::digits; n++) {
        power *= z2;

        const calc_t next = sum + power / static_cast<calc_t>(2 * n + 1);

        if (next == sum) {
            break;
        }

        sum = next;
    }

    return static_cast<calc_t>(exponent) * std::numbers::ln2_v<calc_t> +
           calc_t{2} * sum;
}

template <std::floating_point T>
[[nodiscard]]
constexpr T log_constexpr(T x) noexcept {
    using work_t = log_work_type_t<T>;

    return static_cast<T>(log_constexpr_impl(static_cast<work_t>(x)));
}

} // namespace detail

template <core::floating_c calc_t>
constexpr void
log_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const calc_t x = core::detail::fp_cast<calc_t>(in);

    if (std::is_constant_evaluated()) {
        // NOTE: std::log is not required to be constexpr in C++20.
        out = detail::log_constexpr(x);

    } else {
        if constexpr (core::detail::binary_float<calc_t>) {
            if (core::detail::subnormal(x)) {
                out = std::log(core::detail::scale_up_64(x)) -
                      calc_t{64} * std::numbers::ln2_v<calc_t>;
                return;
            }
        }
        out = std::log(x);
    }
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto log(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::log_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto log(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::log<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/log.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/max.hpp
/**
 * @file
 * @brief Maximum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/detail/nan_extreme.hpp
/**
 * @file
 * @brief Shared extreme reductions with optional NaN filtering.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

//BEGIN_FILE_INCLUDE: mdtensor/math/detail/reduction.hpp
/**
 * @file
 * @brief Shared validation and accumulator storage for arithmetic reductions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>


namespace mdtensor::detail {

// Validate every shape before reading even a scalar initial or mask.
template <typename Calc, bool Keep>
constexpr auto reduction_result(auto &&out, auto axes, const auto &values,
                                const auto &mask, const auto &initial) {
    static_cast<void>(core::broadcast_to(mask, values.extents()));
    const auto shape = core::make_reduced_extents<Keep>(
        axes, std::index_sequence<0>{}, core::extents<std::uint8_t>{}, values);
    if constexpr (!core::nullopt_t_c<decltype(initial)>)
        static_cast<void>(core::broadcast_to(initial, shape));
    return core::resolve_output<Calc>(std::forward<decltype(out)>(out), shape);
}

// Check the selected values before writing or entering a parallel team.
// Boolean seeds and values both use truth conversion, including NaN and
// infinity. They need neither a range preflight nor a second read.
template <typename Calc, bool ignore_nan>
constexpr void validate_reduction(const auto &values, const auto &mask,
                                  const auto &initial) {
    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
                  core::floating_tensor_c<decltype(initial)>) {
        using seed_t = core::calc_type_t<void, decltype(initial)>;
        if (!core::batch_while(
                [](const auto &x) {
                    return core::integer_castable<Calc>(static_cast<seed_t>(x));
                },
                std::integer_sequence<bool, true>{}, initial)) {
            throw std::invalid_argument(
                "Reduction initial cannot be represented by an integer.");
        }
    }

    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
                  core::floating_tensor_c<decltype(values)>) {
        using value_t =
            typename std::remove_cvref_t<decltype(values)>::value_type;
        const auto valid = [](const auto &x, const auto &use) {
            if (!core::detail::where_enabled(use))
                return true;
            const auto value = static_cast<value_t>(x);
            return (ignore_nan && is_nan(value)) ||
                   core::integer_castable<Calc>(value);
        };
        if (!core::masked_batch_while<core::AliasMode::NO_ALIAS>(
                valid, std::integer_sequence<bool, true, true>{}, values,
                mask)) {
            throw std::invalid_argument(
                "Reduction input cannot be represented by an integer.");
        }
    }
}

// Avoid launching another team for initialization or final conversion.
// Keep the original AUTO and SIMD policies for other requests.
constexpr core::Backend reduction_setup(core::Backend backend) {
#ifdef MDTENSOR_USE_OPENMP
    if (backend == core::Backend::OPENMP)
        return core::Backend::SIMD;
#endif
    return backend;
}

// A preflight and the reduction must consume the same values. A noalias
// promise excludes overlap, but a custom or volatile reader can change even
// without writes. Save only such operands, before broadcasting them.
template <class Calc, bool IgnoreNaN, bool Preflight = false>
constexpr void with_reduction_inputs(const auto &values, const auto &mask,
                                     const auto &initial, auto &&run) {
    const auto seeded = [&](const auto &seed) {
        const auto execute = [&](const auto &src, const auto &use) {
            validate_reduction<Calc, IgnoreNaN>(src, use, seed);
            run(src, use, seed);
        };
        constexpr bool checked = core::integral_c<Calc> &&
                                 !core::bool_c<Calc> &&
                                 core::floating_tensor_c<decltype(values)>;
        if constexpr (checked || Preflight) {
            if (!values.empty()) {
                const auto selected = [&](const auto &use) {
                    core::detail::with_stable_input(
                        values, [&](const auto &src) { execute(src, use); },
                        use);
                };
                return core::detail::with_stable_input(mask, selected);
            }
        }
        execute(values, mask);
    };
    // An output alias tag changes overlap handling, never how often a
    // broadcast seed is read. Stabilize custom and volatile seeds at their
    // original shape. Direct views still take the allocation-free path.
    if constexpr (!core::detail::direct_view<decltype(core::to_const_mdspan(
                      initial))>) {
        core::detail::with_stable_input(core::to_const_mdspan(initial), seeded);
    } else {
        seeded(initial);
    }
}

#ifdef MDTENSOR_USE_OPENMP

// Each worker updates adjacent columns a row at a time. Walking a whole
// strided column per output would lose both locality and vectorization.
inline void numeric_columns(auto &op, const auto &src, const auto &mask,
                            const auto &out, const auto &...flags) {
    const auto run = [&]<std::size_t>(std::size_t begin, std::size_t end,
                                      const auto &dst) {
        for (decltype(src.extent(0)) i = 0; i < src.extent(0); ++i) {
            const auto *row = &src(i, 0);
            if (mask.stride(1) == 0) {
                const auto use = mask(i, 0);
                if (!core::detail::where_enabled(use))
                    continue;
#pragma omp simd
                for (auto j = begin; j < end; ++j) {
                    op(row[j], dst.data_handle()[j], flags.data_handle()[j]...,
                       use);
                }
            } else {
                for (auto j = begin; j < end; ++j) {
                    const auto use = mask(i, j);
                    if (core::detail::where_enabled(use)) {
                        op(row[j], dst.data_handle()[j],
                           flags.data_handle()[j]..., use);
                    }
                }
            }
        }
    };
    core::detail::split_batch<1>(run, out);
}

#endif

// Keep one team per pass. Each output belongs to a single worker, including
// any readiness flag. No worker can change the order within a reduction.
template <bool Keep, core::Backend Backend, core::AliasMode Mode,
          typename Input, typename Mask, typename... Scratch>
constexpr void reduce_numeric(auto &&prepare, auto &&op, auto axes,
                              const Input &values, auto &out, const Mask &mask,
                              Scratch &...scratch) {
    if (values.empty())
        return prepare();
#ifdef MDTENSOR_USE_OPENMP
    constexpr auto reduced =
        core::detail::reduction_axes<Input::rank(), true>(axes);
    constexpr auto rank = Input::rank() - reduced.size();
    using dest_t = decltype(core::to_mdspan(out));
    if constexpr (Backend == core::Backend::OPENMP && rank > 0 &&
                  core::detail::direct_view<Input> &&
                  core::detail::direct_view<Mask> &&
                  core::detail::direct_view<dest_t> &&
                  dest_t::is_always_unique() &&
                  !std::is_volatile_v<typename dest_t::element_type> &&
                  !std::is_volatile_v<typename Input::element_type> &&
                  !std::is_volatile_v<typename Mask::element_type>) {
        if (!std::is_constant_evaluated() && !omp_in_parallel()) {
            const auto run = [&](const auto &src, const auto &dst,
                                 const auto &use) {
                const auto masks = core::broadcast_to(use, src.extents());
                const auto results = reduction_batch_view<Keep, reduced>(dst);
                // Initialize only after staging any overlapping data and mask.
                prepare();
                if constexpr (Input::rank() == 2 && rank == 1 &&
                              reduced[0] == 0) {
                    // Any scratch flag is a packed tensor in the result shape.
                    if (src.stride(1) == 1 && results.stride(0) == 1) {
                        return numeric_columns(op, src, masks, results,
                                               core::to_mdspan(scratch)...);
                    }
                }
                const auto reduce = [&](const auto &row, const auto &selected,
                                        auto &...outputs) {
                    core::detail::batch_impl_native<reduced.size(), false,
                                                    true>(
                        [&](const auto &x, const auto &enabled) {
                            op(x, outputs..., enabled);
                        },
                        row, selected);
                };
                core::detail::split_batch<rank>(
                    [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                                          const auto &...views) {
                        core::detail::batch_range<Rank>(reduce, begin, end,
                                                        views...);
                    },
                    reduction_rows<reduced>(src),
                    reduction_rows<reduced>(masks), results,
                    reduction_batch_view<Keep, reduced>(
                        core::to_mdspan(scratch))...);
            };
            return core::detail::with_safe_ios<false, Mode, true>(
                std::integer_sequence<bool, true, false, true>{}, run, values,
                core::to_mdspan(out), mask);
        }
    }
#endif
    using flags =
        std::integer_sequence<bool, true, false,
                              (void(sizeof(Scratch)), false)..., true>;
    core::detail::reduce_masked<Keep, core::Backend::NATIVE, Mode>(
        prepare, op, axes, flags{}, values, out,
        core::detail::scratch_output{scratch}..., mask);
}

// A floating destination can still round integer partial results. Convert
// only once in that case, even if the output type passes the promotion rule.
template <typename Calc, core::Backend backend>
constexpr void with_accumulator(auto &result, auto &&reduce) {
    using storage_t = core::calc_type_t<void, decltype(result)>;
    if constexpr (core::integral_c<Calc> && core::floating_c<storage_t> &&
                  std::numeric_limits<Calc>::digits >
                      std::numeric_limits<storage_t>::digits) {
        auto tmp = core::make_tensor<Calc>(core::to_mdspan(result).extents());
        reduce(tmp);
        mdtensor::copyto(exec::default_policy.on<backend>(),
                         mdtensor::noalias(result), tmp);
    } else {
        reduce(result);
    }
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/math/detail/reduction.hpp

namespace mdtensor::detail {

template <bool maximum, bool ignore_nan, typename Calc>
constexpr bool update_extreme(const auto &value, auto &best, bool ready,
                              const auto &selected) {
    if (!core::detail::where_enabled(selected)) {
        return ready;
    }
    if constexpr (ignore_nan) {
        // A selected NaN can initialize a floating slice, never an integer.
        if (is_nan(value)) {
            if constexpr (core::floating_c<Calc>) {
                if (!ready) {
                    best = static_cast<Calc>(value);
                }
                return true;
            }
            return ready;
        }
    }

    auto x = core::detail::fp_cast<Calc>(value);
    if (ready) {
        const auto previous = core::detail::fp_cast<Calc>(best);
        if constexpr (ignore_nan) {
            // Retain the first tie, including signed zero. Compare stored
            // values even when DAZ makes a subnormal compare equal to zero.
            if (!is_nan(previous) && !(maximum ? core::cmp_greater(x, previous)
                                               : core::cmp_less(x, previous)))
                return true;
        } else if constexpr (maximum) {
            ufunc::maximum_ufunc<Calc>(previous, x, x, std::nullopt);
        } else {
            ufunc::minimum_ufunc<Calc>(previous, x, x, std::nullopt);
        }
    }
    using storage_t = std::remove_cvref_t<decltype(best)>;
    best = core::detail::fp_cast<storage_t>(x);
    return true;
}

template <bool maximum, bool ignore_nan, typename Calc>
[[nodiscard]] constexpr Calc extreme_identity() {
    using limits = std::numeric_limits<Calc>;
    if constexpr (core::floating_c<Calc> && ignore_nan) {
        return limits::quiet_NaN();
    } else if constexpr (limits::has_infinity) {
        return maximum ? -limits::infinity() : limits::infinity();
    } else {
        return maximum ? limits::lowest() : limits::max();
    }
}

template <bool maximum, bool ignore_nan, typename dtype, bool keepdims,
          core::Backend backend, typename Axes, typename out_t,
          typename initial_t, typename where_t>
[[nodiscard]] constexpr auto
reduce_extreme(const auto &in, Axes axes, out_t &&out, const initial_t &initial,
               const where_t &where) {
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    using value_t = typename decltype(values)::value_type;
    using calc_t = core::calc_type_t<dtype, decltype(values)>;
    constexpr bool seeded = !core::nullopt_t_c<initial_t>;
    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(values),
        decltype(mask), decltype(core::to_const_mdspan(initial))>;

    // An empty reduced axis needs a seed, even if there are no output
    // elements. An empty batch of nonempty slices is fine.
    if constexpr (!seeded) {
        constexpr auto reduced =
            core::detail::reduction_axes<decltype(values)::rank(), true>(axes);
        if (std::any_of(reduced.begin(), reduced.end(),
                        [&](auto axis) { return values.extent(axis) == 0; })) {
            throw std::runtime_error("Empty reduction axis without initial.");
        }
    }

    auto result = reduction_result<calc_t, keepdims>(
        core::forward_output<out_t>(out), axes, values, mask, initial);
    if (core::to_mdspan(result).empty())
        return result;

    // Only unseeded masks and all-NaN slices with integer output need a
    // readiness flag. Otherwise an identity replaces the entire flag array.
    constexpr bool can_skip_all = ignore_nan && core::integral_c<calc_t> &&
                                  core::floating_tensor_c<decltype(values)>;
    constexpr bool needs_flags =
        !seeded && (can_skip_all || !core::nullopt_t_c<where_t>);
    // A rejected slice must leave every supplied output unchanged. Reuse
    // the per-slice flag storage for a preflight instead of staging a full
    // output. Owned results can check their flags after a single pass.
    constexpr bool preflight = needs_flags && !core::nullopt_t_c<out_t> &&
                               decltype(core::to_mdspan(result))::rank() != 0;
    const auto check_slices = [](const auto &ready) {
        if (!all(ready)) {
            throw std::runtime_error(
                "No value for a reduction slice without initial.");
        }
    };
    constexpr auto setup = reduction_setup(backend);
    const auto run = [&](const auto &values, const auto &mask,
                         const auto &initial) {
        if constexpr (preflight) {
            auto ready = mdtensor::full_like<bool>(
                exec::default_policy.on<setup>(), result, false);
            reduce_numeric<keepdims, backend, core::AliasMode::NO_ALIAS>(
                [] {},
                [](const auto &x, auto &seen, const auto &use) {
                    if (seen || !core::detail::where_enabled(use)) {
                        return;
                    }
                    if constexpr (can_skip_all) {
                        if (is_nan(static_cast<value_t>(x))) {
                            return;
                        }
                    }
                    seen = true;
                },
                axes, values, ready, mask);
            check_slices(ready);
        }

        with_accumulator<calc_t, setup>(result, [&](auto &acc) {
            if constexpr (!needs_flags || preflight) {
                reduce_numeric<keepdims, backend, policy>(
                    [&] {
                        if constexpr (seeded) {
                            static_cast<void>(mdtensor::full<calc_t>(
                                exec::default_policy.on<setup>(),
                                core::to_mdspan(acc).extents(), initial,
                                mdtensor::with_alias_mode<policy>(acc)));
                        } else {
                            mdtensor::fill(exec::default_policy.on<setup>(),
                                           acc,
                                           extreme_identity<maximum, ignore_nan,
                                                            calc_t>());
                        }
                    },
                    [](const auto &x, auto &best, const auto &use) {
                        update_extreme<maximum, ignore_nan, calc_t>(
                            static_cast<value_t>(x), best, true, use);
                    },
                    axes, values, acc, mask);
            } else {
                auto initialized = mdtensor::full_like<bool>(
                    exec::default_policy.on<setup>(), acc, false);
                reduce_numeric<keepdims, backend, policy>(
                    [] {},
                    [](const auto &x, auto &best, auto &ready,
                       const auto &use) {
                        ready = update_extreme<maximum, ignore_nan, calc_t>(
                            static_cast<value_t>(x), best, ready, use);
                    },
                    axes, values, acc, mask, initialized);
                check_slices(initialized);
            }
        });
    };
    with_reduction_inputs<calc_t, ignore_nan, preflight>(values, mask, initial,
                                                         run);
    return result;
}

} // namespace mdtensor::detail
//END_FILE_INCLUDE: mdtensor/math/detail/nan_extreme.hpp

namespace mdtensor {

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto max(P, const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return detail::reduce_extreme<true, false, dtype, keepdims, P::backend>(
        in, dims, std::forward<out_t>(out), initial, where);
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto max(P execution,
                                 const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::max<dtype>(execution, in, axes<>{}, std::nullopt, initial,
                                where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto max(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return mdtensor::max<dtype, keepdims>(exec::default_policy, in, dims,
                                          std::forward<out_t>(out), initial,
                                          where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto max(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::max<dtype>(exec::default_policy, in, axes<>{},
                                std::nullopt, initial, where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/max.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/min.hpp
/**
 * @file
 * @brief Minimum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <utility>


namespace mdtensor {

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto min(P, const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return detail::reduce_extreme<false, false, dtype, keepdims, P::backend>(
        in, dims, std::forward<out_t>(out), initial, where);
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto min(P execution,
                                 const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::min<dtype>(execution, in, axes<>{}, std::nullopt, initial,
                                where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto min(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return mdtensor::min<dtype, keepdims>(exec::default_policy, in, dims,
                                          std::forward<out_t>(out), initial,
                                          where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto min(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::min<dtype>(exec::default_policy, in, axes<>{},
                                std::nullopt, initial, where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/min.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/nanmax.hpp
/**
 * @file
 * @brief Maximum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <utility>


namespace mdtensor {

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmax(P, const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return detail::reduce_extreme<true, true, dtype, keepdims, P::backend>(
        in, dims, std::forward<out_t>(out), initial, where);
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmax(P execution,
                                    const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmax<dtype>(execution, in, axes<>{}, std::nullopt,
                                   initial, where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmax(const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return mdtensor::nanmax<dtype, keepdims>(exec::default_policy, in, dims,
                                             std::forward<out_t>(out), initial,
                                             where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmax(const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmax<dtype>(exec::default_policy, in, axes<>{},
                                   std::nullopt, initial, where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/nanmax.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/nanmin.hpp
/**
 * @file
 * @brief Minimum reduction without NaN utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <optional>
#include <utility>


namespace mdtensor {

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmin(P, const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return detail::reduce_extreme<false, true, dtype, keepdims, P::backend>(
        in, dims, std::forward<out_t>(out), initial, where);
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmin(P execution,
                                    const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmin<dtype>(execution, in, axes<>{}, std::nullopt,
                                   initial, where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto nanmin(const core::arithmetic_tensor_c auto &in,
                                    std::integer_sequence<axes_t, axes...> dims,
                                    out_t &&out = out_t{std::nullopt},
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires(
        core::ufunc_dtype_c<dtype> &&
        core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>> &&
        core::reduction_shape_c<decltype(in), decltype(dims), keepdims, out_t,
                                where_t, initial_t>)
{
    return mdtensor::nanmin<dtype, keepdims>(exec::default_policy, in, dims,
                                             std::forward<out_t>(out), initial,
                                             where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires core::ufunc_dtype_c<dtype>
[[nodiscard]] constexpr auto nanmin(const core::arithmetic_tensor_c auto &in,
                                    const initial_t &initial = std::nullopt,
                                    const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::nanmin<dtype>(exec::default_policy, in, axes<>{},
                                   std::nullopt, initial, where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/nanmin.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/negative.hpp
/**
 * @file
 * @brief Element-wise negation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
negative_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto value = core::detail::fp_cast<calc_t>(in);

    if constexpr (core::integral_c<calc_t>) {
        using unsigned_t = std::make_unsigned_t<decltype(-value)>;

        out = static_cast<calc_t>(-static_cast<unsigned_t>(value));

    } else {
        core::detail::store_result(out, -value);
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
negative(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::negative_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto negative(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::negative<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

namespace operators {

template <detail::unary_numeric_c in_t>
[[nodiscard]] constexpr auto operator-(const in_t &in) {
    return mdtensor::negative(in);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/negative.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/positive.hpp
/**
 * @file
 * @brief Element-wise positive utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
positive_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    core::detail::store_result(out, core::detail::fp_cast<calc_t>(in));
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
positive(P, const core::arithmetic_tensor_c auto &in,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::positive_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto positive(const core::arithmetic_tensor_c auto &in,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in)> &&
             (!core::bool_c<core::calc_type_t<dtype, decltype(in)>>) &&
             core::ufunc_output_c<out_t, core::calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::positive<dtype>(exec::default_policy, in,
                                     std::forward<out_t>(out), where);
}

namespace operators {

template <detail::unary_numeric_c in_t>
[[nodiscard]] constexpr auto operator+(const in_t &in) {
    return mdtensor::positive(in);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/positive.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/rad2deg.hpp
/**
 * @file
 * @brief Radian-to-degree conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <numbers>
#include <optional>
#include <utility>


namespace mdtensor {

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
rad2deg(P, const core::arithmetic_tensor_c auto &in,
        out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    constexpr calc_t R2D = std::numbers::inv_pi_v<calc_t> * calc_t{180};

    return mdtensor::multiply<calc_t>(P{}, in, R2D, std::forward<out_t>(out),
                                      where);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto rad2deg(const core::arithmetic_tensor_c auto &in,
                                     out_t &&out = out_t{std::nullopt},
                                     const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::rad2deg<dtype>(exec::default_policy, in,
                                    std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/rad2deg.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/remainder.hpp
/**
 * @file
 * @brief Element-wise remainder utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace detail {

// NumPy uses the int8 loop for two Boolean inputs.
template <typename dtype, typename in1_t, typename in2_t>
using remainder_calc_t =
    std::conditional_t<core::bool_c<core::calc_type_t<dtype, in1_t, in2_t>>,
                       std::int8_t, core::calc_type_t<dtype, in1_t, in2_t>>;

// C++20 has no constexpr std::fmod. Reduce by powers of two so a large
// quotient never needs to fit in an integer or even in a floating type.
template <core::floating_c T>
[[nodiscard]] constexpr T constexpr_fmod(T x, T y) noexcept {
    using limits = std::numeric_limits<T>;
    if (x != x || y != y || y == 0 || x < limits::lowest() ||
        x > limits::max()) {
        return limits::quiet_NaN();
    }

    T value = x < 0 ? -x : x;
    const T divisor = y < 0 ? -y : y;
    if (value < divisor) {
        return x;
    }

    T step = divisor;
    while (step <= value - step) {
        step *= 2;
    }
    for (;;) {
        if (value >= step) {
            value -= step;
        }
        if (step == divisor) {
            return x < 0 ? -value : value;
        }
        step /= 2;
    }
}

// Near zero a nonzero fmod result may flush before the divisor-sign
// adjustment. Lift the entire calculation by 64 exponent bits. A very
// large dividend is reduced in two steps to avoid overflowing that shift.
template <core::detail::binary_float T>
[[nodiscard]] inline T small_remainder(T x, T y) noexcept {
    using namespace core::detail;
    constexpr T upper = std::numeric_limits<T>::max() * T{0x1p-64};
    if (fp_magnitude(y) > fp_magnitude(std::numeric_limits<T>::infinity()))
        return y;
    if (fp_magnitude(y) > fp_magnitude(upper)) {
        // The dividend is subnormal, too small to affect rounding of y.
        return fp_negative(x) != fp_negative(y) ? y : x;
    }
    const T divisor = scale_up_64(y);
    const T dividend =
        fp_magnitude(x) > fp_magnitude(upper) ? std::fmod(x, divisor) : x;
    const T r = std::fmod(scale_up_64(dividend), divisor);
    if (r == 0)
        return std::copysign(T{0}, y);
    return scale_down_64(fp_negative(r) != fp_negative(y) ? r + divisor : r);
}

} // namespace detail
namespace ufunc {

template <core::arithmetic_c calc_t>
    requires(!core::bool_c<calc_t>)
constexpr void
remainder_ufunc(const core::arithmetic_c auto &in1,
                const core::arithmetic_c auto &in2,
                core::arithmetic_c auto &out,
                const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);
    calc_t result;

    if constexpr (core::integral_c<calc_t>) {
        // Avoid both division by zero and the signed minimum % -1 case.
        if (in2_casted == 0 || (std::is_signed_v<calc_t> &&
                                in2_casted == static_cast<calc_t>(-1))) {
            out = calc_t{0};
            return;
        }
        result = static_cast<calc_t>(in1_casted % in2_casted);

    } else {
        if constexpr (core::detail::binary_float<calc_t>) {
            constexpr calc_t low =
                std::numeric_limits<calc_t>::min() * calc_t{0x1p64};
            if (!std::is_constant_evaluated() &&
                (core::detail::subnormal(in1_casted) ||
                 core::detail::fp_magnitude(in2_casted) <
                     core::detail::fp_magnitude(low))) {
                core::detail::store_result(
                    out,
                    mdtensor::detail::small_remainder(in1_casted, in2_casted));
                return;
            }
        }
        result = std::is_constant_evaluated()
                     ? mdtensor::detail::constexpr_fmod(in1_casted, in2_casted)
                     : std::fmod(in1_casted, in2_casted);
        if (result == 0) {
            // A conditional on +/-0 can fold away under -fno-signed-zeros.
            if constexpr (core::detail::binary_float<calc_t>) {
                using U = core::detail::fp_uint<calc_t>;
                constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
                out =
                    std::bit_cast<calc_t>(std::bit_cast<U>(in2_casted) & sign);
            } else {
                out = std::copysign(calc_t{0}, in2_casted);
            }
            return;
        }
    }

    // Floor division gives a nonzero remainder the sign of the divisor.
    if constexpr (std::is_signed_v<calc_t>) {
        if (result != 0 && (result < 0) != (in2_casted < 0)) {
            result = static_cast<calc_t>(result + in2_casted);
        }
    }
    core::detail::store_result(out, result);
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t,
          core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(!core::bool_c<dtype>) &&
            core::ufunc_inputs_c<dtype, in1_t, in2_t>
            [[nodiscard]] constexpr auto
            remainder(P, const in1_t &in1, const in2_t &in2,
                      out_t &&out = out_t{std::nullopt},
                      const where_t &where = std::nullopt)
                requires core::ufunc_output_c<
                    out_t, detail::remainder_calc_t<dtype, in1_t, in2_t>>
{
    using calc_t = detail::remainder_calc_t<dtype, in1_t, in2_t>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::remainder_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t,
          core::arithmetic_tensor_c in1_t, core::arithmetic_tensor_c in2_t>
    requires(!core::bool_c<dtype>) && core::ufunc_inputs_c<dtype, in1_t, in2_t>
                                  [[nodiscard]] constexpr auto
                                  remainder(const in1_t &in1, const in2_t &in2,
                                            out_t &&out = out_t{std::nullopt},
                                            const where_t &where = std::nullopt)
                requires core::ufunc_output_c<
                    out_t, detail::remainder_calc_t<dtype, in1_t, in2_t>>
{
    return mdtensor::remainder<dtype>(exec::default_policy, in1, in2,
                                      std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto remainder_assign = compound_assignment(
    [](auto &...args) { return mdtensor::remainder(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator%(const in1_t &in1, const in2_t &in2) {
    return mdtensor::remainder(in1, in2);
}

template <core::arithmetic_md_c in1_t, core::arithmetic_tensor_c in2_t>
    requires core::ufunc_assignable_c<
        in1_t, mdtensor::detail::remainder_calc_t<void, in1_t, in2_t>>
constexpr in1_t &operator%=(in1_t &in1, const in2_t &in2) {
    return detail::remainder_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator%=(v, r); }
constexpr auto operator%=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::remainder_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/remainder.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/sign.hpp
/**
 * @file
 * @brief Element-wise sign utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace detail {

// An explicit sign<void> already requests signed promotion for integers.
struct default_sign_dtype {};

template <typename D, typename In>
concept sign_dtype_c =
    std::same_as<D, default_sign_dtype> ||
    (core::ufunc_dtype_c<D> && !core::bool_c<D> &&
     (core::ufunc_inputs_c<D, In> ||
      (core::floating_tensor_c<In> && std::signed_integral<D>)));

template <typename D, typename In>
using sign_calc_t = std::conditional_t<
    std::same_as<D, default_sign_dtype>,
    std::conditional_t<core::floating_tensor_c<In>, core::calc_type_t<void, In>,
                       std::int8_t>,
    std::conditional_t<std::is_void_v<D>, core::signed_calc_type_t<void, In>,
                       std::remove_cv_t<D>>>;

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void
sign_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
           const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    if constexpr (core::floating_c<decltype(in)>) {
        if (mdtensor::detail::is_nan(in)) {
            if constexpr (core::floating_c<calc_t>) {
                out = static_cast<calc_t>(in);

            } else {
                out = calc_t{0}; // Preserve explicit integral sign results.
            }
            return;
        }
    }

    // Read the bits once. Both signs of zero compare equal, even though
    // the sign of any nonzero subnormal must survive DAZ.
    if constexpr (core::detail::binary_float<
                      std::remove_cvref_t<decltype(in)>>) {
        const int magnitude = core::detail::truth(in);
        out = static_cast<calc_t>(core::detail::fp_negative(in) ? -magnitude
                                                                : magnitude);
    } else {
        out = static_cast<calc_t>(core::cmp_greater(in, 0) -
                                  core::cmp_less(in, 0));
    }
}

} // namespace ufunc

template <typename dtype = detail::default_sign_dtype, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sign(P, const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires detail::sign_dtype_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t,
                                  detail::sign_calc_t<dtype, decltype(in)>>
{
    using calc_t = detail::sign_calc_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](const auto &x, auto &dst, const auto &mask) {
            // An explicit NumPy loop casts before comparison. Keep fractional
            // signs for the C++ floating-to-signed extension and avoid casting
            // NaN to an integer. Default sign and sign<void> compare as before.
            if constexpr (core::arithmetic_c<dtype> &&
                          !(core::floating_c<decltype(x)> &&
                            core::integral_c<calc_t>)) {
                if (core::detail::where_enabled(mask)) {
                    ufunc::sign_ufunc<calc_t>(core::detail::fp_cast<calc_t>(x),
                                              dst, std::nullopt);
                }
            } else {
                ufunc::sign_ufunc<calc_t>(x, dst, mask);
            }
        },
        std::forward<out_t>(out), where, in);
}

template <typename dtype = detail::default_sign_dtype,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sign(const core::arithmetic_tensor_c auto &in,
                                  out_t &&out = out_t{std::nullopt},
                                  const where_t &where = std::nullopt)
    requires detail::sign_dtype_c<dtype, decltype(in)> &&
             core::ufunc_output_c<out_t,
                                  detail::sign_calc_t<dtype, decltype(in)>>
{
    return mdtensor::sign<dtype>(exec::default_policy, in,
                                 std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/sign.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/sin.hpp
/**
 * @file
 * @brief Element-wise sine utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
sin_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto x = core::detail::fp_cast<calc_t>(in);
    // For a subnormal argument the cubic correction is below half an ulp.
    core::detail::store_result(out,
                               core::detail::subnormal(x) ? x : std::sin(x));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sin(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::sin_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sin(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::sin<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/sin.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/subtract.hpp
/**
 * @file
 * @brief Element-wise subtraction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t, bool protect = true>
    requires(!core::bool_c<calc_t>)
constexpr void
subtract_ufunc(const core::arithmetic_c auto &in1,
               const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
               const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    if constexpr (core::integral_c<calc_t>) {
        using diff_t = std::make_unsigned_t<decltype(in1_casted - in2_casted)>;

        out = static_cast<calc_t>(static_cast<diff_t>(in1_casted) -
                                  static_cast<diff_t>(in2_casted));

    } else if constexpr (!protect) {
        out = in1_casted - in2_casted;
    } else {
        core::detail::store_result(
            out, core::detail::fp_sum(in1_casted, -in2_casted));
    }
}

} // namespace ufunc

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto
subtract(P, const core::arithmetic_tensor_c auto &in1,
         const core::arithmetic_tensor_c auto &in2,
         out_t &&out = out_t{std::nullopt}, const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             (!core::bool_c<
                 core::calc_type_t<dtype, decltype(in1), decltype(in2)>>) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        core::detail::arithmetic_kernel<calc_t>([]<bool protect>(auto &&...xs) {
            ufunc::subtract_ufunc<calc_t, protect>(xs...);
        }),
        std::forward<out_t>(out), where, in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto subtract(const core::arithmetic_tensor_c auto &in1,
                                      const core::arithmetic_tensor_c auto &in2,
                                      out_t &&out = out_t{std::nullopt},
                                      const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             (!core::bool_c<
                 core::calc_type_t<dtype, decltype(in1), decltype(in2)>>) &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::subtract<dtype>(exec::default_policy, in1, in2,
                                     std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto subtract_assign = compound_assignment(
    [](auto &...args) { return mdtensor::subtract(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires(detail::binary_operands_c<in1_t, in2_t> &&
             !core::bool_c<core::calc_type_t<void, in1_t, in2_t>>)
[[nodiscard]] constexpr auto operator-(const in1_t &in1, const in2_t &in2) {
    return mdtensor::subtract(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires(detail::compound_assignable_c<in1_t, in2_t> &&
             !core::bool_c<core::calc_type_t<void, in1_t, in2_t>>)
constexpr in1_t &operator-=(in1_t &in1, const in2_t &in2) {
    return detail::subtract_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator-=(v, r); }
constexpr auto operator-=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::subtract_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/subtract.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/sum.hpp
/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>


namespace mdtensor {
namespace detail {

// NumPy counts bools in a signed platform integer. Other integer inputs
// keep their sign and at least their own width. Explicit dtypes opt out.
template <typename dtype, typename Input> struct sum_accumulator {
    using value_t = core::calc_type_t<dtype, Input>;
    using platform_t = std::conditional_t<std::is_unsigned_v<value_t> &&
                                              !core::bool_c<value_t>,
                                          std::uintptr_t, std::intptr_t>;

    using type =
        std::conditional_t<std::is_void_v<dtype> && core::integral_c<value_t> &&
                               (core::bool_c<value_t> ||
                                sizeof(value_t) < sizeof(platform_t)),
                           platform_t, value_t>;
};

template <typename dtype, typename Input>
using sum_accumulator_t = typename sum_accumulator<dtype, Input>::type;

// Choose the traversal before an alias snapshot can change either layout.
// Axes are stored fastest first, in the coordinates of the reduced slice.
template <std::size_t N> struct sum_plan {
    std::array<std::size_t, N> axes{};
    std::size_t count = 0;
    std::size_t run = 0;
    std::size_t chunk = 0;

    template <typename Input, typename Mask>
    constexpr sum_plan(const Input &input, const Mask &mask,
                       const std::array<std::size_t, N> &reduced,
                       bool convert) {
        constexpr auto rank = Input::rank();
        const auto pitch = [&](std::size_t d) {
            return static_cast<std::size_t>(input.stride(d));
        };
        const auto mask_pitch = [&](std::size_t d) -> std::size_t {
            if constexpr (Mask::rank() > 0) {
                constexpr auto leading = rank - Mask::rank();
                if (d >= leading && mask.extent(d - leading) > 1) {
                    return static_cast<std::size_t>(mask.stride(d - leading));
                }
            }
            return 0;
        };

        // Start in C order. A zero stride has no preference. Move an axis
        // only when at least one operand prefers it and neither objects.
        const auto compare = [](std::size_t a, std::size_t b) {
            if (!a || !b || a == b) {
                return 0;
            }
            return a < b ? -1 : 1;
        };
        std::array<std::size_t, rank> order{};
        std::size_t length = 0;
        for (std::size_t d = rank; d-- > 0;) {
            if (input.extent(d) <= 1) {
                continue;
            }
            auto pos = length;
            for (auto j = length; j > 0; --j) {
                const auto other = order[j - 1];
                const auto x = compare(pitch(d), pitch(other));
                const auto m = compare(mask_pitch(d), mask_pitch(other));
                if (x > 0 || m > 0) {
                    break;
                }
                if (x < 0 || m < 0) {
                    pos = j - 1;
                }
            }
            if constexpr (rank > 1) {
                for (auto j = length; j > pos; --j) {
                    order[j] = order[j - 1];
                }
            }
            order[pos] = d;
            ++length;
        }

        // NumPy 2.3.5 packs complete inner groups into its default buffer.
        // Track the largest group that fits, stopping at the first larger
        // plane so that a short tail cannot spill into the next plane.
        constexpr std::size_t capacity = 8192;
        std::size_t group = 0;
        bool closed = false;

        // A kept axis separates pairwise runs. If it is fastest, add
        // serially in the same traversal order, including repeated axes.
        for (std::size_t i = 0; i < length; ++i) {
            const auto d = order[i];
            std::size_t axis = 0;
            while (axis < N && reduced[axis] != d) {
                ++axis;
            }
            if (axis == N) {
                continue;
            }
            axes[count++] = axis;
            if (closed || count != i + 1) {
                continue;
            }

            if (i == 0) {
                run = 1;
            } else {
                const auto prev = order[i - 1];
                const auto extent =
                    static_cast<std::size_t>(input.extent(prev));
                const bool data_gap = pitch(d) != extent * pitch(prev);
                const bool mask_gap =
                    mask_pitch(d) != extent * mask_pitch(prev);
                if (data_gap || mask_gap) {
                    // When only two rows fit, a joint gap keeps them
                    // separate unless conversion already requires packing.
                    closed = run > capacity;
                    if (!closed && !group && !convert && data_gap && mask_gap) {
                        const auto total = core::extents_size(input.extents());
                        auto rows = std::min(capacity, total) / run;
                        // A gap needs two reduced axes. Only a partial
                        // reduction can have a kept axis after that gap.
                        if constexpr (N > 1 && N < rank) {
                            if (i + 1 < length &&
                                std::find(reduced.begin(), reduced.end(),
                                          order[i + 1]) == reduced.end()) {
                                // Pack complete slices when one fits.
                                const auto height =
                                    static_cast<std::size_t>(input.extent(d));
                                if (height <= rows) {
                                    rows -= rows % height;
                                }
                            }
                        }
                        closed = rows == 2;
                    }
                    if (closed) {
                        continue;
                    }
                    group = run;
                }
            }
            run *= static_cast<std::size_t>(input.extent(d));
        }
        // A uniform stride can bypass buffering unless the input needs
        // casting to the accumulator dtype. No actual buffer is allocated.
        if (group) {
            chunk = capacity / group * group;
        } else {
            chunk = convert ? std::min(capacity, run) : run;
        }
    }
};

// Read the original traversal through the actual input or mask. Coalesce
// adjacent axes so dense or uniformly strided rows need just one multiply.
// Packed copies of transposes may need multiple coordinates per run.
template <typename View> struct sum_slice {
    const View &view;
    std::array<std::size_t, View::rank()> size{}, stride{};
    std::size_t count = 0;

    constexpr sum_slice(const View &v, const sum_plan<View::rank()> &plan)
        : view(v) {
        for (std::size_t i = 0; i < plan.count; ++i) {
            const auto d = plan.axes[i];
            const auto n = static_cast<std::size_t>(v.extent(d));
            const auto s = static_cast<std::size_t>(v.stride(d));
            if (count && s == stride[count - 1] * size[count - 1]) {
                size[count - 1] *= n;
            } else {
                stride[count] = s;
                size[count++] = n;
            }
        }
    }

    [[nodiscard]] constexpr std::size_t offset(std::size_t i) const {
        if (!count) {
            return 0; // All reduced axes are singleton.
        }
        std::size_t pos = 0;
        for (std::size_t j = 0; j + 1 < count; ++j) {
            pos += (i % size[j]) * stride[j];
            i /= size[j];
        }
        return pos + i * stride[count - 1];
    }

    [[nodiscard]] constexpr decltype(auto) operator[](std::size_t i) const {
        if constexpr (core::detail::direct_view<View>) {
            return view.data_handle()[offset(i)];
        } else {
            // A custom mapping may start away from its data handle.
            // Convert a proxy through the declared element type exactly once.
            const auto origin =
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    return view.mapping()((static_cast<void>(I), 0)...);
                }(std::make_index_sequence<View::rank()>{});
            return static_cast<typename View::value_type>(
                view.accessor().access(view.data_handle(), origin + offset(i)));
        }
    }
};

template <typename View>
concept direct_sum_operand = core::detail::direct_view<View> &&
                             !std::is_volatile_v<typename View::element_type>;

// Use blocks of 128, 256 or 1024 terms with 8, 16 or 32 independent
// lanes. Wider blocks reduce recursion but change rounding under cancellation.
// Only direct, unmasked, unseeded, same-dtype rows can retry after overflow
// without rereading an accessor or splitting the selected input differently.
template <core::Accuracy A>
inline constexpr std::size_t sum_leaf_size =
    A == core::Accuracy::FAST       ? 1024
    : A == core::Accuracy::BALANCED ? 256
                                    : sum_block_size;

template <std::size_t Leaf, bool Small, core::floating_c Calc>
[[nodiscard]] constexpr Calc contiguous_sum(const Calc *p, std::size_t n) {
    if constexpr (!Small && Leaf > sum_block_size) {
        // Keep constant evaluation on the original tree. An overflow cannot
        // be caught and retried inside a constant expression.
        if (!std::is_constant_evaluated() && n > sum_block_size) {
            const auto x = pairwise_sum<Calc, false, false, Leaf>(p, 0, n);
            if (core::is_finite_value(x))
                return x;
        }
    }
    return pairwise_sum<Calc, Small>(p, 0, n);
}

template <bool scalar_mask, bool Protect, std::size_t Leaf, typename Row,
          typename Calc>
#if defined(__ASSOCIATIVE_MATH__) && defined(REAL_GCC)
__attribute__((optimize("no-associative-math")))
#endif
[[nodiscard]] constexpr Calc
sum_row(const Row &row, const auto &mask, Calc seed,
        const sum_plan<Row::rank()> &plan) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
    const sum_slice data(row, plan);
    const auto n = core::extents_size(row.extents());
    if (plan.run == 0) {
        // Serial accumulation follows the same original axis order, even
        // when staging has changed the strides of the data or the mask.
        const sum_slice selected(mask, plan);
        for (std::size_t i = 0; i < n; ++i) {
            if (scalar_mask || core::detail::where_enabled(selected[i])) {
                const auto value = sum_term<Calc, Protect>(data[i]);
                seed = sum_pair<Protect>(seed, value);
            }
        }
        return seed;
    }

    // A selected run cannot exceed the static slice. Keep recursion out
    // of small fixed-size reductions even when the mask is dynamic.
    using E = typename Row::extents_type;
    constexpr bool small =
        E::rank_dynamic() == 0 && core::extents_size(E{}) <= sum_block_size;
    const auto subtotal = [&](std::size_t first, std::size_t length) {
        // No mask can select eight elements from a shorter static slice.
        // Keep the pairwise leaf's order and negative-zero identity, and
        // do not instantiate the vector loop with an impossible bound.
        if constexpr (small && core::extents_size(E{}) < 8) {
            Calc total = -Calc{0};
            for (std::size_t i = 0; i < length; ++i)
                total = sum_pair<Protect>(
                    total, sum_term<Calc, Protect>(data[first + i]));
            return total;
        } else if constexpr (core::detail::direct_view<Row>) {
            // Keep the pointer kernel for runs still contiguous after staging.
            // Both lengths are products of the same leading physical axes.
            if (data.stride[0] == 1 && data.size[0] >= plan.run) {
                const auto *p = row.data_handle() + data.offset(first);
                if constexpr (Protect && core::detail::binary_float<Calc> &&
                              std::same_as<Calc, typename Row::value_type>) {
                    // If each nonzero input is a multiple of the minimum
                    // normal, all partial sums are, even after cancellation.
                    // Check only this selected contiguous run.
                    constexpr auto limit = core::detail::fp_magnitude(
                        std::numeric_limits<Calc>::min() /
                        std::numeric_limits<Calc>::epsilon());
                    unsigned tiny = 0;
                    for (std::size_t i = 0; i < length; ++i) {
                        const auto m = core::detail::fp_magnitude(p[i]);
                        tiny |= m - 1 < limit - 1;
                    }
                    if (!tiny)
                        return contiguous_sum<Leaf, small>(p, length);
                } else if constexpr (!Protect &&
                                     std::same_as<Calc,
                                                  typename Row::value_type>) {
                    return contiguous_sum<Leaf, small>(p, length);
                }
                return pairwise_sum<Calc, small, Protect>(p, 0, length);
            }
            return pairwise_sum<Calc, small, Protect>(data, first, length);
        } else {
            return pairwise_sum<Calc, small, Protect>(data, first, length);
        }
    };
    const sum_slice selected(mask, plan);
    for (std::size_t i = 0; i < n;) {
        const auto end = i + plan.run;
        while (i < end) {
            // A buffer boundary can cut a selected run or leave a short tail.
            const auto next = i + std::min(plan.chunk, end - i);
            if constexpr (scalar_mask) {
                seed = sum_pair<Protect>(seed, subtotal(i, next - i));
                i = next;
            } else {
                while (i < next) {
                    if (!core::detail::where_enabled(selected[i])) {
                        ++i;
                        continue;
                    }
                    const auto first = i++;
                    while (i < next &&
                           core::detail::where_enabled(selected[i])) {
                        ++i;
                    }
                    seed = sum_pair<Protect>(seed, subtotal(first, i - first));
                    // The inner scan already consumed this false mask entry.
                    // At a chunk boundary the next entry is still unread.
                    if (i < next)
                        ++i;
                }
            }
        }
    }
    return seed;
}

// Each independent output is written once. Retain the scalar add kernel's
// unsigned modular arithmetic (or logical OR for an explicit bool dtype).
struct integer_sum_plan {};

template <bool scalar_mask, bool, std::size_t, core::integral_c Calc>
[[nodiscard]] constexpr Calc sum_row(const auto &row, const auto &mask,
                                     Calc seed, integer_sum_plan) {
    const auto n = static_cast<std::size_t>(row.extent(0));
    for (std::size_t i = 0; i < n; ++i) {
        if (scalar_mask || core::detail::where_enabled(mask(i))) {
            ufunc::add_ufunc<Calc>(row.data_handle()[i], seed, seed,
                                   std::nullopt);
        }
    }
    return seed;
}

#ifdef MDTENSOR_USE_OPENMP

[[nodiscard]] inline bool parallel_floating_sum_rows(const auto &dest) {
    // Multiple axes can contribute to one floating reduction. Count output
    // elements and skip even serialized outer teams.
    return dest.size() > 1 && omp_get_level() == 0 &&
           omp_get_max_threads() > 1 && omp_get_thread_limit() > 1;
}

template <core::Backend backend, std::size_t brank>
[[nodiscard]] inline bool parallel_sum_rows(const auto &src) {
    if (src.empty())
        return false;
    const auto count = core::extents_size(src.extents());
    const auto cols = std::size_t(src.extent(brank));
    if (count <= cols)
        return false;
    if constexpr (backend == core::Backend::OPENMP) {
        return !omp_in_parallel() && omp_get_max_threads() > 1;
    } else {
        // For small sums, waking extra workers can cost more than the
        // reduction. Keep the original first non-singleton axis in AUTO
        // until there is enough work to justify splitting more axes.
        const auto rows =
            brank == 1 || count < 1'048'576
                ? core::detail::split_count<brank>(src.extents(), 2)
                : count / cols;
        return core::detail::select_elementwise_backend(
                   backend, rows, cols, count) == core::Backend::OPENMP;
    }
}

#endif

// Worker threads can have different floating-point environments. Choose a
// kernel once per worker, outside the loop over short independent rows.
template <typename Calc, typename Src>
constexpr void dispatch_sum_rows(auto &op, auto &&run) {
    const auto invoke = [&]<bool protect>() {
        auto kernel = [&](auto &&...args) {
            op.template operator()<protect>(
                std::forward<decltype(args)>(args)...);
        };
        run(kernel);
    };
    if constexpr (core::detail::binary_float<Calc> ||
                  core::detail::binary_float<typename Src::value_type>) {
        if (core::detail::protect_subnormals())
            return invoke.template operator()<true>();
    }
    invoke.template operator()<false>();
}

template <typename Calc, core::Backend backend, std::size_t brank,
          bool integer_rows, typename Src, typename Dest, typename... Rest>
constexpr void sum_batch(auto &&op, const Src &src, const Dest &dest,
                         const Rest &...rest) {
#ifdef MDTENSOR_USE_OPENMP
    // Split only independent rows after staging. Each worker runs the
    // original sum_row, including its mask and pairwise accumulation order.
    constexpr bool direct =
        direct_sum_operand<Src> && direct_sum_operand<Dest> &&
        Dest::is_always_unique() && (direct_sum_operand<Rest> && ...);
    if constexpr (brank > 0 &&
                  ((backend == core::Backend::AUTO && integer_rows) ||
                   (backend == core::Backend::OPENMP &&
                    (integer_rows || direct)))) {
        const auto parallel = [&] {
            if constexpr (integer_rows) {
                return parallel_sum_rows<backend, brank>(src);
            } else {
                return parallel_floating_sum_rows(dest);
            }
        };
        if (!std::is_constant_evaluated() && parallel()) {
            return core::detail::split_batch<brank>(
                [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                                      const auto &...views) {
                    dispatch_sum_rows<Calc, Src>(op, [&](auto &kernel) {
                        core::detail::batch_range<Rank>(kernel, begin, end,
                                                        views...);
                    });
                },
                src, dest, rest...);
        }
    }
#endif
    // Only the eligible split above may enter OpenMP. In particular,
    // accessor exceptions must propagate on the calling thread.
    dispatch_sum_rows<Calc, Src>(op, [&](auto &kernel) {
        core::detail::batch_impl_native<brank, false>(kernel, src, dest,
                                                      rest...);
    });
}

// A value-returning accessor may perform a read just by being called.
// A masked snapshot must therefore test the mask before accessing the input.
template <typename Rows, std::size_t N>
constexpr void snapshot_sum_rows(const Rows &rows, const auto &selection,
                                 const sum_plan<N> &plan, auto &&run) {
    using value_t = typename Rows::value_type;
    using shape_t = typename Rows::extents_type;
    core::detail::with_snapshot_storage<value_t, true>(
        rows.extents(), [&](auto *p) {
            const core::mdspan<value_t, shape_t> tmp(p, rows.extents());
            const auto masks = core::broadcast_to(selection, rows.extents());
            core::detail::batch_impl<core::Backend::NATIVE, Rows::rank() - N>(
                [&](const auto &in, const auto &out, const auto &mask) {
                    const sum_slice src(in, plan);
                    const sum_slice dst(out, plan);
                    const sum_slice use(mask, plan);
                    const auto n = core::extents_size(in.extents());
                    for (std::size_t i = 0; i < n; ++i) {
                        if (core::detail::where_enabled(use[i])) {
                            dst[i] = src[i];
                        }
                    }
                },
                rows, tmp, masks);
            run(tmp);
        });
}

template <class calc_t, bool keepdims, core::Backend backend,
          core::AliasMode policy, bool fresh, std::size_t Leaf, class view_t,
          class mask_t, class initial_t>
constexpr void sum_into(auto &result, auto dims, const view_t &values,
                        const mask_t &mask, const initial_t &initial) {
    constexpr auto rank = view_t::rank();
    constexpr auto reduced = core::detail::reduction_axes<rank, true>(dims);
    using dest_t = decltype(core::to_mdspan(result));
    constexpr bool integer_rows =
        core::integral_c<calc_t> &&
        core::integral_c<typename view_t::value_type> && rank > 0 &&
        reduced.size() == 1 && reduced[0] == rank - 1 &&
        detail::direct_sum_operand<view_t> &&
        detail::direct_sum_operand<mask_t> &&
        detail::direct_sum_operand<decltype(core::to_const_mdspan(initial))> &&
        detail::direct_sum_operand<dest_t> && dest_t::is_always_unique();

    constexpr auto setup = detail::reduction_setup(backend);
    const auto reduce_slices = [&](auto &sums) {
        // Seed after staging. Empty or fully masked sums use zero.
        detail::reduce_numeric<keepdims, backend, policy>(
            [&] {
                if constexpr (core::nullopt_t_c<initial_t>) {
                    mdtensor::fill(exec::default_policy.on<setup>(), sums,
                                   calc_t{0});
                } else {
                    static_cast<void>(mdtensor::full<calc_t>(
                        exec::default_policy.on<setup>(),
                        core::to_mdspan(sums).extents(), initial,
                        mdtensor::with_alias_mode<policy>(sums)));
                }
            },
            [](const auto &value, auto &sum, const auto &selected) {
                if (core::detail::where_enabled(selected)) {
                    ufunc::add_ufunc<calc_t>(
                        static_cast<typename view_t::value_type>(value), sum,
                        sum, std::nullopt);
                }
            },
            dims, values, sums, mask);
    };

    // Keep the existing traversal for transposes and column-major input.
    // A sliced or padded view can still have contiguous rows.
    if constexpr (integer_rows && !core::is_always_c_contiguous<view_t>()) {
        if (!values.empty() && values.stride(rank - 1) != 1) {
            detail::with_accumulator<calc_t, setup>(result, reduce_slices);
            return;
        }
    }
    if constexpr (integer_rows || (core::floating_c<calc_t> && rank > 0 &&
                                   view_t::is_always_strided() &&
                                   mask_t::is_always_strided())) {
        const auto dest = core::to_mdspan(result);
        const auto seeds = core::to_const_mdspan(initial);
        constexpr bool scalar_seed = decltype(seeds)::rank() == 0;
        calc_t seed{};
        if constexpr (scalar_seed && !core::nullopt_t_c<initial_t>) {
            seed = core::detail::fp_cast<calc_t>(seeds());
        }
        constexpr bool scalar_mask = mask_t::rank() == 0;
        bool skip = values.empty();
        if constexpr (scalar_mask) {
            skip = skip || !core::detail::where_enabled(mask());
        }
        if (skip) {
            // No floating rows to reduce. Avoid a team just to copy seeds.
            constexpr bool direct =
                detail::direct_sum_operand<dest_t> &&
                detail::direct_sum_operand<decltype(seeds)> &&
                dest_t::is_always_unique();
            constexpr auto init = !direct        ? core::Backend::NATIVE
                                  : integer_rows ? backend
                                                 : setup;
            if constexpr (scalar_seed) {
                // An empty reduction axis can leave a nonempty output.
                mdtensor::fill(exec::default_policy.on<init>(), result, seed);
            } else {
                static_cast<void>(mdtensor::full<calc_t>(
                    exec::default_policy.on<init>(), dest.extents(), seeds,
                    mdtensor::with_alias_mode<policy>(dest)));
            }
            return;
        }

        // Keep the reduced axes together for batching. Pad the mask with
        // singleton axes only, keeping its snapshot proportional to the mask.
        const auto rows = detail::reduction_rows<reduced>(values);
        const auto selection = [&] {
            if constexpr (scalar_mask) {
                return core::to_const_mdspan(std::nullopt);
            } else {
                using leading = std::make_index_sequence<rank - mask_t::rank()>;
                return detail::reduction_rows<reduced>(
                    core::expand_dims(mask, leading{}));
            }
        }();
        const auto plan = [&] {
            if constexpr (integer_rows) {
                return detail::integer_sum_plan{};
            } else {
                constexpr bool convert =
                    !std::is_same_v<typename view_t::value_type, calc_t>;
                return detail::sum_plan(values, mask, reduced, convert);
            }
        }();
        const auto out_rows =
            detail::reduction_batch_view<keepdims, reduced>(dest);
        const auto run = [&](const auto &src, const auto &use) {
            const auto masks = core::broadcast_to(use, src.extents());
            constexpr auto brank = rank - reduced.size();
            if constexpr (scalar_seed) {
                detail::sum_batch<calc_t, backend, brank, integer_rows>(
                    [seed, plan]<bool protect>(const auto &row, auto &out,
                                               const auto &selected) {
                        using storage_t = typename dest_t::value_type;
                        out = core::detail::fp_cast<storage_t>(
                            detail::sum_row<scalar_mask, protect, Leaf>(
                                row, selected, seed, plan));
                    },
                    src, out_rows, masks);
            } else {
                // Stage the seed in its own shape before broadcasting. Unlike
                // the input, it is read even for completely masked rows.
                const auto seeded = [&](const auto &init, const auto &) {
                    const auto starts =
                        detail::reduction_batch_view<keepdims, reduced>(
                            core::broadcast_to(init, dest.extents()));
                    detail::sum_batch<calc_t, backend, brank, integer_rows>(
                        [plan]<bool protect>(const auto &row, auto &out,
                                             const auto &selected,
                                             const auto &start) {
                            using storage_t = typename dest_t::value_type;
                            out = core::detail::fp_cast<storage_t>(
                                detail::sum_row<scalar_mask, protect, Leaf>(
                                    row, selected,
                                    core::detail::fp_cast<calc_t>(start),
                                    plan));
                        },
                        src, out_rows, masks, starts);
                };
                core::detail::with_safe_ios<false, policy>(
                    std::integer_sequence<bool, true, false>{}, seeded, seeds,
                    dest);
            }
        };

        if constexpr (policy == core::AliasMode::NO_ALIAS ||
                      (policy == core::AliasMode::AUTO &&
                       (reduced.size() == rank || fresh))) {
            // Fresh storage or a single write following the final read.
            run(rows, selection);
        } else if constexpr (!core::detail::direct_view<decltype(rows)> &&
                             !scalar_mask) {
            const auto stage = [&](const auto &, const auto &use) {
                detail::snapshot_sum_rows(
                    rows, use, plan, [&](const auto &src) { run(src, use); });
            };
            core::detail::with_safe_ios<false, policy>(
                std::integer_sequence<bool, false, true>{}, stage, dest,
                selection);
        } else {
            const auto staged = [&](const auto &src, const auto &,
                                    const auto &use) { run(src, use); };
            core::detail::with_safe_ios<false, policy, true>(
                std::integer_sequence<bool, true, false, true>{}, staged, rows,
                dest, selection);
        }
    } else {
        detail::with_accumulator<calc_t, setup>(result, reduce_slices);
    }
}

} // namespace detail

template <typename dtype = void, bool keepdims = false, core::policy_c P,
          std::integral axes_t, axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(P, const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::ufunc_dtype_c<dtype> &&
             core::ufunc_output_c<
                 out_t, detail::sum_accumulator_t<dtype, decltype(in)>> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t, initial_t>)
{
    using calc_t = detail::sum_accumulator_t<dtype, decltype(in)>;
    const auto values = core::to_const_mdspan(in);
    const auto mask = core::to_const_mdspan(where);
    constexpr auto policy = core::detail::checked_input_policy<
        core::alias_mode_v<out_t>, core::nullopt_t_c<out_t>, decltype(values),
        decltype(mask), decltype(core::to_const_mdspan(initial))>;
    auto result = detail::reduction_result<calc_t, keepdims>(
        core::forward_output<out_t>(out), dims, values, mask, initial);
    if (core::to_mdspan(result).empty())
        return result;

    constexpr auto leaf = [] {
        using value_t = typename decltype(values)::value_type;
        if constexpr (core::detail::binary_float<calc_t> &&
                      std::same_as<calc_t, value_t> &&
                      detail::direct_sum_operand<decltype(values)> &&
                      core::is_always_c_contiguous<decltype(values)>() &&
                      core::nullopt_t_c<initial_t> &&
                      core::nullopt_t_c<where_t>)
            return detail::sum_leaf_size<P::accuracy>;
        else
            return detail::sum_block_size;
    }();
    // Staging a custom seed must not turn an ordered sum into a team
    // launch. Decide eligibility from the original operand.
    constexpr auto backend =
        detail::direct_sum_operand<decltype(core::to_const_mdspan(initial))>
            ? P::backend
            : core::Backend::NATIVE;
    detail::with_reduction_inputs<calc_t, false>(
        values, mask, initial,
        [&](const auto &src, const auto &use, const auto &seed) {
            detail::sum_into<calc_t, keepdims, backend, policy,
                             core::nullopt_t_c<out_t>, leaf>(result, dims, src,
                                                             use, seed);
        });
    return result;
}

template <typename dtype = void, core::policy_c P,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype>)
[[nodiscard]] constexpr auto sum(P execution,
                                 const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::sum<dtype>(execution, in, axes<>{}, std::nullopt, initial,
                                where);
}

template <typename dtype = void, bool keepdims = false, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::ufunc_dtype_c<dtype> &&
             core::ufunc_output_c<
                 out_t, detail::sum_accumulator_t<dtype, decltype(in)>> &&
             core::reduction_shape_c<decltype(in), decltype(dims), keepdims,
                                     out_t, where_t, initial_t>)
{
    return mdtensor::sum<dtype, keepdims>(exec::default_policy, in, dims,
                                          std::forward<out_t>(out), initial,
                                          where);
}

template <typename dtype = void, typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype>)
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires core::reduction_shape_c<decltype(in), axes<>, false,
                                     std::nullopt_t, where_t, initial_t>
{
    return mdtensor::sum<dtype>(exec::default_policy, in, axes<>{},
                                std::nullopt, initial, where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/sum.hpp
//BEGIN_FILE_INCLUDE: mdtensor/math/tan.hpp
/**
 * @file
 * @brief Element-wise tangent utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>


namespace mdtensor {
namespace ufunc {

template <core::floating_c calc_t>
constexpr void
tan_ufunc(const core::arithmetic_c auto &in, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto x = core::detail::fp_cast<calc_t>(in);
    // For a subnormal argument the cubic correction is below half an ulp.
    core::detail::store_result(out,
                               core::detail::subnormal(x) ? x : std::tan(x));
}

} // namespace ufunc

template <core::floating_ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto tan(P, const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    using calc_t = core::floating_calc_type_t<dtype, decltype(in)>;
    return core::detail::apply_elementwise<calc_t, P::backend>(
        [](auto &&...elems) { ufunc::tan_ufunc<calc_t>(elems...); },
        std::forward<out_t>(out), where, in);
}

template <core::floating_ufunc_dtype_c dtype = void,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto tan(const core::arithmetic_tensor_c auto &in,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_output_c<
        out_t, core::floating_calc_type_t<dtype, decltype(in)>>
{
    return mdtensor::tan<dtype>(exec::default_policy, in,
                                std::forward<out_t>(out), where);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/math/tan.hpp
//END_FILE_INCLUDE: mdtensor/math/math.hpp
//BEGIN_FILE_INCLUDE: mdtensor/random/random.hpp
/**
 * @file
 * @brief Random distribution header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/random/generator/generator.hpp
/**
 * @file
 * @brief Random generator header aggregator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/random/generator/splitmix64.hpp
/**
 * @file
 * @brief SplitMix64 random number generator for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <cstdint>

namespace mdtensor::random::generator {

class SplitMix64 {
  public:
    using result_type = std::uint64_t;

  public:
    constexpr explicit SplitMix64(result_type seed) noexcept : state_(seed) {}

  public:
    [[nodiscard]] constexpr result_type operator()() noexcept {
        // https://rosettacode.org/wiki/Pseudo-random_numbers/Splitmix64

        result_type z = (state_ += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;

        return z ^ (z >> 31);
    }

  private:
    result_type state_;
};

} // namespace mdtensor::random::generator
//END_FILE_INCLUDE: mdtensor/random/generator/splitmix64.hpp
//BEGIN_FILE_INCLUDE: mdtensor/random/generator/wrapper.hpp
/**
 * @file
 * @brief Random number generator engine wrapper for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace mdtensor::random::generator {

template <typename EngineType = std::mt19937_64> class EngineWrapper {
  public:
    using engine_t = std::remove_cvref_t<EngineType>;
    using base_t = typename engine_t::result_type;

  public:
    constexpr explicit EngineWrapper() : engine_(engine_t{}) {}
    constexpr explicit EngineWrapper(const base_t seed)
        : engine_(engine_t{seed}) {}

  public:
    [[nodiscard]] constexpr auto operator()() { return engine_(); }

  private:
    static constexpr base_t lower = [] {
        if constexpr (std::uniform_random_bit_generator<engine_t>) {
            return engine_t::min();
        } else {
            return base_t{0};
        }
    }();

    static constexpr base_t span = [] {
        if constexpr (std::uniform_random_bit_generator<engine_t>) {
            return static_cast<base_t>(engine_t::max() - lower);
        } else {
            return std::numeric_limits<base_t>::max();
        }
    }();

  public:
    static constexpr std::size_t bits_per_draw = []() -> std::size_t {
        if constexpr (span == std::numeric_limits<base_t>::max()) {
            return std::numeric_limits<base_t>::digits;
        } else {
            return std::bit_width(static_cast<base_t>(span + 1)) - 1;
        }
    }();

    // Reject the tail above the largest complete power-of-two range.
    [[nodiscard]] constexpr base_t draw_bits() {
        constexpr auto limit =
            std::numeric_limits<base_t>::max() >>
            (std::numeric_limits<base_t>::digits - bits_per_draw);

        auto value = static_cast<base_t>((*this)() - lower);

        if constexpr (span > limit) {
            while (value > limit) {
                value = static_cast<base_t>((*this)() - lower);
            }
        }

        return value;
    }

    template <std::integral value_t> [[nodiscard]] constexpr value_t get() {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::same_as<int_t, bool>) {
            return (draw_bits() >> (bits_per_draw - 1)) != 0;

        } else {
            using uint_t = std::make_unsigned_t<int_t>;
            constexpr std::size_t width = std::numeric_limits<uint_t>::digits;

            if constexpr (bits_per_draw >= width) {
                const auto bits = draw_bits() >> (bits_per_draw - width);
                return from_ordered_unsigned<int_t>(static_cast<uint_t>(bits));

            } else {
                uint_t bits = 0;
                for (std::size_t shift = 0; shift < width;
                     shift += bits_per_draw) {
                    bits |= static_cast<uint_t>(draw_bits()) << shift;
                }
                return from_ordered_unsigned<int_t>(bits);
            }
        }
    }

    template <std::unsigned_integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t bound) {
        using uint_t = std::remove_cvref_t<value_t>;

        if (bound == 0) {
            throw std::invalid_argument("Bound must be positive");

        } else if constexpr (std::same_as<uint_t, bool>) {
            return false; // [0, true) contains only false.

        } else {
            const uint_t thold = static_cast<uint_t>(uint_t{0} - bound) % bound;

            while (true) {
                const uint_t value = get<uint_t>();

                if (value >= thold) {
                    return value % bound;
                }
            }
        }
    }

    template <std::integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t low,
                                                const value_t high) {
        if (low >= high) {
            throw std::invalid_argument("get_bounded requires low < high");
        }
        return get_closed(low, static_cast<value_t>(high - 1));
    }

    // A closed interval also represents [low, max()+1) without narrowing
    // the exclusive upper bound or needing an integer wider than uint64_t.
    template <std::integral T>
    [[nodiscard]] constexpr T get_closed(T low, T high) {
        if (low > high) {
            throw std::invalid_argument("get_closed requires low <= high");
        }
        if constexpr (std::same_as<T, bool>) {
            return low == high ? low : get<bool>();
        } else {
            using U = std::make_unsigned_t<T>;
            const U first = to_ordered_unsigned(low);
            const U last = to_ordered_unsigned(high);
            const U count = static_cast<U>(last - first + U{1});
            if (count == 0) {
                return get<T>(); // Width is exactly 2^digits.
            }
            return from_ordered_unsigned<T>(
                static_cast<U>(first + get_bounded<U>(count)));
        }
    }

  private:
    template <std::integral value_t>
    [[nodiscard]] static constexpr std::make_unsigned_t<value_t>
    to_ordered_unsigned(const value_t value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < sint_t{0}) {
                return static_cast<uint_t>(
                    value - std::numeric_limits<sint_t>::lowest());
            }

            return static_cast<uint_t>(begin + static_cast<uint_t>(value));
        }
    }

    template <std::integral value_t>
    [[nodiscard]] static constexpr auto
    from_ordered_unsigned(const std::make_unsigned_t<value_t> value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < begin) {
                return static_cast<sint_t>(
                    std::numeric_limits<sint_t>::lowest() +
                    static_cast<sint_t>(value));

            } else {
                return static_cast<sint_t>(value - begin);
            }
        }
    }

  private:
    engine_t engine_;
};

} // namespace mdtensor::random::generator
//END_FILE_INCLUDE: mdtensor/random/generator/wrapper.hpp
//END_FILE_INCLUDE: mdtensor/random/generator/generator.hpp

//BEGIN_FILE_INCLUDE: mdtensor/random/rand.hpp
/**
 * @file
 * @brief Random number generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/random/randint.hpp
/**
 * @file
 * @brief Random integer generation utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <array>
#include <random>
#include <stdexcept>
#include <tuple>

//BEGIN_FILE_INCLUDE: mdtensor/random/seed.hpp
/**
 * @file
 * @brief Random seed utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <random>


namespace mdtensor::random {

struct seed_t {
  public:
    using value_t = std::uint64_t;

  public:
    value_t value;
};

namespace detail {

// Preserve the engine's seed convention. For a narrower unsigned result
// type, initialization uses the low bits of the public 64-bit seed.
template <typename Engine>
[[nodiscard]] constexpr auto seeded_engine(seed_t seed) {
    using wrapper = generator::EngineWrapper<Engine>;
    return wrapper{static_cast<typename wrapper::base_t>(seed.value)};
}

} // namespace detail

[[nodiscard]] inline seed_t make_random_seed() {
    auto engine = generator::EngineWrapper<std::random_device>{};

    return seed_t{engine.template get<typename seed_t::value_t>()};
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: mdtensor/random/seed.hpp

namespace mdtensor::random {

using default_random_engine_t = std::mt19937_64;

namespace detail {

// Store the last drawable value. Check the original bound before narrowing
// so that, for example, uint8_t can draw from [255, 256).
template <std::integral T, bool upper>
[[nodiscard]] constexpr T randint_bound(core::arithmetic_c auto x) {
    using limits = std::numeric_limits<T>;
    if constexpr (core::integral_c<decltype(x)>) {
        if constexpr (upper) {
            if (core::cmp_greater(x, limits::max()) &&
                static_cast<std::uintmax_t>(x) - 1 ==
                    static_cast<std::uintmax_t>(limits::max())) {
                return limits::max();
            }
        }
        if (core::cmp_less(x, limits::lowest()) ||
            core::cmp_greater(x, limits::max())) {
            throw std::invalid_argument("randint bound is outside dtype range");
        }
    } else {
        if constexpr (upper) {
            constexpr auto end = core::integer_limit_v<T, decltype(x)>;
            if (x >= end && x - end < 1 && (!core::bool_c<T> || x == end)) {
                return limits::max();
            }
        }
        if (!core::integer_castable<T>(x) ||
            (core::bool_c<T> && core::detail::truth(x) && x != 1)) {
            throw std::invalid_argument("Invalid floating randint bound");
        }
    }

    const T value = static_cast<T>(x);
    if constexpr (upper) {
        if (value == limits::lowest()) {
            throw std::invalid_argument("randint upper bound is too small");
        }
        return static_cast<T>(value - 1);
    } else {
        return value;
    }
}

template <std::integral T>
[[nodiscard]] constexpr auto randint_interval(const auto &low,
                                              const auto &high) {
    const auto bounds = [](auto start, auto stop) {
        return std::pair{randint_bound<T, false>(start),
                         randint_bound<T, true>(stop)};
    };
    if constexpr (core::nullopt_t_c<decltype(high)>) {
        return bounds(0, low);
    } else if constexpr (core::nullopt_t_c<decltype(low)>) {
        return bounds(std::numeric_limits<T>::lowest(), high);
    } else {
        return bounds(low, high);
    }
}

} // namespace detail

namespace ufunc {

template <typename dtype = void>
constexpr void randint_ufunc(core::integral_c auto &&out, auto &&low,
                             auto &&high, auto &&engine) {
    using calc_t =
        core::calc_type_t<dtype, decltype(out), decltype(low), decltype(high)>;

    if constexpr (core::nullopt_t_c<decltype(low)> &&
                  core::nullopt_t_c<decltype(high)>) {
        out = engine.template get<calc_t>();
    } else {
        const auto [first, last] =
            mdtensor::random::detail::randint_interval<calc_t>(low, high);
        out = engine.get_closed(first, last);
    }
}

} // namespace ufunc

namespace detail {

// NumPy 2.3.5 randint consumes the first prod(size) intervals in C
// order when broadcasting the bounds would expand an explicit size.
// Walk the grid without materializing it. Stage overlapping inputs before
// reading the prefix, including when a shifted view is the destination.
template <core::AliasMode Mode, class Grid>
constexpr void randint_prefix(auto &draw, const Grid &grid, auto out,
                              const auto &low, const auto &high) {
    const auto fill = [&](const auto &dst, const auto &lo, const auto &hi) {
        const auto a = core::broadcast_to(lo, grid);
        const auto b = core::broadcast_to(hi, grid);
        std::array<typename Grid::index_type, Grid::rank()> pos{};
        core::batch(
            [&](auto &&value) {
                std::apply([&](auto... i) { draw(value, a(i...), b(i...)); },
                           pos);
                for (auto d = Grid::rank(); d-- > 0;) {
                    if (++pos[d] < grid.extent(d)) {
                        break;
                    }
                    pos[d] = 0;
                }
            },
            dst);
    };
    core::detail::with_safe_ios<false, Mode>(
        std::integer_sequence<bool, false, true, true>{}, fill, out, low, high);
}

template <class T>
concept optional_bound = core::nullopt_t_c<T> || core::readable_operand_c<T>;

} // namespace detail

template <std::integral value_t = int,
          typename EngineType = default_random_engine_t,
          core::shape_c shape_t = core::extents<std::uint8_t>,
          detail::optional_bound low_t = std::nullopt_t,
          detail::optional_bound high_t = std::nullopt_t,
          mdtensor::detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
randint(shape_t &&shape = shape_t{}, low_t &&low = low_t{std::nullopt},
        high_t &&high = high_t{std::nullopt}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds = core::detail::kernel_input(low);
    const auto high_mds = core::detail::kernel_input(high);

    constexpr bool bounded =
        !(core::nullopt_t_c<low_t> && core::nullopt_t_c<high_t>);
    using L = typename decltype(low_mds)::extents_type;
    using H = typename decltype(high_mds)::extents_type;
    const auto size = core::broadcast_extents(core::to_extents(shape));
    using Size = decltype(size);
    constexpr bool infer = Size::rank() == 0;
    // NumPy randint accepts an explicit empty size without inspecting
    // the interval grid. Keep output validation even on this path.
    if constexpr (!infer) {
        if (core::extents_size(size) == 0) {
            return core::resolve_output<value_t>(
                core::forward_output<out_t>(out), size);
        }
    }
    if constexpr (core::always_cannot_broadcast_extents<Size, L, H>()) {
        throw std::invalid_argument("Incompatible randint size");
    } else {
        const auto grid = core::broadcast_extents(size, low_mds.extents(),
                                                  high_mds.extents());
        const auto result = [&] {
            if constexpr (infer)
                return grid;
            else
                return size;
        }();
        if (!infer && core::extents_size(grid) == 0) {
            throw std::invalid_argument("Empty randint interval grid");
        }

        if constexpr (!core::nullopt_t_c<out_t>)
            core::assert_same_extents(core::to_mdspan(out).extents(), result);

        const auto generate = [&](const auto &lo_view, const auto &hi_view) {
            // Validate the broadcast grid before writing any output.
            if constexpr (bounded) {
                const auto valid = [](const auto &lo, const auto &hi) {
                    const auto [first, last] =
                        detail::randint_interval<value_t>(lo, hi);
                    return first <= last;
                };
                if (!core::batch_while(valid, lo_view, hi_view)) {
                    throw std::invalid_argument("randint requires low < high");
                }
            }

            auto out_md = core::resolve_output<value_t>(
                core::forward_output<out_t>(out), result);
            auto engine = detail::seeded_engine<EngineType>(seed);
            const auto draw = [&](auto &&...elems) {
                ufunc::randint_ufunc<value_t>(
                    std::forward<decltype(elems)>(elems)..., engine);
            };
            constexpr auto mode = core::alias_mode_v<out_t>;
            if constexpr (!core::is_always_different_extents<
                              decltype(result), decltype(grid)>()) {
                if (core::is_same_extents(result, grid)) {
                    core::elementwise_batch<core::Backend::NATIVE, mode>(
                        draw, std::integer_sequence<bool, false, true, true>{},
                        out_md, lo_view, hi_view);
                    return out_md;
                }
            }
            if constexpr (!infer && (L::rank() != 0 || H::rank() != 0)) {
                detail::randint_prefix<mode>(
                    draw, grid, core::to_mdspan(out_md), lo_view, hi_view);
            }
            return out_md;
        };
        return core::detail::with_stable_inputs(low_mds, high_mds, generate);
    }
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: mdtensor/random/randint.hpp

namespace mdtensor::random {
namespace ufunc {
namespace detail {

template <std::floating_point calc_t>
[[nodiscard]] constexpr calc_t pow2_neg(std::size_t bits) noexcept {
    calc_t result = calc_t{1};

    for (std::size_t i = 0; i < bits; i++) {
        result *= calc_t{0.5};
    }

    return result;
}

} // namespace detail

template <typename dtype = void>
constexpr void rand_ufunc(core::arithmetic_c auto &&out, auto &&engine) {
    using wrapper_t = std::remove_cvref_t<decltype(engine)>;
    using base_t = typename wrapper_t::base_t;

    static_assert(std::unsigned_integral<base_t>,
                  "rand_ufunc requires an unsigned integral engine result.");

    using calc_t = core::floating_calc_type_t<dtype, decltype(out)>;

    constexpr std::size_t base_bits = wrapper_t::bits_per_draw;
    constexpr std::size_t value_bits = std::numeric_limits<calc_t>::digits;

    if constexpr (value_bits <= base_bits) {
        const base_t bits = engine.draw_bits() >> (base_bits - value_bits);
        out = static_cast<calc_t>(bits) * detail::pow2_neg<calc_t>(value_bits);

    } else {
        calc_t result = 0;
        calc_t scale = 1;

        std::size_t remaining = value_bits;

        while (remaining > 0) {
            const std::size_t take =
                remaining < base_bits ? remaining : base_bits;

            const base_t base = engine.draw_bits() >> (base_bits - take);

            scale *= detail::pow2_neg<calc_t>(take);
            result += static_cast<calc_t>(base) * scale;

            remaining -= take;
        }

        out = result;
    }
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          core::shape_c shape_t = core::extents<std::uint8_t>,
          mdtensor::detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto rand(shape_t &&shape = shape_t{},
                                  out_t &&out = out_t{std::nullopt},
                                  const seed_t seed = make_random_seed()) {
    auto out_md = core::resolve_output<value_t>(
        core::forward_output<out_t>(out),
        core::to_extents(std::forward<decltype(shape)>(shape)));

    auto engine = detail::seeded_engine<EngineType>(seed);

    core::batch<core::Backend::NATIVE>(
        [&](auto &&...elems) {
            ufunc::rand_ufunc<value_t>(std::forward<decltype(elems)>(elems)...,
                                       engine);
        },
        out_md);

    return out_md;
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: mdtensor/random/rand.hpp
//BEGIN_FILE_INCLUDE: mdtensor/random/uniform.hpp
/**
 * @file
 * @brief Uniform random distribution utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor::random {
namespace ufunc {

namespace detail {

// Scalar bounds are shared by all draws. Choose the arithmetic once
// for the interval, and keep the ordinary generator loop branch-free.
template <std::floating_point F>
constexpr void with_uniform_interval(auto low, auto high, auto run) {
    const auto a = core::detail::fp_cast<F>(low);
    const auto b = core::detail::fp_cast<F>(high);
    if constexpr (core::detail::binary_float<F>) {
        // Nonzero draws have at most digits bits after the binary point.
        constexpr auto limit = std::numeric_limits<F>::min() * F{0x1p64};
        using core::detail::fp_magnitude;
        if (!std::is_constant_evaluated() &&
            fp_magnitude(a) < fp_magnitude(limit) &&
            (core::detail::subnormal(a) ||
             fp_magnitude(b) < fp_magnitude(limit))) {
            const auto width = core::detail::fp_sum(b, -a);
            run([=](F sample) {
                return core::detail::fp_sum(
                    a, core::detail::fp_product(width, sample));
            });
            return;
        }
    }
    const auto width = b - a;
    run([=](F sample) { return a + width * sample; });
}

template <std::floating_point F>
constexpr void uniform_draw(auto &&out, auto &engine, const auto &interval) {
    F sample{};
    rand_ufunc<F>(sample, engine);
    using dst_t = std::remove_cvref_t<decltype(out)>;
    out = core::detail::fp_cast<dst_t>(interval(sample));
}

} // namespace detail

template <typename dtype = void>
constexpr void uniform_ufunc(core::arithmetic_c auto &&out,
                             core::arithmetic_c auto &&low,
                             core::arithmetic_c auto &&high, auto &&engine) {
    using calc_t = core::floating_calc_type_t<dtype, decltype(out),
                                              decltype(low), decltype(high)>;

    // Either bound can be the output element itself.
    detail::with_uniform_interval<calc_t>(low, high, [&](auto interval) {
        detail::uniform_draw<calc_t>(out, engine, interval);
    });
}

} // namespace ufunc

template <std::floating_point value_t = double,
          typename EngineType = default_random_engine_t,
          core::shape_c shape_t = core::extents<std::uint8_t>,
          core::readable_operand_c low_t = value_t,
          core::readable_operand_c high_t = value_t,
          mdtensor::detail::generator_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto
uniform(shape_t &&shape = shape_t{}, low_t &&low = low_t{0},
        high_t &&high = high_t{1}, out_t &&out = out_t{std::nullopt},
        const seed_t seed = make_random_seed()) {
    const auto low_mds = core::detail::kernel_input(low);
    const auto high_mds = core::detail::kernel_input(high);

    // Rank zero is the existing omitted-size sentinel. An explicit
    // size must be the output shape, even along singleton dimensions.
    const auto size = core::to_extents(shape);
    const auto grid =
        core::broadcast_extents(size, low_mds.extents(), high_mds.extents());
    if constexpr (decltype(size)::rank() != 0) {
        if (!core::is_same_extents(size, grid)) {
            throw std::invalid_argument("uniform bounds expand the size");
        }
    }

    // The validated size fixes singleton axes even when a dynamic
    // bound can broadcast. Retain stronger static information from the
    // grid for dynamic size axes, as well as its widened index type.
    const auto result = [&] {
        using Size = decltype(size);
        using Grid = decltype(grid);
        if constexpr (Size::rank() == 0) {
            return grid;
        } else if constexpr (Size::rank() != Grid::rank()) {
            // A higher-rank bound has already failed the size check.
            return size;
        } else {
            return [&]<std::size_t... I>(std::index_sequence<I...>) {
                return core::extents<typename Grid::index_type,
                                     (Size::static_extent(I) == core::dyn
                                          ? Grid::static_extent(I)
                                          : Size::static_extent(I))...>{
                    size.extent(I)...};
            }(std::make_index_sequence<Size::rank()>{});
        }
    }();
    if constexpr (!core::nullopt_t_c<out_t>)
        core::assert_same_extents(core::to_mdspan(out).extents(), result);

    // A finite pair can still have a nonrepresentable interval width.
    const auto valid = [](const auto &lo, const auto &hi) {
        const auto fits = [](auto x) {
            if constexpr (core::floating_c<decltype(x)>) {
                using limits = std::numeric_limits<value_t>;
                return core::is_finite_value(x) && x >= limits::lowest() &&
                       x <= limits::max();
            } else {
                return true;
            }
        };
        if (!fits(lo) || !fits(hi) || core::cmp_greater(lo, hi)) {
            return false;
        }
        const auto a = core::detail::fp_cast<value_t>(lo);
        const auto b = core::detail::fp_cast<value_t>(hi);
        return core::is_finite_value(static_cast<value_t>(b - a));
    };
    const auto generate = [&](const auto &first_view, const auto &last_view) {
        if (!core::batch_while(valid, first_view, last_view)) {
            throw std::invalid_argument(
                "uniform requires a finite nonnegative range");
        }

        auto out_md = core::resolve_output<value_t>(
            core::forward_output<out_t>(out), result);

        // A statically expanding bound has already failed the size check.
        if constexpr (!core::is_always_different_extents<decltype(result),
                                                         decltype(grid)>()) {
            auto engine = detail::seeded_engine<EngineType>(seed);
            if constexpr (decltype(low_mds)::rank() == 0 &&
                          decltype(high_mds)::rank() == 0) {
                ufunc::detail::with_uniform_interval<value_t>(
                    first_view(), last_view(), [&](auto interval) {
                        core::batch(
                            [&](auto &dst) {
                                ufunc::detail::uniform_draw<value_t>(
                                    dst, engine, interval);
                            },
                            out_md);
                    });
            } else {
                constexpr auto mode = core::alias_mode_v<out_t>;
                core::elementwise_batch<core::Backend::NATIVE, mode>(
                    [&](auto &&...elems) {
                        ufunc::uniform_ufunc<value_t>(
                            std::forward<decltype(elems)>(elems)..., engine);
                    },
                    std::integer_sequence<bool, false, true, true>{}, out_md,
                    first_view, last_view);
            }
        }
        return out_md;
    };
    return core::detail::with_stable_inputs(low_mds, high_mds, generate);
}

} // namespace mdtensor::random
//END_FILE_INCLUDE: mdtensor/random/uniform.hpp
//END_FILE_INCLUDE: mdtensor/random/random.hpp
//BEGIN_FILE_INCLUDE: mdtensor/util/util.hpp
/**
 * @file
 * @brief Miscellaneous utility functions for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


//BEGIN_FILE_INCLUDE: mdtensor/util/broadcast_extents.hpp
/**
 * @file
 * @brief Broadcast extents utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */



namespace mdtensor {

template <core::extents_c... ins_t>
[[nodiscard]] constexpr auto broadcast_extents(ins_t &&...ins) {
    return core::broadcast_extents(std::forward<ins_t>(ins)...);
}

} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/util/broadcast_extents.hpp
//BEGIN_FILE_INCLUDE: mdtensor/util/to_string.hpp
/**
 * @file
 * @brief To-string conversion utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */


#include <charconv>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>


namespace mdtensor {
namespace detail {

inline constexpr int numpy_default_precision = 8;

// A library may support scientific output but lack long double input.
// Only a subnormal rendered as zero needs this round-trip check.
template <std::floating_point Wide>
[[nodiscard]] inline bool read_tiny_decimal(const char *first, const char *last,
                                            Wide &value) {
    constexpr auto fmt = std::chars_format::scientific;
    if constexpr (requires { std::from_chars(first, last, value, fmt); }) {
        const auto r = std::from_chars(first, last, value, fmt);
        return r.ec == std::errc{} && r.ptr == last;
    } else {
        // Read only the normal significand in double. Applying the negative
        // exponent in Wide avoids flushing or overflowing the parser.
        double significand{};
        const auto m = std::from_chars(first, last, significand,
                                       std::chars_format::fixed);
        if (m.ec != std::errc{} || m.ptr == last || *m.ptr != 'e')
            return false;
        int exponent{};
        const auto e = std::from_chars(m.ptr + 1, last, exponent);
        if (e.ec != std::errc{} || e.ptr != last)
            return false;
        value = static_cast<Wide>(significand) * std::pow(Wide{10}, exponent);
        return true;
    }
}

template <std::floating_point value_t>
[[nodiscard]] inline std::string floating_value_to_string(const value_t value) {
    if (std::isnan(value)) {
        return "nan";

    } else if (std::isinf(value)) {
        return std::signbit(value) ? "-inf" : "inf";
    }

    const value_t magnitude = std::abs(value);

    /*
     * NumPy-like scalar approximation:
     *
     * - fixed-point:      1e-4 <= |x| < 1e8, including zero
     * - scientific:       0 < |x| < 1e-4 or |x| >= 1e8
     *
     * NumPy's exact choice is array-wide, so mixed arrays may use
     * scientific notation even when an individual value would not.
     */
    const bool use_scientific =
        core::detail::truth(magnitude) &&
        (magnitude < value_t{1e-4} || magnitude >= value_t{1e8});

    const std::chars_format format = use_scientific
                                         ? std::chars_format::scientific
                                         : std::chars_format::fixed;

    std::array<char, 128> buffer{};

    // First obtain the shortest round-trippable representation.
    auto *const begin = buffer.data();
    auto *const end = begin + buffer.size();
    auto [ptr, ec] = std::to_chars(begin, end, value, format);

    // Some standard libraries format a subnormal as zero under DAZ.
    // Where a wider exponent range is available, find the shortest
    // decimal that rounds back to the stored value, up to our digit cap.
    if constexpr (core::detail::binary_float<value_t> &&
                  std::numeric_limits<long double>::min_exponent <
                      std::numeric_limits<value_t>::min_exponent -
                          std::numeric_limits<value_t>::digits) {
        if (core::detail::subnormal(value) && ec == std::errc{} &&
            begin[core::detail::fp_negative(value)] == '0') {
            const auto wide = core::detail::fp_cast<long double>(value);
            for (int digits = 0; digits <= numpy_default_precision; ++digits) {
                const auto r = std::to_chars(begin, end, wide, format, digits);
                ptr = r.ptr;
                ec = r.ec;
                if (ec != std::errc{} || digits == numpy_default_precision)
                    break;
                long double parsed{};
                if (read_tiny_decimal(begin, ptr, parsed) &&
                    core::cmp_equal(core::detail::fp_cast<value_t>(parsed),
                                    value))
                    break;
            }
        }
    }

    if (ec != std::errc{}) {
        throw std::runtime_error(
            "Failed to convert floating-point value to string.");
    }

    std::string text(buffer.data(), ptr);

    const auto fractional_digits = [](const std::string &str) -> std::size_t {
        const std::size_t exponent_pos = str.find_first_of("eE");

        const std::size_t mantissa_end =
            exponent_pos == std::string::npos ? str.size() : exponent_pos;

        const std::size_t decimal_pos = str.find('.');

        if (decimal_pos == std::string::npos || decimal_pos >= mantissa_end) {
            return 0;
        }

        return mantissa_end - decimal_pos - 1;
    };

    // NumPy default: at most 8 fractional digits.
    if (fractional_digits(text) >
        static_cast<std::size_t>(numpy_default_precision)) {
        auto [rounded_ptr, rounded_ec] =
            std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                          format, numpy_default_precision);

        if (rounded_ec != std::errc{}) {
            throw std::runtime_error(
                "Failed to convert floating-point value to string.");
        }

        text.assign(buffer.data(), rounded_ptr);
    }

    // Remove unnecessary trailing zeros, but preserve the decimal point.
    const std::size_t exponent_pos = text.find_first_of("eE");

    const std::size_t mantissa_end =
        exponent_pos == std::string::npos ? text.size() : exponent_pos;

    const std::size_t decimal_pos = text.find('.');

    if (decimal_pos == std::string::npos || decimal_pos >= mantissa_end) {
        // "21"     -> "21."
        // "1e+08"  -> "1.e+08"
        text.insert(mantissa_end, 1, '.');

    } else {
        std::size_t trim_end = mantissa_end;

        while (trim_end > decimal_pos + 1 && text[trim_end - 1] == '0') {
            --trim_end;
        }

        // Decimal point itself is intentionally retained.
        text.erase(trim_end, mantissa_end - trim_end);
    }

    return text;
}

template <core::arithmetic_c value_t>
[[nodiscard]] inline std::string value_to_string(const value_t &value) {
    using base_t = std::remove_cvref_t<value_t>;

    if constexpr (std::same_as<base_t, bool>) {
        return value ? "true" : "false";

    } else if constexpr (std::is_integral_v<base_t>) {
        if constexpr (std::is_signed_v<base_t>) {
            return std::to_string(static_cast<long long>(value));

        } else {
            return std::to_string(static_cast<unsigned long long>(value));
        }

    } else if constexpr (std::is_floating_point_v<base_t>) {
        return floating_value_to_string(value);
    }
}

template <typename value_t>
[[nodiscard]] inline std::string
value_to_string(const std::optional<value_t> &value) {
    if (!value.has_value()) {
        return "nullopt";
    }

    return value_to_string(*value);
}

} // namespace detail

template <core::extents_c exts_t>
[[nodiscard]] inline std::string to_string(exts_t &&exts) {
    using base_t = std::remove_cvref_t<exts_t>;

    std::string str = "(";

    for (std::size_t i = 0; i < base_t::rank(); i++) {
        if (i != 0) {
            str += ", ";
        }

        str += std::to_string(exts.extent(i));
    }

    if constexpr (base_t::rank() == 1) {
        str += ",";
    }

    return str + ")";
}

template <typename in_t>
    requires(!core::extents_c<in_t>)
[[nodiscard]] inline std::string to_string(in_t &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<in_t>(in));
    using in_mds_t = std::remove_cvref_t<decltype(in_mds)>;

    std::string str = "[";

    if constexpr (in_mds_t::rank() == 0) {
        if constexpr (requires { detail::value_to_string(in_mds()); }) {
            return detail::value_to_string(in_mds());

        } else {
            return "NOT_STRING_CONVERTIBLE";
        }

    } else {
        using index_t = typename in_mds_t::index_type;

        for (index_t i = 0; i < in_mds.extent(0); i++) {
            if (i != 0) {
                str += ", ";
            }

            str += to_string(core::submdspan_from_left(in_mds, i));
        }
    }

    return str + "]";
}

namespace operators {

template <typename in_t>
    requires(core::md_c<in_t> || core::extents_c<in_t>)
inline std::ostream &operator<<(std::ostream &os, const in_t &in) {
    return os << mdtensor::to_string(in);
}

} // namespace operators
} // namespace mdtensor
//END_FILE_INCLUDE: mdtensor/util/to_string.hpp
//END_FILE_INCLUDE: mdtensor/util/util.hpp
//END_FILE_INCLUDE: mdtensor/mdtensor.hpp
#endif // MDTENSOR_SINGLE_HEADER_INCLUDE_GUARD_
