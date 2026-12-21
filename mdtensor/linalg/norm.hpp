/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

#include "../core/base/floating.hpp"
#include "../math/detail/pairwise_sum.hpp"
#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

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
