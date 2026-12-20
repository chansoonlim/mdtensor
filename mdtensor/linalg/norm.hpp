/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

#include "../math/detail/pairwise_sum.hpp"
#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace detail {

// Validate the source before instantiating the eager view conversion.
template <typename T>
concept norm_view_source_c =
    (core::mdspan_c<T> &&
     std::constructible_from<std::remove_cvref_t<T>, T &>) ||
    requires(T &x) { { x.to_mdspan() } -> core::mdspan_c; };

// Check the original destination's lifetime before inspecting its view.
// This preserves lvalue adapters with a to_mdspan() member. Unknown
// lengths are checked at runtime by resolve_broadcasted_output.
template <typename D, typename View, typename Out>
concept norm_inputs_c =
    (std::same_as<D, void> || core::arithmetic_c<D>) &&
    core::arithmetic_md_c<View> && (View::rank() >= 1) &&
    (core::nullopt_t_c<Out> ||
     (core::detail::borrowed_source<Out &&> &&
      (core::arithmetic_c<Out> || norm_view_source_c<Out>) &&
      core::ufunc_assignable_c<core::output_view_t<Out>,
                               factorization_type_t<D, View>> &&
      !core::is_always_different_extents<
          typename core::output_view_t<Out>::extents_type,
          core::slice_extents_from_left_t<View::rank() - 1,
                                          typename View::extents_type>>()));

// Square on access, preserving the view's mapping and accessor. Convert
// before the product so integral inputs never square in the integer type.
template <core::floating_c Calc, typename View> struct norm_squares {
    const View &view;

    [[nodiscard]] constexpr Calc operator[](std::size_t i) const {
        const auto x = static_cast<Calc>(view(i));
        return x * x;
    }
};

} // namespace detail

namespace ufunc {

template <core::floating_c calc_t,
          core::Backend backend = core::Backend::NATIVE>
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
    return sqrt(mdtensor::detail::pairwise_sum<calc_t, small>(squares, 0, n));
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(auto &&in,
                                  out_t &&out = out_t{std::nullopt})
    requires detail::norm_view_source_c<decltype(in)> &&
             detail::norm_inputs_c<dtype, decltype(core::to_mdspan(in)), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    // Promote integers before squaring, including on the SIMD path.
    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_broadcasted_output<calc_t>(
        core::forward_output<out_t>(out), std::index_sequence<1>{},
        core::extents<std::uint8_t>{}, in_mds);

    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    // Reduce one vector at a time even for SIMD. A separate multiply and
    // sum would allocate both a tensor of squares and an initialization mask.
    core::batch<backend, policy>(
        [](auto &&in, auto &&out) {
            out = ufunc::norm_ufunc_native<calc_t, backend>(
                std::forward<decltype(in)>(in));
        },
        std::index_sequence<1, 0>{},
        std::integer_sequence<bool, true, false>{}, in_mds, out_md);

    return out_md;
}

} // namespace mdtensor::linalg
