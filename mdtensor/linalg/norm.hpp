/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <utility>

#include "../math/detail/pairwise_sum.hpp"
#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace detail {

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
    requires(decltype(core::to_mdspan(in))::rank() >= 1)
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
