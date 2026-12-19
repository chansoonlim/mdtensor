/**
 * @file
 * @brief Vector L2 norm along the last axis (NumPy axis=-1).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cmath>
#include <type_traits>

#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace ufunc {

#if defined(_OPENMP)
// OpenMP statements are not permitted in a C++20 constexpr function on
// Clang. Dispatch here only at runtime for direct, unit-stride vectors.
template <core::floating_c Calc, typename T, typename Index>
inline Calc norm_simd(const T *data, Index n) {
    Calc sum{};
#pragma omp simd reduction(+ : sum)
    for (Index i = 0; i < n; ++i) {
        const auto x = static_cast<Calc>(data[i]);
        sum += x * x;
    }
    return std::sqrt(sum);
}
#endif

template <core::arithmetic_c calc_t,
          core::Backend backend = core::Backend::NATIVE>
[[nodiscard]] constexpr auto norm_ufunc_native(auto &&in) {
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));

    using index_t = typename decltype(in_mds)::index_type;

    calc_t sum = 0;

#if defined(_OPENMP)
    if constexpr (backend == core::Backend::SIMD &&
                  core::detail::direct_view<decltype(in_mds)>) {
        if (!std::is_constant_evaluated() && in_mds.stride(0) == 1) {
            return norm_simd<calc_t>(in_mds.data_handle(), in_mds.extent(0));
        }
    }
#endif

    for (index_t i = 0; i < in_mds.extent(0); i++) {
        const auto x = static_cast<calc_t>(in_mds(i));
        sum += x * x;
    }

    return sqrt(sum);
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto norm(auto &&in,
                                  out_t &&out = out_t{std::nullopt}) {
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
