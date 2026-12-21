/**
 * @file
 * @brief Element-wise sign utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"
#include "../logic/isnan.hpp"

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
        const int magnitude = core::detail::fp_magnitude(in) != 0;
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
