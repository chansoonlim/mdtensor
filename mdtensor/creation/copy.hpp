/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "../manipulation/copyto.hpp"
#include "detail/arguments.hpp"
#include "empty_like.hpp"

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
