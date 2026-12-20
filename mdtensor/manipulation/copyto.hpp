/**
 * @file
 * @brief Copy utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <optional>
#include <type_traits>
#include <utility>

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copyto_ufunc(auto &&dst, auto &&src, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!static_cast<bool>(where)) {
            return;
        }
    }

    if constexpr (std::is_void_v<dtype>) {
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

} // namespace detail

template <core::ufunc_dtype_c dtype = void,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
constexpr void copyto(core::ufunc_destination_c auto &&dst,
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
    const auto src_mds =
        core::to_const_mdspan(std::forward<decltype(src)>(src));

    const auto mask = core::to_const_mdspan(where);
    if (!detail::copy_shape<false>(dst_mds.extents(), src_mds.extents(),
                                   mask.extents()))
        throw std::invalid_argument("Incompatible copyto shapes.");
    if (dst_mds.empty())
        return;

    constexpr auto extra = decltype(src_mds)::rank() -
        std::min(decltype(src_mds)::rank(), decltype(dst_mds)::rank());
    const auto in = [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (extra == 0)
            return src_mds;
        else
            return core::submdspan_from_left(src_mds, ((void)I, 0)...);
    }(std::make_index_sequence<extra>{});

    // Copy directly unless an intermediate dtype was explicitly requested.
    // A common dtype could round mixed int64/uint64 through double.
    constexpr auto policy = core::alias_mode_v<decltype(dst), mode>;
    core::elementwise_batch<backend, policy, true>(
        [](auto &&...elems) {
            ufunc::copyto_ufunc<dtype>(std::forward<decltype(elems)>(elems)...);
        },
        std::integer_sequence<bool, false, true, true>{}, dst_mds, in, mask);
}

} // namespace mdtensor
