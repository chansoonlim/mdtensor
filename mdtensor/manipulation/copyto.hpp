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

#include "../core/base/checked_cast.hpp"
#include "../core/base/floating.hpp"
#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <typename dtype = void>
constexpr void copyto_ufunc(auto &&dst, auto &&src, auto &&where) {
    if constexpr (!core::nullopt_t_c<decltype(where)>) {
        if (!core::detail::truth(where))
            return;
    }
    using target = std::conditional_t<std::is_void_v<dtype>,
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

    constexpr auto extra = Src::rank() - std::min(Src::rank(), Dst::rank());
    const auto in = [&]<std::size_t... I>(std::index_sequence<I...>) {
        if constexpr (extra == 0)
            return src_mds;
        else
            return core::submdspan_from_left(src_mds, ((void)I, 0)...);
    }(std::make_index_sequence<extra>{});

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
    if constexpr (preflight && core::integral_c<dtype> && !core::bool_c<dtype> &&
                  core::floating_md_c<decltype(in)>) {
        // Validate selected lanes before writing or starting an OpenMP team.
        // A custom reader or mask can change on access. Stage it once even
        // for noalias, which excludes overlap but does not promise repeatability.
        constexpr auto no_alias = core::AliasMode::NO_ALIAS;
        constexpr bool direct = core::detail::direct_view<decltype(in)> &&
                                 core::detail::direct_view<Mask>;
        constexpr auto stage = policy == no_alias && !direct
                                   ? core::AliasMode::AUTO
                                   : policy;
        const auto run = [&](const auto &out, const auto &values,
                             const auto &selection) {
            if (!core::masked_batch_while<no_alias>(
                    [](typename decltype(in)::value_type v, const auto &) {
                        return core::is_finite_value(v);
                    },
                    std::integer_sequence<bool, true, true>{}, values,
                    selection))
                throw std::invalid_argument("Nonfinite integer conversion");
            core::elementwise_batch<backend, no_alias, true>(
                copy, roles{}, out, values, selection);
        };
        core::detail::with_safe_ios<true, stage, true>(roles{}, run, dst_mds,
                                                      in, mask);
    } else {
        constexpr auto stage =
            core::detail::checked_input_policy<policy, Fresh, decltype(in), Mask>;
        core::elementwise_batch<backend, stage, true>(copy, roles{}, dst_mds,
                                                     in, mask);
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
        mdtensor::copyto<dtype>(exec::default_policy,
                                std::forward<decltype(dst)>(dst),
                                std::forward<decltype(src)>(src),
                                std::forward<where_t>(where));
    }
{
    mdtensor::copyto<dtype>(exec::default_policy,
                            std::forward<decltype(dst)>(dst),
                            std::forward<decltype(src)>(src),
                            std::forward<where_t>(where));
}

} // namespace mdtensor
