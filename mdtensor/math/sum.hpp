/**
 * @file
 * @brief Sum reduction utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>

#include "../creation/full_like.hpp"
#include "../manipulation/copyto.hpp"
#include "../util/fill.hpp"
#include "add.hpp"

namespace mdtensor {
namespace detail {

// NumPy counts bools in a signed platform integer. Other integer inputs
// keep their sign and at least their own width. Explicit dtypes opt out.
template <typename dtype, typename Input> struct sum_accumulator {
    using value_t = core::calc_type_t<dtype, Input>;
    using platform_t = std::conditional_t<
        std::is_unsigned_v<value_t> && !core::bool_c<value_t>, std::uintptr_t,
        std::intptr_t>;

    using type = std::conditional_t<
        std::is_void_v<dtype> && core::integral_c<value_t> &&
            (core::bool_c<value_t> || sizeof(value_t) < sizeof(platform_t)),
        platform_t, value_t>;
};

template <typename dtype, typename Input>
using sum_accumulator_t = typename sum_accumulator<dtype, Input>::type;

} // namespace detail

template <typename dtype = void, bool keepdims = false,
          core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, typename out_t = std::nullopt_t,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 std::integer_sequence<axes_t, axes...> dims,
                                 out_t &&out = out_t{std::nullopt},
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt)
    requires(core::ufunc_dtype_c<dtype> &&
             core::ufunc_optional_input_c<initial_t> &&
             core::ufunc_optional_input_c<where_t> &&
             core::ufunc_output_c<out_t,
                                  detail::sum_accumulator_t<dtype, decltype(in)>>)
{
    const auto in_mds = core::ufunc_input(in);
    const auto mask = core::ufunc_input(where);

    static_cast<void>(
        core::broadcast_to(mask, core::to_const_mdspan(in_mds).extents()));

    using calc_t = detail::sum_accumulator_t<dtype, decltype(in)>;
    constexpr auto policy = core::alias_mode_v<out_t, mode>;
    auto out_md = core::resolve_reduced_output<calc_t, keepdims>(
        core::forward_output<out_t>(out), dims, core::extents<std::uint8_t>{},
        in_mds);

    // A permitted floating destination can still round integer partial
    // sums (e.g. int64 to double). Convert only the completed result.
    using storage_t = core::calc_type_t<void, decltype(out_md)>;
    if constexpr (core::integral_c<calc_t> && core::floating_c<storage_t> &&
                  std::numeric_limits<calc_t>::digits >
                      std::numeric_limits<storage_t>::digits) {
        const auto sums = sum<calc_t, keepdims, backend, policy>(
            in, dims, std::nullopt, initial, where);
        copyto<void, backend, core::AliasMode::NO_ALIAS>(out_md, sums);
        return out_md;
    }

    auto init = full_like<bool, backend>(out_md, false);
    core::detail::reduce_masked<keepdims, backend, policy>(
        [&] {
            if constexpr (!core::nullopt_t_c<initial_t>) {
                static_cast<void>(full<calc_t, backend, policy>(
                    core::to_mdspan(out_md).extents(), initial, out_md));
                fill<backend>(init, true);
            }
        },
        [](const auto &in_u, auto &out_u, auto &init_u, const auto &where_u) {
            if (core::initialize_ufunc(init_u, where_u)) {
                out_u = static_cast<calc_t>(in_u);
            } else {
                ufunc::add_ufunc<calc_t>(in_u, out_u, out_u, where_u);
            }
        },
        dims, std::integer_sequence<bool, true, false, false, true>{}, in_mds,
        out_md, core::detail::scratch_output{init}, mask);

    // Empty and fully masked slices have the additive identity.
    if constexpr (core::nullopt_t_c<initial_t>) {
        core::detail::batch_slice<backend>(
            [](auto &value, const auto &initialized) {
                if (!initialized) {
                    value = calc_t{0};
                }
            },
            out_md, init);
    }

    return out_md;
}

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename initial_t = std::nullopt_t,
          typename where_t = std::nullopt_t>
    requires(!core::integer_sequence_c<initial_t> && core::ufunc_dtype_c<dtype> &&
             core::ufunc_optional_input_c<initial_t> &&
             core::ufunc_optional_input_c<where_t>)
[[nodiscard]] constexpr auto sum(const core::arithmetic_tensor_c auto &in,
                                 const initial_t &initial = std::nullopt,
                                 const where_t &where = std::nullopt) {
    return sum<dtype, false, backend, mode>(in, std::index_sequence<>{},
                                            std::nullopt, initial, where);
}

} // namespace mdtensor
