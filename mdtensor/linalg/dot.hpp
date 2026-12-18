/**
 * @file
 * @brief Scalar multiplication and vector contractions for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

#include "../manipulation/transpose.hpp"
#include "../math/add.hpp"
#include "../math/multiply.hpp"
#include "../util/fill.hpp"

#ifdef MDTENSOR_USE_EIGEN
#include "../core/external/eigen/eigen.hpp"
#endif

namespace mdtensor::linalg {
namespace detail {

template <std::size_t extra, core::mdspan_c View>
[[nodiscard]] constexpr auto dot_rows(const View &a) {
    constexpr auto rank = View::rank();
    if constexpr (rank == 1 || extra == 0) {
        return a;

    } else {
        using index_t = typename View::index_type;
        using layout_t = core::stdex::layout_stride;

        const auto shape = [&]<std::size_t... I>(std::index_sequence<I...>) {
            return core::expand_extents_dims(
                a.extents(), std::index_sequence<(rank - 1 + I)...>{});
        }(std::make_index_sequence<extra>{});

        std::array<index_t, rank + extra> strides{};
        strides.fill(1);

        for (std::size_t i = 0; i < rank - 1; ++i) {
            strides[i] = a.stride(i);
        }

        strides.back() = a.stride(rank - 1);

        return core::mdspan<typename View::element_type,
                            std::remove_cvref_t<decltype(shape)>, layout_t,
                            typename View::accessor_type>{
            a.data_handle(), layout_t::mapping{shape, strides}, a.accessor()};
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

#ifdef MDTENSOR_USE_EIGEN
template <core::floating_c calc_t>
[[nodiscard]] inline calc_t dot_ufunc_eigen(const auto &x, const auto &y) {
    const auto a = core::eigen::to_eigen_vector(x);
    const auto b = core::eigen::to_eigen_vector(y);
    return a.template cast<calc_t>().dot(b.template cast<calc_t>());
}
#endif

template <core::arithmetic_c calc_t, core::Backend backend>
[[nodiscard]] constexpr calc_t dot_ufunc(const auto &x, const auto &y) {
#ifdef MDTENSOR_USE_EIGEN
    if constexpr (backend == core::Backend::EIGEN && core::floating_c<calc_t>) {
        if (!std::is_constant_evaluated() && x.stride(0) && y.stride(0)) {
            return dot_ufunc_eigen<calc_t>(x, y);
        }
    }
#endif
    using index_t = typename std::remove_cvref_t<decltype(x)>::index_type;
    calc_t acc{};
    for (index_t i = 0; i < x.extent(0); ++i) {
        calc_t term{};
        mdtensor::ufunc::multiply_ufunc<calc_t>(x(i), y(i), term, std::nullopt);
        mdtensor::ufunc::add_ufunc<calc_t>(acc, term, acc, std::nullopt);
    }
    return acc;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto dot(auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt}) {
    const auto a = core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto b = core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr auto ra = decltype(a)::rank();
    constexpr auto rb = decltype(b)::rank();
    constexpr auto policy = core::alias_mode_v<out_t, mode>;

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

        static_cast<void>(multiply<calc_t, backend, policy>(a, b, result));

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
            fill<backend>(result, calc_t{});
            return result;
        }

        constexpr bool scalar_result = ra == 1 && rb == 1;
        constexpr auto staging =
            scalar_result && policy == core::AliasMode::AUTO
                ? core::AliasMode::NO_ALIAS
                : policy;

        core::batch<backend, staging>(
            [](const auto &x, const auto &y, auto &&dst) {
                dst = ufunc::dot_ufunc<calc_t, backend>(x, y);
            },
            std::index_sequence<1, 1, 0>{},
            std::integer_sequence<bool, true, true, false>{},
            detail::dot_rows<rb - 1>(a), columns, result);

        return result;
    }
}

} // namespace mdtensor::linalg
