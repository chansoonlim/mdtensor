/**
 * @file
 * @brief Matrix-matrix multiplication utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include "../core/core.hpp"
#include "../math/add.hpp"
#include "../math/multiply.hpp"

#include "matvec.hpp"
#include "vecmat.hpp"

#ifdef MDTENSOR_USE_EIGEN
#include "../core/external/eigen/eigen.hpp"
#endif

namespace mdtensor::linalg {
namespace ufunc {

template <core::arithmetic_c calc_t>
constexpr void matmul_ufunc_native(auto &&in1, auto &&in2, auto &&out) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));
    const auto out_mds =
        core::to_output_mdspan(std::forward<decltype(out)>(out));

    using out_index_t = typename decltype(out_mds)::index_type;
    using in1_index_t = typename decltype(in1_mds)::index_type;

    for (out_index_t i = 0; i < out_mds.extent(0); i++) {
        for (out_index_t j = 0; j < out_mds.extent(1); j++) {
            calc_t acc{};

            for (in1_index_t k = 0; k < in1_mds.extent(1); k++) {
                acc += static_cast<calc_t>(in1_mds(i, k)) *
                       static_cast<calc_t>(in2_mds(k, j));
            }

            out_mds(i, j) = acc;
        }
    }
}

#ifdef MDTENSOR_USE_EIGEN

template <core::floating_c calc_t>
[[nodiscard]] inline calc_t dot_ufunc_eigen(const auto &x, const auto &y) {
    const auto a = core::eigen::to_eigen_vector(x);
    const auto b = core::eigen::to_eigen_vector(y);
    return a.template cast<calc_t>().dot(b.template cast<calc_t>());
}

template <core::arithmetic_c calc_t>
inline void matmul_ufunc_eigen(auto &&in1, auto &&in2, auto &&out) {
    const auto ein1 = core::eigen::to_eigen_matrix(in1);
    const auto ein2 = core::eigen::to_eigen_matrix(in2);
    auto eout = core::eigen::to_eigen_matrix<core::CopyMode::FALSE>(out);

    eout = (ein1.template cast<calc_t>() * ein2.template cast<calc_t>())
               .template cast<typename decltype(eout)::Scalar>();
}

#endif

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto matmul(auto &&in1, auto &&in2,
                                    out_t &&out = out_t{std::nullopt}) {
    const auto in1_mds =
        core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto in2_mds =
        core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr bool is_in1_mds_1d = (decltype(in1_mds)::rank() == 1);
    constexpr bool is_in2_mds_1d = (decltype(in2_mds)::rank() == 1);

    if constexpr (is_in1_mds_1d && is_in2_mds_1d) {
        core::assert_same_extents(in1_mds.extents(), in2_mds.extents());
        using calc_t =
            core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

        auto out_md = core::resolve_output<calc_t>(
            core::forward_output<out_t>(out), core::extents<std::uint8_t>{});

        // A single scalar is written only after both vectors have been read.
        // Only an explicit ALWAYS_COPY policy needs to stage the inputs.
        constexpr auto policy = core::alias_mode_v<out_t, mode>;
        constexpr auto staging = policy == core::AliasMode::AUTO
                                     ? core::AliasMode::NO_ALIAS
                                     : policy;
        core::batch<backend, staging>(
            [](const auto &x, const auto &y, auto &&result) {
#ifdef MDTENSOR_USE_EIGEN
                if constexpr (backend == core::Backend::EIGEN &&
                              core::floating_c<calc_t>) {
                    if (!std::is_constant_evaluated() && x.extent(0) != 0) {
                        result = ufunc::dot_ufunc_eigen<calc_t>(x, y);
                        return;
                    }
                }
#endif
                using index_t =
                    typename std::remove_cvref_t<decltype(x)>::index_type;
                calc_t acc{};
                for (index_t i = 0; i < x.extent(0); ++i) {
                    calc_t term{};
                    mdtensor::ufunc::multiply_ufunc<calc_t>(x(i), y(i), term,
                                                            std::nullopt);
                    mdtensor::ufunc::add_ufunc<calc_t>(acc, term, acc,
                                                       std::nullopt);
                }
                result = acc;
            },
            std::index_sequence<1, 1, 0>{},
            std::integer_sequence<bool, true, true, false>{}, in1_mds, in2_mds,
            out_md);

        return out_md;

    } else if constexpr (is_in1_mds_1d && !is_in2_mds_1d) {
        return vecmat<dtype, backend, mode>(in1_mds, in2_mds,
                                            std::forward<decltype(out)>(out));

    } else if constexpr (!is_in1_mds_1d && is_in2_mds_1d) {
        return matvec<dtype, backend, mode>(in1_mds, in2_mds,
                                            std::forward<decltype(out)>(out));

    } else {
        using calc_t =
            core::calc_type_t<dtype, decltype(in1_mds), decltype(in2_mds)>;

        const auto uin1_exts =
            core::slice_extents_from_right<2>(in1_mds.extents());
        const auto uin2_exts =
            core::slice_extents_from_right<2>(in2_mds.extents());

        core::assert_same_extents(core::slice_extents_from_right<1>(uin1_exts),
                                  core::slice_extents_from_left<1>(uin2_exts));

        const auto uout_exts =
            core::compose_extents(core::slice_extents_from_left<1>(uin1_exts),
                                  core::slice_extents_from_right<1>(uin2_exts));

        auto out_md = core::resolve_broadcasted_output<calc_t>(
            core::forward_output<out_t>(out), std::index_sequence<2, 2>{},
            uout_exts, in1_mds, in2_mds);

        if constexpr (
#ifdef MDTENSOR_USE_EIGEN
            backend == core::Backend::EIGEN
#else
            false
#endif
        ) {
#ifdef MDTENSOR_USE_EIGEN
            core::batch<core::Backend::NATIVE, core::alias_mode_v<out_t, mode>>(
                [](auto &&...elems) {
                    ufunc::matmul_ufunc_eigen<calc_t>(
                        std::forward<decltype(elems)>(elems)...);
                },
                std::index_sequence<2, 2, 2>{},
                std::integer_sequence<bool, true, true, false>{}, in1_mds,
                in2_mds, out_md);
#endif

        } else {
            core::batch<backend, core::alias_mode_v<out_t, mode>>(
                [](auto &&...elems) {
                    ufunc::matmul_ufunc_native<calc_t>(
                        std::forward<decltype(elems)>(elems)...);
                },
                std::index_sequence<2, 2, 2>{},
                std::integer_sequence<bool, true, true, false>{}, in1_mds,
                in2_mds, out_md);
        }

        return out_md;
    }
}

} // namespace mdtensor::linalg
