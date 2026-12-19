/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <type_traits>
#include <utility>

#include "../math/sqrt.hpp"
#include "../util/fill.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace detail {

enum class cholesky_status { valid, invalid, uncertain };

template <bool upper, core::floating_c Calc, core::floating_c Work>
[[nodiscard]] constexpr cholesky_status
cholesky_factor(const auto &in, const auto &out) {
    using index_t = typename std::remove_cvref_t<decltype(in)>::index_type;

    // Traverse the selected triangle as a lower factor without copying it.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    // A caller's wider output must never change the working precision.
    const auto factor = [&](index_t i, index_t j) {
        return static_cast<Work>(entry(out, i, j));
    };

    fill(out, Work{0});
    for (index_t i = 0; i < in.extent(0); ++i) {
        for (index_t j = 0; j <= i; ++j) {
            Work sum = 0;
            for (index_t k = 0; k < j; ++k) {
                sum += factor(i, k) * factor(j, k);
            }

            // Apply the requested input rounding even during a retry.
            const Work aij = static_cast<Calc>(entry(in, i, j));
            const Work value = aij - sum;
            if (i != j) {
                entry(out, i, j) = value / factor(j, j);
                continue;
            }
            if (!(aij > 0 && aij <= std::numeric_limits<Calc>::max())) {
                return cholesky_status::invalid;
            }
            if constexpr (std::is_same_v<Calc, float>) {
                // Cancellation can flip the sign either way. Scale the
                // retry threshold by the dot product length and diagonal.
                const Work error = (2 * (i + 1) *
                                    std::numeric_limits<Work>::epsilon()) * aij;
                if (i && value >= -error && value <= error) {
                    return cholesky_status::uncertain;
                }
            }
            if (!(value > 0)) {
                return cholesky_status::invalid;
            }
            entry(out, i, j) = sqrt(value);
        }
    }
    return cholesky_status::valid;
}

} // namespace detail

namespace ufunc {

template <bool upper, core::floating_c calc_t>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto src = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto dst = core::to_output_mdspan(std::forward<decltype(out)>(out));
    const auto result = detail::cholesky_factor<upper, calc_t, calc_t>(src, dst);

    if constexpr (std::is_same_v<calc_t, float>) {
        if (result == detail::cholesky_status::uncertain) {
            // Recompute every factor from the original selected triangle.
            // An unresolved sign in double is still a numerical failure.
            auto tmp = core::make_tensor<double>(dst.extents());
            const auto retry = detail::cholesky_factor<upper, calc_t, double>(
                src, core::to_output_mdspan(tmp));
            if (retry != detail::cholesky_status::valid) {
                return false;
            }
            using index_t = typename decltype(dst)::index_type;
            for (index_t i = 0; i < dst.extent(0); ++i) {
                for (index_t j = 0; j < dst.extent(1); ++j) {
                    dst(i, j) = static_cast<calc_t>(tmp(i, j));
                }
            }
            return true;
        }
    }
    return result == detail::cholesky_status::valid;
}

} // namespace ufunc

template <typename dtype = void, core::Backend backend = core::Backend::AUTO,
          core::AliasMode mode = core::AliasMode::AUTO,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_matrix_c<decltype(in)>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        core::batch<backend, core::alias_mode_v<out_t, mode>>(
            [](auto &&in, auto &&out, auto &&valid) {
                valid = ufunc::cholesky_ufunc<upper_v, calc_t>(
                    std::forward<decltype(in)>(in),
                    std::forward<decltype(out)>(out));
            },
            std::index_sequence<2, 2, 0>{},
            std::integer_sequence<bool, true, false, false>{}, in_mds, out_md,
            core::detail::scratch_output{valid});
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

} // namespace mdtensor::linalg
