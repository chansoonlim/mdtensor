/**
 * @file
 * @brief Shared validation and accumulator storage for arithmetic reductions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <stdexcept>
#include <type_traits>

#include "../../core/base/checked_cast.hpp"
#include "../../creation/full_like.hpp"
#include "../../logic/isnan.hpp"
#include "../../manipulation/copyto.hpp"
#include "../../util/fill.hpp"

namespace mdtensor::detail {

// Do not let a mask expand the input. Check floating-to-integer conversions
// before any writes, including writes to an overlapping output.
template <typename Calc, bool ignore_nan>
constexpr void validate_reduction(const auto &values, const auto &mask,
                                  const auto &initial) {
    static_cast<void>(core::broadcast_to(mask, values.extents()));

    if constexpr (core::integral_c<Calc> &&
                  core::floating_tensor_c<decltype(initial)>) {
        using seed_t = core::calc_type_t<void, decltype(initial)>;
        if (!core::batch_while(
                [](const auto &x) {
                    return core::integer_castable<Calc>(static_cast<seed_t>(x));
                },
                std::integer_sequence<bool, true>{}, initial)) {
            throw std::invalid_argument(
                "Reduction initial cannot be represented by an integer.");
        }
    }

    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
                  core::floating_tensor_c<decltype(values)>) {
        using value_t = typename std::remove_cvref_t<decltype(values)>::value_type;
        const auto valid = [](const auto &x, const auto &use) {
            if (!core::detail::where_enabled(use)) return true;
            const auto value = static_cast<value_t>(x);
            return (ignore_nan && is_nan(value)) ||
                   core::integer_castable<Calc>(value);
        };
        if (!core::masked_batch_while<core::AliasMode::NO_ALIAS>(
                valid, std::integer_sequence<bool, true, true>{}, values,
                mask)) {
            throw std::invalid_argument(
                "Reduction input cannot be represented by an integer.");
        }
    }
}

// A floating destination can still round integer partial results. Convert
// only once in that case, even if the output type passes the promotion rule.
template <typename Calc, core::Backend backend>
constexpr void with_accumulator(auto &result, auto &&reduce) {
    using storage_t = core::calc_type_t<void, decltype(result)>;
    if constexpr (core::integral_c<Calc> && core::floating_c<storage_t> &&
                  std::numeric_limits<Calc>::digits >
                      std::numeric_limits<storage_t>::digits) {
        auto tmp = core::make_tensor<Calc>(core::to_mdspan(result).extents());
        reduce(tmp);
        copyto<void, backend, core::AliasMode::NO_ALIAS>(result, tmp);
    } else {
        reduce(result);
    }
}

} // namespace mdtensor::detail
