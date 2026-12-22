/**
 * @file
 * @brief Shared execution of built-in masked, single-output scalar kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>

#include "../tensor/resolve_broadcasted_output.hpp"
#include "ufunc.hpp"

namespace mdtensor::core::detail {

[[nodiscard]] constexpr bool where_enabled(const auto &mask) noexcept(
    arithmetic_or_nullopt_t_c<decltype(mask)>) {
    if constexpr (nullopt_t_c<decltype(mask)>) {
        return true;
    } else {
        return truth(mask);
    }
}

// A const view may still return a proxy or a wider arithmetic type.
// Normalize built-in inputs lazily, at the selected read. User callbacks
// and writable references keep their original accessor semantics.
[[nodiscard]] constexpr auto kernel_input(auto &arg) {
    return core::to_const_mdspan(arg);
}

// Only floating operands can use ordinary promoted comparisons. In
// particular, signed/unsigned integer pairs must keep std::cmp_* semantics.
// run_builtin selects the loop once per worker, including reused teams.
template <class A, class B>
[[nodiscard]] constexpr auto comparison_kernel(auto guarded, auto compare) {
    using T = common_value_type_t<A, B>;
    if constexpr (binary_float<T> &&
                  (floating_tensor_c<A> || floating_tensor_c<B>)) {
        const auto native = [compare](const auto &x, const auto &y, auto &out,
                                      const auto &mask) {
            if (where_enabled(mask))
                out = compare(static_cast<T>(x), static_cast<T>(y));
        };
        return fp_kernel{guarded, native};
    } else {
        return guarded;
    }
}

// Bind a direct scalar by reference until all shapes have been checked.
// Under an array mask, keep even a direct scalar as a view so an entirely
// excluded input never needs a value. Batch staging protects any overlap.
template <bool Defer>
[[nodiscard]] constexpr decltype(auto) kernel_operand(const auto &arg) {
    const auto view = kernel_input(arg);
    if constexpr (direct_view<decltype(view)> && decltype(view)::rank() == 0 &&
                  (!Defer || !arithmetic_md_c<decltype(view)>))
        return view();
    else
        return view;
}

// Only built-in kernels that read their inputs before writing the result
// may use elementwise_batch's same-mapping alias optimization.
template <typename Result, Backend backend, AliasMode mode = AliasMode::AUTO,
          ParallelThreshold threshold = general_threshold, typename Kernel,
          typename Out, typename Where, typename... In>
[[nodiscard]] constexpr auto apply_elementwise(Kernel kernel, Out &&out,
                                               const Where &where,
                                               const In &...in) {
    constexpr auto policy = alias_mode_v<Out, mode>;
    const auto &mask = kernel_operand<false>(where);
    const auto run = [&](const auto &...xs) {
        auto result = resolve_broadcasted_output<Result>(
            forward_output<Out>(out), extents<std::uint8_t>{}, xs..., mask,
            out);

        if constexpr (policy != AliasMode::ALWAYS_COPY &&
                      md_c<decltype(result)>) {
            if (core::to_mdspan(result).empty())
                return result;
        }

        // Snapshot direct scalars (e.g. x += x(0)) before any writes.
        // ALWAYS_COPY already stages all inputs, including custom reads.
        const auto snapshot = [&](const auto &x) -> decltype(auto) {
            if constexpr (policy != AliasMode::ALWAYS_COPY &&
                          arithmetic_c<decltype(x)>)
                return std::remove_cvref_t<decltype(x)>{x};
            else
                return (x);
        };
        const auto &use = snapshot(mask);
        if constexpr (policy != AliasMode::ALWAYS_COPY &&
                      arithmetic_c<decltype(use)>) {
            if (!where_enabled(use))
                return result;
        }

        using roles = std::integer_sequence<
            bool, (static_cast<void>(sizeof(In)), true)..., false, true>;
        constexpr auto limit = std::same_as<Result, float> && nullopt_t_c<Where>
                                   ? threshold
                                   : general_threshold;
        builtin_elementwise_batch<backend, policy, limit>(
            kernel, roles{}, snapshot(xs)..., result, use);
        return result;
    };
    return run(kernel_operand<arithmetic_md_c<decltype(mask)>>(in)...);
}

} // namespace mdtensor::core::detail
