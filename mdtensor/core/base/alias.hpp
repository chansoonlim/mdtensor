/**
 * @file
 * @brief Compile-time input/output overlap policies for a single operation.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "extents.hpp"
#include "mdspan.hpp"
#include "tensor.hpp"

namespace mdtensor::core {

template <AliasMode Mode, mdspan_c View> struct alias_output {
    static_assert(Mode == AliasMode::AUTO || Mode == AliasMode::NO_ALIAS ||
                  Mode == AliasMode::ALWAYS_COPY);
    View view;

    constexpr alias_output() = default;

    constexpr explicit alias_output(const View &v) noexcept(
        std::is_nothrow_copy_constructible_v<View>)
        : view(v) {}

    constexpr alias_output(const alias_output &) = default;

    [[nodiscard]] constexpr View to_mdspan() const { return view; }

    [[nodiscard]] friend constexpr View to_mdspan(const alias_output &out) {
        return out.view;
    }
    [[nodiscard]] friend constexpr auto
    to_const_mdspan(const alias_output &out) {
        return core::to_const_mdspan(out.view);
    }
    [[nodiscard]] friend constexpr View
    to_output_mdspan(const alias_output &out)
        requires writable_reference_c<View>
    {
        return out.view;
    }

    template <arithmetic_tensor_c Src>
    constexpr View operator=(const Src &src) const;

    constexpr alias_output &operator=(const alias_output &) = delete;
};

namespace detail {

// An alias tag stores only a view of a previously validated destination.
template <AliasMode Mode, mdspan_c View>
inline constexpr bool borrowed_wrapper<alias_output<Mode, View>> = true;

template <typename T> struct output_policy {
    static constexpr bool tagged = false;
    static constexpr AliasMode mode = AliasMode::AUTO;
};

template <AliasMode Mode, mdspan_c View>
struct output_policy<alias_output<Mode, View>> {
    static constexpr bool tagged = true;
    static constexpr AliasMode mode = Mode;
};

} // namespace detail

template <typename T>
concept alias_output_c = detail::output_policy<std::remove_cvref_t<T>>::tagged;

namespace detail {

// Shape-only and view operations also accept non-arithmetic elements. Keep
// those types and adapters, but never interpret a selector as scalar data
// or silently strip an output policy. Explicit view extraction is separate.
template <class T>
concept data_operand = view_source<T> && !alias_output_c<T>;

template <class T>
concept borrowed_input = borrowed_source<T> && data_operand<T>;

} // namespace detail

template <AliasMode Mode, typename... Ts>
inline constexpr AliasMode combined_alias_mode_v = [] {
    static_assert(Mode == AliasMode::AUTO || Mode == AliasMode::NO_ALIAS ||
                  Mode == AliasMode::ALWAYS_COPY);
    constexpr auto has = [](AliasMode policy) {
        return Mode == policy ||
               ((detail::output_policy<std::remove_cvref_t<Ts>>::mode ==
                 policy) ||
                ...);
    };

    static_assert(!(has(AliasMode::NO_ALIAS) && has(AliasMode::ALWAYS_COPY)),
                  "Conflicting alias modes on the operation or its outputs.");

    if constexpr (has(AliasMode::NO_ALIAS)) {
        return AliasMode::NO_ALIAS;

    } else if constexpr (has(AliasMode::ALWAYS_COPY)) {
        return AliasMode::ALWAYS_COPY;

    } else {
        return AliasMode::AUTO;
    }
}();

template <typename T, AliasMode Mode = AliasMode::AUTO>
inline constexpr AliasMode alias_mode_v =
    nullopt_t_c<T> && Mode == AliasMode::AUTO ? AliasMode::NO_ALIAS
                                              : combined_alias_mode_v<Mode, T>;

template <typename T>
[[nodiscard]] constexpr decltype(auto)
forward_output(std::remove_reference_t<T> &out) {
    if constexpr (alias_output_c<T>) {
        return out.to_mdspan();

    } else {
        return std::forward<T>(out);
    }
}

template <typename T>
concept writable_view_source_c =
    detail::borrowed_source<T> &&
    (md_c<T> || arithmetic_c<T> || alias_output_c<T>) &&
    writable_reference_c<decltype(to_mdspan(std::declval<T>()))>;

// Extracting a writable view from a tag is fine. Retagging it could silently
// discard an explicitly requested alias policy.
template <typename T>
concept writable_output_c = !alias_output_c<T> && writable_view_source_c<T>;

} // namespace mdtensor::core

namespace mdtensor {

using AliasMode = core::AliasMode;

template <AliasMode Mode, typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto with_alias_mode(T &&out) {
    auto view = core::to_output_mdspan(std::forward<T>(out));
    return core::alias_output<Mode, decltype(view)>{view};
}

template <typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto noalias(T &&out) {
    return mdtensor::with_alias_mode<AliasMode::NO_ALIAS>(std::forward<T>(out));
}

template <typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto always_copy(T &&out) {
    return mdtensor::with_alias_mode<AliasMode::ALWAYS_COPY>(
        std::forward<T>(out));
}

} // namespace mdtensor
