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

    [[nodiscard]] constexpr View to_mdspan() const { return view; }

    template <arithmetic_tensor_c Src>
    constexpr View operator=(const Src &src) const;

    constexpr alias_output &operator=(const alias_output &) = delete;
};

namespace detail {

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

template <typename T, AliasMode Mode = AliasMode::AUTO>
inline constexpr AliasMode alias_mode_v = [] {
    static_assert(Mode == AliasMode::AUTO || Mode == AliasMode::NO_ALIAS ||
                  Mode == AliasMode::ALWAYS_COPY);

    constexpr auto tag = detail::output_policy<std::remove_cvref_t<T>>::mode;

    static_assert(Mode == AliasMode::AUTO || tag == AliasMode::AUTO ||
                      Mode == tag,
                  "Conflicting alias modes on the operation and its output.");

    return Mode == AliasMode::AUTO ? tag : Mode;
}();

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
concept writable_output_c =
    (mdspan_c<T> ||
     (std::is_lvalue_reference_v<T> && (mdarray_c<T> || arithmetic_c<T>))) &&
    !std::is_const_v<typename decltype(to_mdspan(
        std::declval<T>()))::element_type>;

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
    return with_alias_mode<AliasMode::NO_ALIAS>(std::forward<T>(out));
}

template <typename T>
    requires core::writable_output_c<T &&>
[[nodiscard]] constexpr auto always_copy(T &&out) {
    return with_alias_mode<AliasMode::ALWAYS_COPY>(std::forward<T>(out));
}

} // namespace mdtensor
