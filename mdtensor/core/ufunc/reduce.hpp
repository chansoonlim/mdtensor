/**
 * @file
 * @brief Reduce utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include "batch.hpp"

namespace mdtensor::core {

// A sequence on a rank-zero input must be empty. The empty sequence is
// mdtensor's all-axes spelling for every rank.
template <typename Input, std::size_t Axes>
concept reduction_input_c =
    arithmetic_tensor_c<Input> &&
    (Axes == 0 || (md_c<Input> && std::remove_cvref_t<Input>::rank() != 0));

namespace detail {

// Probe normalization as a constant template argument before asking
// get_sorted_axes to instantiate its duplicate-axis assertion.
template <std::size_t Rank, std::integral T, T... axes>
[[nodiscard]] consteval bool
valid_reduction_axes(std::integer_sequence<T, axes...>) {
    if constexpr (sizeof...(axes) > Rank) {
        return false;
    } else if constexpr (requires {
                             typename std::index_sequence<normalize_index(
                                 axes, Rank - 1)...>;
                         }) {
        std::array<bool, Rank> seen{};
        for (const auto i : std::array<std::size_t, sizeof...(axes)>{
                 normalize_index(axes, Rank - 1)...}) {
            if (seen[i])
                return false;
            seen[i] = true;
        }
        return true;
    } else {
        return false;
    }
}

// Built-in reductions visit the last reduced axis in the innermost loop.
// Keep the established descending-axis traversal for user callbacks.
template <std::size_t Rank, bool row_major, typename Axes>
[[nodiscard]] consteval auto reduction_axes(Axes axes) {
    if constexpr (Axes::size() == 0) {
        std::array<std::size_t, Rank> result{};
        for (std::size_t i = 0; i < Rank; ++i) {
            result[i] = row_major ? i : Rank - 1 - i;
        }
        return result;
    } else if constexpr (row_major) {
        return get_sorted_axes<Rank>(axes, std::less<>{});
    } else {
        return get_sorted_axes<Rank>(axes, std::greater<>{});
    }
}

template <bool is_input, std::size_t axis, bool keepdims, mdspan_c io_t,
          typename index_t>
[[nodiscard]] constexpr auto reduce_input(io_t &&io, index_t i) {
    if constexpr (is_input) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), i);

    } else if constexpr (keepdims) {
        return submdspan_from_left<axis>(std::forward<io_t>(io), 0);

    } else {
        return std::forward<io_t>(io);
    }
}

template <bool keepdims, bool has_escape, bool row_major, std::size_t removed,
          extents_c bext_t, bool... is_input, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&, std::index_sequence<>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    if constexpr (row_major) {
        // The built-in slice loop must see the mask before any scalar read,
        // even when reducing every axis or processing a rank-zero input.
        return func(std::forward<ios_t>(ios)...);
    } else if constexpr (has_escape) {
        return func(unwrap_scalar(std::forward<ios_t>(ios))...);

    } else {
        func(unwrap_scalar(std::forward<ios_t>(ios))...);
        return;
    }
}

template <bool keepdims, bool has_escape, bool row_major, std::size_t removed,
          extents_c bext_t, std::size_t axis, std::size_t... axes,
          bool... is_input, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_reduced(auto &&func, bext_t &&bext, std::index_sequence<axis, axes...>,
              std::integer_sequence<bool, is_input...>, ios_t &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios_t));
    // Extents use original axes. The view has lost one dimension for
    // each earlier axis removed on its left, including kept output axes.
    constexpr auto current = row_major ? axis - removed : axis;

    using index_t = typename std::remove_cvref_t<bext_t>::index_type;

    if constexpr (has_escape) {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            if (!batch_reduced<keepdims, has_escape, row_major, removed + 1>(
                    std::forward<decltype(func)>(func),
                    std::forward<decltype(bext)>(bext),
                    std::index_sequence<axes...>{},
                    std::integer_sequence<bool, is_input...>{},
                    reduce_input<is_input, current, keepdims>(
                        std::forward<ios_t>(ios), i)...)) {
                return false;
            }
        }
        return true;

    } else {
        for (index_t i = 0; i < bext.extent(axis); i++) {
            batch_reduced<keepdims, has_escape, row_major, removed + 1>(
                std::forward<decltype(func)>(func),
                std::forward<decltype(bext)>(bext),
                std::index_sequence<axes...>{},
                std::integer_sequence<bool, is_input...>{},
                reduce_input<is_input, current, keepdims>(
                    std::forward<ios_t>(ios), i)...);
        }
        return;
    }
}

template <std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr auto
broadcast_only_input(std::index_sequence<uranks...>,
                     std::integer_sequence<bool, is_input...>, auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(is_input) == sizeof...(ios));

    // make helpers
    constexpr auto bin = std::array{is_input...};
    const auto ios_org =
        std::tuple{to_mdspan(std::forward<decltype(ios)>(ios))...};
    constexpr auto ios_num = std::tuple_size_v<decltype(ios_org)>;
    constexpr auto ios_uranks = std::array{uranks...};

    // separate inputs
    const auto ins_tuple = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        const auto get_input = [&]<std::size_t I>() {
            if constexpr (bin[I]) {
                return std::forward_as_tuple(std::get<I>(ios_org));

            } else {
                return std::forward_as_tuple();
            }
        };

        return std::tuple_cat(get_input.template operator()<Is>()...);
    }(std::make_index_sequence<sizeof...(ios)>{});

    constexpr auto ins_num = std::tuple_size_v<decltype(ins_tuple)>;

    static_assert(ins_num > 0, "At least one input must be provided.");

    constexpr auto ins_uranks = [&]() {
        auto ins_uranks = std::array<std::size_t, ins_num>{};
        std::size_t ins_idx = 0;
        for (std::size_t i = 0; i < ios_num; i++) {
            if (bin[i]) {
                ins_uranks[ins_idx++] = ios_uranks[i];
            }
        }
        return ins_uranks;
    }();

    // broadcast inputs only
    const auto broadcasted =
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            return broadcast(std::index_sequence<ins_uranks[Is]...>{},
                             std::integer_sequence<bool, (void(Is), true)...>{},
                             std::get<Is>(ins_tuple)...);
        }(std::make_index_sequence<ins_num>{});
    const auto &ins_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);

    // return broadcasted inputs and outputs in same order as original inputs
    return std::make_tuple(
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            const auto get_io = [&]<std::size_t I>() {
                constexpr std::size_t J =
                    [&]<std::size_t... Js>(std::index_sequence<Js...>) {
                        return (std::size_t{0} + ... +
                                static_cast<std::size_t>(bin[Js]));
                    }(std::make_index_sequence<I>{});

                if constexpr (bin[I]) {
                    // pass broadcasted input
                    return std::get<J>(ins_bcast);

                } else {
                    // pass through outputs
                    return std::get<I>(ios_org);
                }
            };

            return std::make_tuple(get_io.template operator()<Is>()...);
        }(std::make_index_sequence<sizeof...(ios)>{}),
        ins_bexts);
}

template <bool keepdims, bool has_escape, bool row_major, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce_impl(auto &&prepare, auto &&func,
            std::integer_sequence<axes_t, axes...> dims,
            std::index_sequence<uranks...>,
            std::integer_sequence<bool, is_input...>, auto &&...ios) {
    static_assert(sizeof...(is_input) == sizeof...(ios));

    const auto broadcasted =
        detail::broadcast_only_input(std::index_sequence<uranks...>{},
                                     std::integer_sequence<bool, is_input...>{},
                                     std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    const auto &ins_bexts = std::get<1>(broadcasted);
    using ins_bexts_t = std::remove_cvref_t<decltype(ins_bexts)>;

    constexpr auto axes_sorted =
        reduction_axes<ins_bexts_t::rank(), row_major>(dims);

    prepare();

    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return [&]<std::size_t... Js>(std::index_sequence<Js...>) {
            return detail::batch_reduced<keepdims, has_escape, row_major, 0>(
                std::forward<decltype(func)>(func), ins_bexts,
                std::index_sequence<axes_sorted[Js]...>{},
                std::integer_sequence<bool, is_input...>{},
                std::get<Is>(ios_bcast)...);
        }(std::make_index_sequence<axes_sorted.size()>{});
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <bool keepdims, bool has_escape, AliasMode mode, bool masked = false,
          typename Axes, typename Ranks, bool... input>
constexpr auto
reduce_with_init(auto &&prepare, auto &&func, Axes axes, Ranks ranks,
                 std::integer_sequence<bool, input...> flags, auto &&...ios) {
    bool completed = true;
    const auto run = [&](auto &&...args) {
        if constexpr (has_escape) {
            completed = reduce_impl<keepdims, true, masked>(
                prepare, std::forward<decltype(func)>(func), axes, ranks, flags,
                std::forward<decltype(args)>(args)...);
        } else {
            reduce_impl<keepdims, false, masked>(
                prepare, std::forward<decltype(func)>(func), axes, ranks, flags,
                std::forward<decltype(args)>(args)...);
        }
    };

    with_safe_ios<false, mode, masked>(flags, run,
                                       std::forward<decltype(ios)>(ios)...);
    if constexpr (has_escape) {
        return completed;
    }
}

// Built-in reductions have already protected the inputs and broadcast the
// mask. Each remaining slice and the output have the same shape.
template <Backend backend>
constexpr void batch_slice(auto &&func, auto &&first, auto &&...rest) {
    constexpr auto rank = decltype(to_mdspan(first))::rank();
    batch_impl<backend, rank, false, true>(std::forward<decltype(func)>(func),
                                           first, rest...);
}

template <bool keepdims, Backend backend, AliasMode mode, typename Axes,
          bool... input>
constexpr void reduce_masked(auto &&prepare, auto &&func, Axes axes,
                             std::integer_sequence<bool, input...> flags,
                             auto &&...ios) {
    reduce_with_init<keepdims, false, mode, true>(
        std::forward<decltype(prepare)>(prepare),
        [&](auto &&...elems) { batch_slice<backend>(func, elems...); }, axes,
        scalar_ranks<input...>{}, flags, std::forward<decltype(ios)>(ios)...);
}

} // namespace detail

template <bool keepdims = false, bool has_escape = false,
          AliasMode mode = AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, std::size_t... uranks, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...> dims,
       std::index_sequence<uranks...> ranks,
       std::integer_sequence<bool, is_input...> flags, auto &&...ios) {
    return detail::reduce_with_init<keepdims, has_escape, mode>(
        [] {}, std::forward<decltype(func)>(func), dims, ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <bool keepdims = false, bool has_escape = false,
          AliasMode mode = AliasMode::AUTO, std::integral axes_t,
          axes_t... axes, bool... is_input>
[[nodiscard]] constexpr decltype(auto)
reduce(auto &&func, std::integer_sequence<axes_t, axes...> dims,
       std::integer_sequence<bool, is_input...> flags, auto &&...ios) {
    using ranks_t = std::index_sequence<(static_cast<void>(is_input), 0)...>;
    return reduce<keepdims, has_escape, mode>(
        std::forward<decltype(func)>(func), dims, ranks_t{}, flags,
        std::forward<decltype(ios)>(ios)...);
}

[[nodiscard]] constexpr bool initialize_ufunc(auto &&init, auto &&where) {
    if constexpr (requires { static_cast<bool>(where); }) {
        if (!detail::truth(where)) {
            return false;
        }
    }

    if (init) {
        // already initialized
        return false;
    }

    init = true;
    return true;
}

} // namespace mdtensor::core
