/**
 * @file
 * @brief Batch utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>

#include "../broadcast/broadcast.hpp"
#include "overlap.hpp"

namespace mdtensor::core {
namespace detail {

template <std::size_t brank, bool has_escape, mdspan_c io_t, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_impl_native(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    if constexpr (brank == 0) {
        if constexpr (has_escape) {
            return ufunc(unwrap_scalar(std::forward<io_t>(io)),
                         unwrap_scalar(std::forward<ios_t>(ios))...);

        } else {
            ufunc(unwrap_scalar(std::forward<io_t>(io)),
                  unwrap_scalar(std::forward<ios_t>(ios))...);
            return;
        }

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

        if constexpr (has_escape) {
            for (index_t i = 0; i < io.extent(0); i++) {
                if (!batch_impl_native<brank - 1, has_escape>(
                        std::forward<decltype(ufunc)>(ufunc),
                        submdspan_from_left(std::forward<io_t>(io), i),
                        submdspan_from_left(std::forward<ios_t>(ios), i)...)) {
                    return false;
                }
            }
            return true;

        } else {
            for (index_t i = 0; i < io.extent(0); i++) {
                batch_impl_native<brank - 1, has_escape>(
                    std::forward<decltype(ufunc)>(ufunc),
                    submdspan_from_left(std::forward<io_t>(io), i),
                    submdspan_from_left(std::forward<ios_t>(ios), i)...);
            }
            return;
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

template <std::size_t brank, mdspan_c io_t, mdspan_c... ios_t>
constexpr void batch_impl_openmp(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    // NOTE: OpenMP does not support return value from parallel region.
    // NOTE: Parallelize only the outermost batch axis.

    if constexpr (brank == 0) {
        ufunc(unwrap_scalar(std::forward<io_t>(io)),
              unwrap_scalar(std::forward<ios_t>(ios))...);

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

#pragma omp parallel for
        for (index_t i = 0; i < io.extent(0); i++) {
            batch_impl_native<brank - 1, false>(
                std::forward<decltype(ufunc)>(ufunc),
                submdspan_from_left(std::forward<io_t>(io), i),
                submdspan_from_left(std::forward<ios_t>(ios), i)...);
        }
    }
}

#endif

template <Backend backend, std::size_t brank, bool has_escape = false>
[[nodiscard]] constexpr decltype(auto) batch_impl(auto &&ufunc, auto &&...ios) {
#ifdef MDTENSOR_USE_OPENMP
    // TODO: assert when backend is not specified in each funciton call
    // assert(backend != Backend::AUTO);
    constexpr auto backend_real = [&]() {
        if constexpr (backend == Backend::AUTO) {
            return Backend::NATIVE; // temporary approach.

        } else {
            return backend;
        }
    }();
#endif

    if constexpr (
#ifdef MDTENSOR_USE_OPENMP
        backend_real == Backend::OPENMP
#else
        false
#endif
    ) {
#ifdef MDTENSOR_USE_OPENMP
        static_assert(!has_escape,
                      "OpenMP backend does not support return value.");
        batch_impl_openmp<brank>(
            std::forward<decltype(ufunc)>(ufunc),
            to_mdspan(std::forward<decltype(ios)>(ios))...);
        return;
#endif

    } else {
        return batch_impl_native<brank, has_escape>(
            std::forward<decltype(ufunc)>(ufunc),
            to_mdspan(std::forward<decltype(ios)>(ios))...);
    }
}

template <std::size_t Dst, bool Elementwise, AliasMode Mode, typename Views,
          typename... Ready>
constexpr void with_safe_inputs(const Views &views, auto &run,
                                const Ready &...ready) {
    constexpr auto i = sizeof...(Ready);

    if constexpr (i == std::tuple_size_v<Views>) {
        run(ready...);

    } else {
        using in_t = std::tuple_element_t<i, Views>;
        using out_t = std::tuple_element_t<Dst, Views>;

        const auto &in = std::get<i>(views);

        if constexpr (i != Dst && arithmetic_md_c<in_t>) {
            if constexpr (Mode == AliasMode::AUTO && direct_view<in_t> &&
                          direct_view<out_t>) {
                if (!needs_snapshot<Elementwise>(in, std::get<Dst>(views))) {
                    with_safe_inputs<Dst, Elementwise, Mode>(views, run,
                                                             ready..., in);
                    return;
                }
            }

            using value_t = typename in_t::value_type;
            using exts_t = typename in_t::extents_type;

            with_snapshot_storage<value_t>(in.extents(), [&](value_t *data) {
                using layout_t =
                    std::conditional_t<std::same_as<typename in_t::layout_type,
                                                    stdex::layout_left>,
                                       stdex::layout_left, stdex::layout_right>;

                const mdspan<value_t, exts_t, layout_t> tmp(data, in.extents());

                batch_impl_native<in_t::rank(), false>(
                    [](const auto &src, auto &dst) {
                        snapshot_element(src, dst);
                    },
                    in, tmp);

                if constexpr (direct_view<in_t>) {
                    using mapping_t = typename in_t::mapping_type;
                    const in_t packed(data, mapping_t(tmp.mapping()));
                    with_safe_inputs<Dst, Elementwise, Mode>(views, run,
                                                             ready..., packed);
                } else {
                    with_safe_inputs<Dst, Elementwise, Mode>(
                        views, run, ready..., to_const_mdspan(tmp));
                }
            });

        } else {
            with_safe_inputs<Dst, Elementwise, Mode>(views, run, ready..., in);
        }
    }
}

} // namespace detail

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          std::size_t... uranks, bool... bcast>
constexpr void batch(auto &&ufunc, std::index_sequence<uranks...> ranks,
                     std::integer_sequence<bool, bcast...> flags,
                     auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    static_assert(sizeof...(bcast) == sizeof...(ios));
    static_assert(((!bcast || !alias_output_c<decltype(ios)>) && ...),
                  "An alias policy must be attached to the output.");

    const auto run = [&](auto &&...args) {
        const auto [views, bexts] =
            broadcast(ranks, flags, std::forward<decltype(args)>(args)...);

        std::apply(
            [&](const auto &...views_bcast) {
                detail::batch_impl<backend, decltype(bexts)::rank(), false>(
                    std::forward<decltype(ufunc)>(ufunc), views_bcast...);
            },
            views);
    };

    if constexpr ((0 + ... + !bcast) == 1 && sizeof...(bcast) > 1) {
        constexpr auto dst = [] {
            constexpr std::array mask{bcast...};
            return static_cast<std::size_t>(
                std::find(mask.begin(), mask.end(), false) - mask.begin());
        }();

        using out_t = std::remove_cvref_t<
            std::tuple_element_t<dst, std::tuple<decltype(ios)...>>>;

        constexpr auto policy = alias_mode_v<out_t, mode>;
        constexpr bool elementwise = ((uranks == 0) && ...);
        constexpr bool explicit_out = mdspan_c<out_t> || alias_output_c<out_t>;

        using view_t = decltype(to_mdspan(std::declval<out_t &>()));

        if constexpr (policy == AliasMode::ALWAYS_COPY ||
                      (policy == AliasMode::AUTO && explicit_out &&
                       (!elementwise || view_t::rank() > 0))) {
            const auto views = std::make_tuple(to_mdspan(ios)...);
            detail::with_safe_inputs<dst, elementwise, policy>(views, run);
            return;
        }

    } else {
        static_assert(mode == AliasMode::AUTO &&
                          (!alias_output_c<decltype(ios)> && ...),
                      "An explicit alias policy needs one batch output.");
    }

    run(std::forward<decltype(ios)>(ios)...);
}

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          bool... bcast>
constexpr void batch(auto &&ufunc, std::integer_sequence<bool, bcast...> flags,
                     auto &&...ios) {
    using ranks_t = std::index_sequence<(static_cast<void>(bcast), 0)...>;
    batch<backend, mode>(std::forward<decltype(ufunc)>(ufunc), ranks_t{}, flags,
                         std::forward<decltype(ios)>(ios)...);
}

template <AliasMode Mode, mdspan_c View>
template <arithmetic_tensor_c Src>
constexpr View alias_output<Mode, View>::operator=(const Src &src) const {
    const auto in = to_const_mdspan(src);

    assert_same_extents(
        view.extents(),
        get_broadcast_extents(std::index_sequence<0, 0>{}, view, in));

    batch<Backend::NATIVE, Mode>(
        [](auto &dst, const auto &value) { dst = value; },
        std::integer_sequence<bool, false, true>{}, view, in);

    return view;
}

template <Backend backend = Backend::NATIVE>
constexpr void batch(auto &&ufunc, auto &&...ios) {
    [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        batch<backend>(std::forward<decltype(ufunc)>(ufunc),
                       std::index_sequence<((void)Is, 0)...>{},
                       std::integer_sequence<bool, ((void)Is, false)...>{},
                       std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <std::size_t... uranks, bool... bcast>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::index_sequence<uranks...>,
            std::integer_sequence<bool, bcast...>, auto &&...ios) {
    const auto broadcasted = broadcast(std::index_sequence<uranks...>{},
                                       std::integer_sequence<bool, bcast...>{},
                                       std::forward<decltype(ios)>(ios)...);
    const auto &ios_bcast = std::get<0>(broadcasted);
    using bexts_t = std::remove_cvref_t<decltype(std::get<1>(broadcasted))>;

    // batch
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return detail::batch_impl<Backend::NATIVE, bexts_t::rank(), true>(
            std::forward<decltype(ufunc)>(ufunc), std::get<Is>(ios_bcast)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

template <bool... bcast>
[[nodiscard]] constexpr bool batch_while(auto &&ufunc,
                                         std::integer_sequence<bool, bcast...>,
                                         auto &&...ios) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return batch_while(std::forward<decltype(ufunc)>(ufunc),
                           std::index_sequence<((void)Is, 0)...>{},
                           std::integer_sequence<bool, bcast...>{},
                           std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

[[nodiscard]] constexpr bool batch_while(auto &&ufunc, auto &&...ios) {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        return batch_while(std::forward<decltype(ufunc)>(ufunc),
                           std::index_sequence<((void)Is, 0)...>{},
                           std::integer_sequence<bool, ((void)Is, false)...>{},
                           std::forward<decltype(ios)>(ios)...);
    }(std::make_index_sequence<sizeof...(ios)>{});
}

} // namespace mdtensor::core
