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
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "../broadcast/broadcast.hpp"
#include "../dispatch/thresholds.hpp"
#include "overlap.hpp"

#ifdef MDTENSOR_USE_OPENMP
#include <omp.h>
#endif

namespace mdtensor::core {
namespace detail {

// A custom accessor may perform a read when it is invoked. Inspect the
// last lane first and reuse its value when calling a selected scalar kernel.
template <bool has_escape, mdspan_c... Views>
constexpr std::conditional_t<has_escape, bool, void>
apply_selected(auto &op, const Views &...views) {
    constexpr auto last = sizeof...(Views) - 1;
    const auto args = std::tie(views...);
    const auto &mask = std::get<last>(args);
    using mask_t = typename std::remove_cvref_t<decltype(mask)>::value_type;
    const auto use = static_cast<mask_t>(mask());
    if constexpr (!nullopt_t_c<mask_t>) {
        if (!truth(use)) {
            if constexpr (has_escape) {
                return true;
            } else {
                return;
            }
        }
    }
    return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto) {
        return op(std::get<I>(args)()..., use);
    }(std::make_index_sequence<last>{});
}

template <std::size_t brank, bool has_escape, bool mask_first = false,
          mdspan_c io_t, mdspan_c... ios_t>
[[nodiscard]] constexpr decltype(auto)
batch_impl_native(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    if constexpr (brank == 0) {
        if constexpr (mask_first) {
            return apply_selected<has_escape>(ufunc, io, ios...);
        } else if constexpr (has_escape) {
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
                if (!batch_impl_native<brank - 1, has_escape, mask_first>(
                        std::forward<decltype(ufunc)>(ufunc),
                        submdspan_from_left(std::forward<io_t>(io), i),
                        submdspan_from_left(std::forward<ios_t>(ios), i)...)) {
                    return false;
                }
            }
            return true;

        } else {
            for (index_t i = 0; i < io.extent(0); i++) {
                batch_impl_native<brank - 1, has_escape, mask_first>(
                    std::forward<decltype(ufunc)>(ufunc),
                    submdspan_from_left(std::forward<io_t>(io), i),
                    submdspan_from_left(std::forward<ios_t>(ios), i)...);
            }
            return;
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP

template <std::size_t brank, bool mask_first, mdspan_c io_t, mdspan_c... ios_t>
constexpr void batch_impl_openmp(auto &&ufunc, io_t &&io, ios_t &&...ios) {
    // NOTE: OpenMP does not support return value from parallel region.
    // NOTE: Parallelize only the outermost batch axis.

    if constexpr (brank == 0) {
        batch_impl_native<0, false, mask_first>(
            std::forward<decltype(ufunc)>(ufunc), std::forward<io_t>(io),
            std::forward<ios_t>(ios)...);

    } else {
        using index_t = typename std::remove_cvref_t<io_t>::index_type;

#pragma omp parallel for
        for (index_t i = 0; i < io.extent(0); i++) {
            batch_impl_native<brank - 1, false, mask_first>(
                std::forward<decltype(ufunc)>(ufunc),
                submdspan_from_left(std::forward<io_t>(io), i),
                submdspan_from_left(std::forward<ios_t>(ios), i)...);
        }
    }
}

#endif

template <Backend backend, std::size_t brank, bool has_escape = false,
          bool mask_first = false>
[[nodiscard]] constexpr decltype(auto) batch_impl(auto &&ufunc, auto &&...ios) {
#ifdef MDTENSOR_USE_OPENMP
    if constexpr (backend == Backend::OPENMP) {
        static_assert(!has_escape, "OpenMP cannot stop a batch early.");
        if (!std::is_constant_evaluated()) {
            batch_impl_openmp<brank, mask_first>(
                std::forward<decltype(ufunc)>(ufunc),
                to_mdspan(std::forward<decltype(ios)>(ios))...);
            return;
        }
    }
#endif
    return batch_impl_native<brank, has_escape, mask_first>(
        std::forward<decltype(ufunc)>(ufunc),
        to_mdspan(std::forward<decltype(ios)>(ios))...);
}

// For built-in kernels with independent output elements or rows. Callers
// handle aliasing before dispatch and preserve the order within each reduction.
// Do not parallelize stateful callbacks or random engines with this selector.
[[nodiscard]] inline Backend
select_elementwise_backend(Backend requested, std::size_t outer,
                           std::size_t inner, std::size_t count,
                           ParallelThreshold threshold = general_threshold) {
    if (requested != Backend::AUTO) {
        return requested;
    }
#ifdef MDTENSOR_USE_OPENMP
    // Avoid forming a team for small batches or inside an existing team.
    if (count >= threshold.minimum && !omp_in_parallel()) {
        const auto workers = static_cast<unsigned>(omp_get_max_threads());
        if (workers > 1 && outer >= workers &&
            count >= threshold.cutoff(workers)) {
            return Backend::OPENMP;
        }
    }
#else
    static_cast<void>(threshold);
    static_cast<void>(outer);
    static_cast<void>(count);
#endif
    return inner >= 32 ? Backend::SIMD : Backend::NATIVE;
}

template <std::size_t Rank>
inline void simd_loop(auto &op, const auto &first, const auto &...rest) {
    const auto n = first.extent(0);
    using index_t = std::remove_cv_t<decltype(n)>;
    if constexpr (Rank == 1) {
// Clang defines _OPENMP but diagnoses mandatory SIMD for kernels such
// as sin that it cannot vectorize. Let it auto-vectorize this loop.
#ifdef MDTENSOR_USE_OPENMP
#pragma omp simd
#elif defined(REAL_GCC)
#pragma GCC ivdep
#endif
        for (index_t i = 0; i < n; ++i) {
            op(first(i), rest(i)...);
        }
    } else {
        for (index_t i = 0; i < n; ++i) {
            simd_loop<Rank - 1>(op, submdspan_from_left(first, i),
                                submdspan_from_left(rest, i)...);
        }
    }
}

#ifdef MDTENSOR_USE_OPENMP
// The first workers each own one extra item when n is not divisible by
// the team size. This is also used for splitting independent batch axes.
inline auto worker_interval(std::size_t n, std::size_t workers) {
    const std::size_t id = omp_get_thread_num();
    const auto chunk = n / workers;
    const auto extra = n % workers;
    const auto begin = id * chunk + std::min(id, extra);
    return std::pair{begin, begin + chunk + (id < extra)};
}

// Keep the innermost loop available for vectorization on each worker.
// The general batch loop also supports stateful callbacks and cannot do so.
template <std::size_t Rank>
inline void parallel_elementwise_loop(auto &op, const auto &first,
                                      const auto &...rest) {
    // A reused OpenMP worker can have a different mode from its caller.
    // Split once and choose the loop on each worker, outside the SIMD loop.
    const auto n = static_cast<std::size_t>(first.extent(0));
#pragma omp parallel
    {
        const auto [begin, end] = worker_interval(n, omp_get_num_threads());
        const auto run = [&](auto &kernel) {
            if constexpr (Rank == 1) {
#pragma omp simd
                for (auto i = begin; i < end; ++i)
                    kernel(first(i), rest(i)...);
            } else {
                for (auto i = begin; i < end; ++i)
                    simd_loop<Rank - 1>(kernel, submdspan_from_left(first, i),
                                        submdspan_from_left(rest, i)...);
            }
        };
        if constexpr (requires { op.gradual; }) {
            if (protect_subnormals())
                run(op);
            else
                run(op.gradual);
        } else {
            run(op);
        }
    }
}
#endif

// Keep a branch-free SIMD loop when the calling thread already supports
// gradual underflow. OpenMP workers can have different floating modes.
template <class Guarded, class Native> struct fp_kernel : Guarded {
    Native gradual;
};

template <class T, class Op> constexpr auto arithmetic_kernel(Op op) {
    auto guarded = [op](auto &&...xs) { op.template operator()<true>(xs...); };
    if constexpr (binary_float<T>) {
        auto native = [op](auto &&...xs) {
            op.template operator()<false>(xs...);
        };
        return fp_kernel{guarded, native};
    } else {
        return guarded;
    }
}

// Only explicitly observed built-ins carry a request and report the loop
// actually entered. Ordinary kernels have no runtime state or extra branch.
template <class Kernel> struct routed_kernel {
    Kernel kernel;
    Backend preferred;
    Backend &actual;
};

template <class T> inline constexpr bool is_routed = false;
template <class K> inline constexpr bool is_routed<routed_kernel<K>> = true;

template <Backend backend, ParallelThreshold threshold = general_threshold,
          typename Shape, bool... input, typename... Views>
constexpr void run_builtin(auto &call, const Shape &shape,
                           std::integer_sequence<bool, input...>,
                           const Views &...views) {
    constexpr bool routed = is_routed<std::remove_cvref_t<decltype(call)>>;
    auto &op = [&]() -> auto & {
        if constexpr (routed)
            return call.kernel;
        else
            return call;
    }();
    constexpr auto rank = Shape::rank();
    if constexpr (rank > 0 && backend != Backend::NATIVE &&
                  (direct_view<Views> && ...)) {
        if (!std::is_constant_evaluated() &&
            ((input || views.is_unique()) && ...)) {
            auto requested = backend;
            if constexpr (routed && backend == Backend::AUTO)
                requested = call.preferred;
            auto limit = general_threshold;
#ifdef MDTENSOR_USE_OPENMP
            // Ignore the nullopt mask. Broadcast operands have zero stride
            // here, even when their original storage was contiguous.
            if constexpr (backend == Backend::AUTO && rank == 1 &&
                          threshold != general_threshold &&
                          ((std::same_as<typename Views::value_type, float> ||
                            nullopt_t_c<typename Views::value_type>) &&
                           ...)) {
                if (shape.extent(0) >= threshold.minimum &&
                    ((nullopt_t_c<typename Views::value_type> ||
                      views.stride(0) == 1) &&
                     ...))
                    limit = threshold;
            }
#endif
            const auto selected = select_elementwise_backend(
                requested, shape.extent(0), shape.extent(rank - 1),
                extents_size(shape), limit);
            if constexpr (routed)
                call.actual = selected;
#ifdef MDTENSOR_USE_OPENMP
            if (selected == Backend::OPENMP) {
                return parallel_elementwise_loop<rank>(op, views...);
            }
#endif
            if (selected == Backend::SIMD) {
                if constexpr (requires { op.gradual; }) {
                    if (!protect_subnormals())
                        return simd_loop<rank>(op.gradual, views...);
                }
                return simd_loop<rank>(op, views...);
            }
        }
    }
    if constexpr (routed)
        call.actual = Backend::NATIVE;
    if constexpr (rank > 0 && (direct_view<Views> && ...) &&
                  requires { op.gradual; }) {
        if (!std::is_constant_evaluated() && !protect_subnormals())
            return batch_impl_native<rank, false>(op.gradual, views...);
    }
    // In particular, do not assume that custom accessors are thread-safe.
    batch_impl_native<rank, false, !(direct_view<Views> && ...)>(op, views...);
}

template <typename A, typename B>
[[nodiscard]] constexpr bool strided_outputs_overlap(const A &a, const B &b) {
    if (a.empty() || b.empty())
        return false;
    // In constant expressions only same-type object identity is needed.
    // Ordering pointers into different arrays is not a constant expression.
    if (std::is_constant_evaluated()) {
        if constexpr (std::same_as<typename A::value_type,
                                   typename B::value_type>) {
            return !batch_impl_native<A::rank(), true>(
                [&](const auto &x) {
                    return batch_impl_native<B::rank(), true>(
                        [&](const auto &y) {
                            return std::addressof(x) != std::addressof(y);
                        },
                        b);
                },
                a);
        }
        return false;
    }

    const std::less<const void *> before;
    std::vector<const typename A::value_type *> starts;

    starts.reserve(extents_size(a.extents()));

    batch_impl_native<A::rank(), false>(
        [&](const auto &x) { starts.push_back(std::addressof(x)); }, a);

    std::sort(starts.begin(), starts.end(), before);

    return !batch_impl_native<B::rank(), true>(
        [&](const auto &x) {
            const auto *p = std::addressof(x);
            const auto it = std::lower_bound(
                starts.begin(), starts.end(), p,
                [&](auto q, auto key) { return !before(key, q + 1); });
            return it == starts.end() || !before(*it, p + 1);
        },
        b);
}

template <typename A, typename B>
[[nodiscard]] constexpr bool outputs_overlap(const A &a, const B &b) {
    if constexpr (direct_view<A> && direct_view<B>) {
        const auto status = span_relation(a, b);
        if (status != overlap_status::unknown) {
            return status == overlap_status::overlap;
        }
    }

    if constexpr (direct_view<A> && direct_view<B> &&
                  A::is_always_exhaustive() && B::is_always_exhaustive()) {
        return true;
    } else if constexpr (std::same_as<typename A::reference,
                                      typename A::value_type &> &&
                         std::same_as<typename B::reference,
                                      typename B::value_type &>) {
        // Stateful accessors can still reveal actual writable addresses.
        return extents_size(a.extents()) <= extents_size(b.extents())
                   ? strided_outputs_overlap(a, b)
                   : strided_outputs_overlap(b, a);
    } else {
        // Opaque proxy references cannot establish disjointness.
        return extents_size(a.extents()) && extents_size(b.extents());
    }
}

constexpr void check_outputs(const auto &out, const auto &...rest) {
    if constexpr (sizeof...(rest) > 0) {
        if ((outputs_overlap(out, rest) || ...)) {
            throw std::invalid_argument("mdtensor: outputs must be disjoint.");
        }

        check_outputs(rest...);
    }
}

template <bool Elementwise, typename In, typename Out>
[[nodiscard]] constexpr bool may_alias(const In &in, const Out &out) {
    if constexpr (direct_view<In> && direct_view<Out>) {
        return needs_snapshot<Elementwise>(in, out);

    } else {
        return true;
    }
}

// Visit each original coordinate once. For a repeated input, search only
// the mask axes along which that coordinate broadcasts. Stop on the first
// selected use, without allocating an expanded input or a second bitmap.
template <class In, class Tmp, class Mask>
constexpr void snapshot_selected(const In &in, const Tmp &tmp,
                                 const Mask &mask) {
    const auto shape = broadcast_extents(in.extents(), mask.extents());
    constexpr auto rank = decltype(shape)::rank();
    constexpr auto lead = rank - In::rank();
    std::array<typename In::index_type, In::rank()> index{};

    const auto selected = [&](auto &self, const auto &where) -> bool {
        constexpr auto remaining = std::remove_cvref_t<decltype(where)>::rank();
        if constexpr (remaining == 0) {
            using mask_t =
                typename std::remove_cvref_t<decltype(where)>::value_type;
            return truth(static_cast<mask_t>(where()));
        } else {
            constexpr auto axis = rank - remaining;
            if constexpr (axis >= lead) {
                if (in.extent(axis - lead) != 1) {
                    const auto i = index[axis - lead];
                    return self(self, submdspan_from_left(where, i));
                }
            }
            for (decltype(where.extent(0)) i = 0; i < where.extent(0); ++i) {
                if (self(self, submdspan_from_left(where, i)))
                    return true;
            }
            return false;
        }
    };

    // Follow the same offset_policy chain as batch_impl_native. A single
    // in(i...) can bypass a checked conversion introduced by a slice.
    // Delay even the offsets until the mask selects this coordinate.
    const auto read = [&]<class V>(auto &self, const V &view,
                                   auto &dst) -> void {
        if constexpr (V::rank() == 0) {
            snapshot_element(view(), dst);
        } else {
            const auto i = index[In::rank() - V::rank()];
            self(self, submdspan_from_left(view, i), dst);
        }
    };

    const auto expanded = broadcast_to(mask, shape);
    if (expanded.empty())
        return;
    const auto copy = [&](auto &self, std::size_t axis) -> void {
        if (axis == In::rank()) {
            if (selected(selected, expanded)) {
                std::apply([&](auto... i) { read(read, in, tmp(i...)); },
                           index);
            }
            return;
        }
        auto &i = index[axis];
        for (i = 0; i < in.extent(axis); ++i)
            self(self, axis + 1);
    };
    copy(copy, 0);
}

template <bool Masked, bool Full, typename In, typename Tmp, typename Mask>
constexpr void snapshot_input(const In &in, const Tmp &tmp, const Mask &mask) {
    // The temporary is fresh and packed. Copy representations, including
    // masked-off elements that must not be read as values.
    if constexpr (direct_view<In> &&
                  std::same_as<typename In::layout_type,
                               typename Tmp::layout_type> &&
                  std::is_trivially_copyable_v<typename In::value_type>) {
        if (!std::is_constant_evaluated()) {
            const auto n = extents_size(tmp.extents());
            if (n != 0) {
                std::memcpy(tmp.data_handle(), in.data_handle(),
                            n * sizeof(typename In::value_type));
            }
            return;
        }
    }

    if constexpr (Masked && arithmetic_md_c<Mask> &&
                  (!Full || direct_view<In>)) {
        // C++20 cannot memcpy an indeterminate element at compile time.
        // A broadcast input is needed if any corresponding mask entry is true.
        // Explicit elementwise ALWAYS_COPY still stages all custom reads.
        if (std::is_constant_evaluated() || !direct_view<In>) {
            snapshot_selected(in, tmp, mask);
            return;
        }
    }

    if (!in.empty())
        batch_impl_native<In::rank(), false>(
            [](const auto &src, auto &dst) { snapshot_element(src, dst); }, in,
            tmp);
}

// A selected proxy read can throw even if the operation itself is total.
// For caller storage, reuse AUTO's mask-first staging when the accessor
// must check a floating-to-integer conversion. Direct views stay unchanged.
template <AliasMode Mode, bool Fresh, class... Args>
inline constexpr auto checked_input_policy =
    !Fresh && Mode == AliasMode::NO_ALIAS &&
            (checked_integer_input<std::remove_cvref_t<Args>> || ...)
        ? AliasMode::AUTO
        : Mode;

// Validation and execution must observe the same values. NO_ALIAS alone
// does not make a volatile view or a custom accessor repeatable. Stage only
// the original shape and only selected coordinates. The optional mask must
// itself be stable. A returned value may not borrow the temporary.
template <mdspan_c In, typename Mask = std::nullopt_t>
constexpr auto with_stable_input(const In &in, auto &&run,
                                 const Mask &mask = std::nullopt) {
    if constexpr (direct_view<In>) {
        return run(in);
    } else {
        using T = typename In::value_type;
        using E = typename In::extents_type;
        constexpr bool masked = arithmetic_md_c<Mask>;
        return with_snapshot_storage<T, masked>(in.extents(), [&](T *data) {
            const mdspan<T, E> tmp(data, in.extents());
            snapshot_input<masked, false>(in, tmp, mask);
            return run(to_const_mdspan(tmp));
        });
    }
}

constexpr auto with_stable_inputs(const auto &a, const auto &b, auto &&run) {
    return with_stable_input(a, [&](const auto &x) {
        return with_stable_input(b, [&](const auto &y) { return run(x, y); });
    });
}

template <auto Inputs, bool Elementwise, AliasMode Mode, bool Masked,
          typename Views, typename... Ready>
constexpr void with_safe_inputs(const Views &views, const auto &outputs,
                                auto &run, const Ready &...ready) {
    constexpr auto count = sizeof...(Ready);
    constexpr auto last = std::tuple_size_v<Views> - 1;
    using mask_t = std::tuple_element_t<last, Views>;
    // A custom mask can be stateful. Stage it first and use the same
    // selection for every input snapshot and the final kernel.
    constexpr bool mask_first = Masked && !direct_view<mask_t>;
    if constexpr (count == std::tuple_size_v<Views>) {
        if constexpr (mask_first) {
            [&](const auto &mask, const auto &...args) {
                run(args..., mask);
            }(ready...);
        } else {
            run(ready...);
        }
    } else {
        constexpr auto i = mask_first ? (count == 0 ? last : count - 1) : count;
        using in_t = std::tuple_element_t<i, Views>;
        const auto &in = std::get<i>(views);

        if constexpr (Inputs[i] && arithmetic_md_c<in_t> &&
                      (Mode != AliasMode::NO_ALIAS || !direct_view<in_t>)) {
            if constexpr (Mode == AliasMode::NO_ALIAS &&
                          !arithmetic_md_c<mask_t> &&
                          !checked_integer_input<in_t> &&
                          zero_origin_layout<typename in_t::layout_type>) {
                // A single unmasked pass at the original shape already
                // reads each element once (e.g. a concatenation slice).
                if (is_same_extents(in.extents(),
                                    std::get<0>(outputs).extents())) {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., in);
                    return;
                }
            } else if constexpr (Mode == AliasMode::AUTO) {
                const bool copy = std::apply(
                    [&](const auto &...out) {
                        return (may_alias<Elementwise>(in, out) || ...);
                    },
                    outputs);

                if (!copy) {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., in);

                    return;
                }
            }

            using value_t = typename in_t::value_type;
            using exts_t = typename in_t::extents_type;

            constexpr bool full = Elementwise && Mode == AliasMode::ALWAYS_COPY;
            const auto stage = [&](const auto &src, const auto &tmp) {
                if constexpr (mask_first && i != last) {
                    snapshot_input<true, full>(src, tmp,
                                               std::get<0>(std::tie(ready...)));
                } else {
                    snapshot_input<Masked && i != last, full>(
                        src, tmp, std::get<last>(views));
                }
            };

            // A scalar explicitly broadcast over its own destination still
            // needs only one saved value. Preserve the zero-stride mapping.
            if constexpr (Elementwise && Mode == AliasMode::AUTO &&
                          direct_view<in_t> &&
                          std::same_as<typename in_t::layout_type,
                                       layout_broadcast>) {
                if (in.mapping().required_span_size() == 1) {
                    using scalar = extents<std::uint8_t>;
                    value_t value{};
                    stage(mdspan<const value_t, scalar>(in.data_handle()),
                          mdspan<value_t, scalar>(&value));
                    const in_t saved(&value, in.mapping());
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., saved);
                    return;
                }
            }

            constexpr bool partial = Masked && i != last && !full &&
                                     !direct_view<in_t> &&
                                     arithmetic_md_c<mask_t>;
            with_snapshot_storage<value_t,
                                  partial>(in.extents(), [&](auto *data) {
                using layout_t =
                    std::conditional_t<std::same_as<typename in_t::layout_type,
                                                    stdex::layout_left>,
                                       stdex::layout_left, stdex::layout_right>;

                const mdspan<value_t, exts_t, layout_t> tmp(data, in.extents());

                stage(in, tmp);

                if constexpr (direct_view<in_t> &&
                              !is_padded_layout_v<typename in_t::layout_type>) {
                    using mapping_t = typename in_t::mapping_type;
                    const in_t packed(data, mapping_t(tmp.mapping()));
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., packed);
                } else {
                    with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                        views, outputs, run, ready..., to_const_mdspan(tmp));
                }
            });

        } else {
            with_safe_inputs<Inputs, Elementwise, Mode, Masked>(
                views, outputs, run, ready..., in);
        }
    }
}

// An internal initialization or validity buffer is freshly allocated and
// cannot alias any caller-supplied argument. It is still a writable lane.
template <typename T> struct scratch_output {
    T &value;
    constexpr auto to_mdspan() const { return core::to_mdspan(value); }
};

template <bool Input, typename T>
constexpr auto output_ref(const auto &, const scratch_output<T> &) {
    static_assert(!Input);
    return std::tuple{};
}

template <bool Input>
constexpr auto output_ref(const auto &view, const auto &) {
    if constexpr (Input) {
        return std::tuple{};
    } else {
        return std::tie(view);
    }
}

template <bool Elementwise, AliasMode Mode, bool Masked = false,
          bool Builtin = false, bool... input>
constexpr void with_safe_ios(std::integer_sequence<bool, input...>, auto &run,
                             auto &&...ios) {
    static_assert(sizeof...(input) == sizeof...(ios));
    static_assert(((!input || !alias_output_c<decltype(ios)>) && ...),
                  "An alias policy must be attached to the output.");

    constexpr auto policy = combined_alias_mode_v<Mode, decltype(ios)...>;
    constexpr auto count = (0 + ... + !input);

    // NO_ALIAS excludes overlap only. A built-in kernel must still
    // select before taking offsets and reuse a custom read when even
    // a same-rank singleton axis expands. Keep direct lanes in place
    // and preserve arbitrary callback references and early exits.
    constexpr bool stabilize =
        Builtin && ((input && !direct_view<decltype(to_mdspan(ios))>) || ...);
    if constexpr ((policy == AliasMode::NO_ALIAS && !stabilize) ||
                  (count < 2 && !(input || ...)) ||
                  (policy == AliasMode::AUTO && count == 0)) {
        run(std::forward<decltype(ios)>(ios)...);

    } else {
        const auto views = std::make_tuple(to_mdspan(ios)...);
        const auto outputs = std::apply(
            [&](const auto &...view) {
                return std::tuple_cat(output_ref<input>(view, ios)...);
            },
            views);

        if constexpr (std::tuple_size_v<decltype(outputs)> > 1) {
            std::apply([](const auto &...out) { check_outputs(out...); },
                       outputs);
        }

        with_safe_inputs<std::array{input...}, Elementwise && count == 1,
                         policy, Masked>(views, outputs, run);
    }
}

// User callbacks may read an input after writing the corresponding output.
// Only library kernels with a read-before-write contract can omit that copy.
template <Backend backend, AliasMode mode, bool Escape, bool Elementwise,
          bool Masked, bool Builtin = false,
          ParallelThreshold threshold = general_threshold,
          std::size_t... uranks, bool... input>
constexpr auto
dispatch_batch(auto &&ufunc, std::index_sequence<uranks...> ranks,
               std::integer_sequence<bool, input...> flags, auto &&...ios) {
    static_assert(sizeof...(uranks) == sizeof...(ios));
    bool completed = true;
    const auto run = [&](auto &&...args) {
        // Dispatch consumes the views while temporary arguments are alive.
        const auto result = broadcast(ranks, flags, args...);
        const auto &views = std::get<0>(result);
        const auto &bexts = std::get<1>(result);
        // Check only the validated batch axes. Empty kernel axes still
        // receive one call per batch, e.g. for a reduction identity.
        for (std::size_t i = 0; i < bexts.rank(); ++i)
            if (bexts.extent(i) == 0)
                return;
        const auto apply = [&](const auto &...items) {
            if constexpr (Builtin) {
                static_assert(Elementwise && !Escape);
                return run_builtin<backend, threshold>(ufunc, bexts, flags,
                                                       items...);
            } else {
                constexpr bool custom =
                    !(direct_view<std::remove_cvref_t<decltype(items)>> && ...);
                constexpr auto rank =
                    std::remove_cvref_t<decltype(bexts)>::rank();
                // Even unmasked comparisons and vector or matrix batches
                // can invoke a throwing accessor. Keep any custom views
                // remaining after alias staging on the calling thread.
                constexpr auto selected = custom ? Backend::NATIVE : backend;
                constexpr bool mask_first = Masked && (Escape || custom);
                return batch_impl<selected, rank, Escape, mask_first>(
                    std::forward<decltype(ufunc)>(ufunc), items...);
            }
        };
        if constexpr (Escape) {
            completed = std::apply(apply, views);
        } else {
            std::apply(apply, views);
        }
    };

    with_safe_ios<Elementwise, mode, Masked, Builtin>(
        flags, run, std::forward<decltype(ios)>(ios)...);
    if constexpr (Escape) {
        return completed;
    }
}

template <bool... input>
using scalar_ranks = std::index_sequence<(static_cast<void>(input), 0)...>;

// Keep user-supplied elementwise_batch callbacks on the ordered path.
template <Backend backend, AliasMode mode, ParallelThreshold threshold,
          bool... input>
constexpr void builtin_elementwise_batch(
    auto &kernel, std::integer_sequence<bool, input...> flags, auto &&...ios) {
    dispatch_batch<backend, mode, false, true, true, true, threshold>(
        kernel, scalar_ranks<input...>{}, flags,
        std::forward<decltype(ios)>(ios)...);
}

// Without role flags only const elements are known to be inputs. Reject
// overlapping writable arguments rather than guessing which one to copy.
template <typename... Ts>
using inferred_roles =
    std::integer_sequence<bool, std::is_const_v<typename decltype(to_mdspan(
                                    std::declval<Ts>()))::element_type>...>;

} // namespace detail

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          std::size_t... uranks, bool... input>
constexpr void batch(auto &&ufunc, std::index_sequence<uranks...> ranks,
                     std::integer_sequence<bool, input...> flags,
                     auto &&...ios) {
    detail::dispatch_batch<backend, mode, false, false, false>(
        std::forward<decltype(ufunc)>(ufunc), ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO,
          bool... input>
constexpr void batch(auto &&ufunc, std::integer_sequence<bool, input...> flags,
                     auto &&...ios) {
    batch<backend, mode>(std::forward<decltype(ufunc)>(ufunc),
                         detail::scalar_ranks<input...>{}, flags,
                         std::forward<decltype(ios)>(ios)...);
}

// Built-in scalar kernels read before writing. With HasWhere, the last
// argument is a mask, never an ordinary input inferred from its position.
template <Backend backend, AliasMode mode, bool HasWhere = false, bool... input>
constexpr void elementwise_batch(auto &&ufunc,
                                 std::integer_sequence<bool, input...> flags,
                                 auto &&...ios) {
    detail::dispatch_batch<backend, mode, false, true, HasWhere>(
        std::forward<decltype(ufunc)>(ufunc), detail::scalar_ranks<input...>{},
        flags, std::forward<decltype(ios)>(ios)...);
}

template <AliasMode Mode, mdspan_c View>
template <arithmetic_tensor_c Src>
constexpr View alias_output<Mode, View>::operator=(const Src &src) const {
    const auto in = to_const_mdspan(src);

    assert_same_extents(
        view.extents(),
        get_broadcast_extents(std::index_sequence<0, 0>{}, view, in));

    if (view.empty())
        return view;

    // A tagged assignment follows the explicit copy conversion policy.
    // Validate each original source value, not each broadcast use. A custom
    // integer reader can itself throw while narrowing to its declared dtype.
    using T = typename View::value_type;
    constexpr bool convert =
        integral_c<T> && !bool_c<T> && floating_md_c<decltype(in)>;
    constexpr bool stage =
        !detail::direct_view<decltype(in)> &&
        (convert || detail::checked_integer_input<decltype(in)>);
    const auto assign = [&](const auto &values) {
        if constexpr (convert) {
            if (!detail::batch_impl_native<decltype(in)::rank(), true>(
                    [](auto v) { return is_finite_value(v); }, values))
                throw std::invalid_argument("Nonfinite integer conversion");
        }
        constexpr auto policy = stage ? AliasMode::NO_ALIAS : Mode;
        elementwise_batch<Backend::NATIVE, policy>(
            [&](auto &dst, const auto &value) {
                if constexpr (bool_c<T>)
                    dst = detail::truth(value);
                else if constexpr (convert)
                    dst = modular_integer_cast<T>(value);
                else
                    dst = detail::fp_cast<T>(value);
            },
            std::integer_sequence<bool, false, true>{}, view, values);
    };
    if constexpr (stage) {
        detail::with_stable_input(in, assign);
    } else if constexpr (!detail::direct_view<decltype(in)> &&
                         Mode == AliasMode::NO_ALIAS) {
        if (is_same_extents(in.extents(), view.extents()))
            assign(in);
        else
            detail::with_stable_input(in, assign);
    } else {
        assign(in);
    }

    return view;
}

template <Backend backend = Backend::NATIVE, AliasMode mode = AliasMode::AUTO>
constexpr void batch(auto &&ufunc, auto &&...ios) {
    batch<backend, mode>(std::forward<decltype(ufunc)>(ufunc),
                         detail::inferred_roles<decltype(ios)...>{},
                         std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode, bool... input>
[[nodiscard]] constexpr bool
masked_batch_while(auto &&ufunc, std::integer_sequence<bool, input...> flags,
                   auto &&...ios) {
    return detail::dispatch_batch<Backend::NATIVE, mode, true, true, true>(
        std::forward<decltype(ufunc)>(ufunc), detail::scalar_ranks<input...>{},
        flags, std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO, std::size_t... uranks,
          bool... input>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::index_sequence<uranks...> ranks,
            std::integer_sequence<bool, input...> flags, auto &&...ios) {
    return detail::dispatch_batch<Backend::NATIVE, mode, true, false, false>(
        std::forward<decltype(ufunc)>(ufunc), ranks, flags,
        std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO, bool... input>
[[nodiscard]] constexpr bool
batch_while(auto &&ufunc, std::integer_sequence<bool, input...> flags,
            auto &&...ios) {
    return batch_while<mode>(std::forward<decltype(ufunc)>(ufunc),
                             detail::scalar_ranks<input...>{}, flags,
                             std::forward<decltype(ios)>(ios)...);
}

template <AliasMode mode = AliasMode::AUTO>
[[nodiscard]] constexpr bool batch_while(auto &&ufunc, auto &&...ios) {
    return batch_while<mode>(std::forward<decltype(ufunc)>(ufunc),
                             detail::inferred_roles<decltype(ios)...>{},
                             std::forward<decltype(ios)>(ios)...);
}

} // namespace mdtensor::core
