/**
 * @file
 * @brief Shared validation and accumulator storage for arithmetic reductions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../../core/base/checked_cast.hpp"
#include "../../core/ufunc/parallel_rows.hpp"
#include "../../creation/full_like.hpp"
#include "../../logic/isnan.hpp"
#include "../../manipulation/copyto.hpp"
#include "../../util/fill.hpp"
#include "../../util/reduction_views.hpp"

namespace mdtensor::detail {

// Validate every shape before reading even a scalar initial or mask.
template <typename Calc, bool Keep>
constexpr auto reduction_result(auto &&out, auto axes, const auto &values,
                                const auto &mask, const auto &initial) {
    static_cast<void>(core::broadcast_to(mask, values.extents()));
    const auto shape = core::make_reduced_extents<Keep>(
        axes, std::index_sequence<0>{}, core::extents<std::uint8_t>{}, values);
    if constexpr (!core::nullopt_t_c<decltype(initial)>)
        static_cast<void>(core::broadcast_to(initial, shape));
    return core::resolve_output<Calc>(std::forward<decltype(out)>(out), shape);
}

// Check the selected values before writing or entering a parallel team.
// Boolean seeds and values both use truth conversion, including NaN and
// infinity. They need neither a range preflight nor a second read.
template <typename Calc, bool ignore_nan>
constexpr void validate_reduction(const auto &values, const auto &mask,
                                  const auto &initial) {
    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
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
        using value_t =
            typename std::remove_cvref_t<decltype(values)>::value_type;
        const auto valid = [](const auto &x, const auto &use) {
            if (!core::detail::where_enabled(use))
                return true;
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

// Avoid launching another team for initialization or final conversion.
// Keep the original AUTO and SIMD policies for other requests.
constexpr core::Backend reduction_setup(core::Backend backend) {
#ifdef MDTENSOR_USE_OPENMP
    if (backend == core::Backend::OPENMP)
        return core::Backend::SIMD;
#endif
    return backend;
}

// A preflight and the reduction must consume the same values. A noalias
// promise excludes overlap, but a custom or volatile reader can change even
// without writes. Save only such operands, before broadcasting them.
template <class Calc, bool IgnoreNaN, bool Preflight = false>
constexpr void with_reduction_inputs(const auto &values, const auto &mask,
                                     const auto &initial, auto &&run) {
    const auto seeded = [&](const auto &seed) {
        const auto execute = [&](const auto &src, const auto &use) {
            validate_reduction<Calc, IgnoreNaN>(src, use, seed);
            run(src, use, seed);
        };
        constexpr bool checked = core::integral_c<Calc> &&
                                 !core::bool_c<Calc> &&
                                 core::floating_tensor_c<decltype(values)>;
        if constexpr (checked || Preflight) {
            if (!values.empty()) {
                const auto selected = [&](const auto &use) {
                    core::detail::with_stable_input(
                        values, [&](const auto &src) { execute(src, use); },
                        use);
                };
                return core::detail::with_stable_input(mask, selected);
            }
        }
        execute(values, mask);
    };
    // An output alias tag changes overlap handling, never how often a
    // broadcast seed is read. Stabilize custom and volatile seeds at their
    // original shape. Direct views still take the allocation-free path.
    if constexpr (!core::detail::direct_view<decltype(core::to_const_mdspan(
                      initial))>) {
        core::detail::with_stable_input(core::to_const_mdspan(initial), seeded);
    } else {
        seeded(initial);
    }
}

#ifdef MDTENSOR_USE_OPENMP

// Each worker updates adjacent columns a row at a time. Walking a whole
// strided column per output would lose both locality and vectorization.
inline void numeric_columns(auto &op, const auto &src, const auto &mask,
                            const auto &out, const auto &...flags) {
    const auto run = [&]<std::size_t>(std::size_t begin, std::size_t end,
                                      const auto &dst) {
        for (decltype(src.extent(0)) i = 0; i < src.extent(0); ++i) {
            const auto *row = &src(i, 0);
            if (mask.stride(1) == 0) {
                const auto use = mask(i, 0);
                if (!core::detail::where_enabled(use))
                    continue;
#pragma omp simd
                for (auto j = begin; j < end; ++j) {
                    op(row[j], dst.data_handle()[j], flags.data_handle()[j]...,
                       use);
                }
            } else {
                for (auto j = begin; j < end; ++j) {
                    const auto use = mask(i, j);
                    if (core::detail::where_enabled(use)) {
                        op(row[j], dst.data_handle()[j],
                           flags.data_handle()[j]..., use);
                    }
                }
            }
        }
    };
    core::detail::split_batch<1>(run, out);
}

#endif

// Keep one team per pass. Each output belongs to a single worker, including
// any readiness flag. No worker can change the order within a reduction.
template <bool Keep, core::Backend Backend, core::AliasMode Mode,
          typename Input, typename Mask, typename... Scratch>
constexpr void reduce_numeric(auto &&prepare, auto &&op, auto axes,
                              const Input &values, auto &out, const Mask &mask,
                              Scratch &...scratch) {
    if (values.empty())
        return prepare();
#ifdef MDTENSOR_USE_OPENMP
    constexpr auto reduced =
        core::detail::reduction_axes<Input::rank(), true>(axes);
    constexpr auto rank = Input::rank() - reduced.size();
    using dest_t = decltype(core::to_mdspan(out));
    if constexpr (Backend == core::Backend::OPENMP && rank > 0 &&
                  core::detail::direct_view<Input> &&
                  core::detail::direct_view<Mask> &&
                  core::detail::direct_view<dest_t> &&
                  dest_t::is_always_unique() &&
                  !std::is_volatile_v<typename dest_t::element_type> &&
                  !std::is_volatile_v<typename Input::element_type> &&
                  !std::is_volatile_v<typename Mask::element_type>) {
        if (!std::is_constant_evaluated() && !omp_in_parallel()) {
            const auto run = [&](const auto &src, const auto &dst,
                                 const auto &use) {
                const auto masks = core::broadcast_to(use, src.extents());
                const auto results = reduction_batch_view<Keep, reduced>(dst);
                // Initialize only after staging any overlapping data and mask.
                prepare();
                if constexpr (Input::rank() == 2 && rank == 1 &&
                              reduced[0] == 0) {
                    // Any scratch flag is a packed tensor in the result shape.
                    if (src.stride(1) == 1 && results.stride(0) == 1) {
                        return numeric_columns(op, src, masks, results,
                                               core::to_mdspan(scratch)...);
                    }
                }
                const auto reduce = [&](const auto &row, const auto &selected,
                                        auto &...outputs) {
                    core::detail::batch_impl_native<reduced.size(), false,
                                                    true>(
                        [&](const auto &x, const auto &enabled) {
                            op(x, outputs..., enabled);
                        },
                        row, selected);
                };
                core::detail::split_batch<rank>(
                    [&]<std::size_t Rank>(std::size_t begin, std::size_t end,
                                          const auto &...views) {
                        core::detail::batch_range<Rank>(reduce, begin, end,
                                                        views...);
                    },
                    reduction_rows<reduced>(src),
                    reduction_rows<reduced>(masks), results,
                    reduction_batch_view<Keep, reduced>(
                        core::to_mdspan(scratch))...);
            };
            return core::detail::with_safe_ios<false, Mode, true>(
                std::integer_sequence<bool, true, false, true>{}, run, values,
                core::to_mdspan(out), mask);
        }
    }
#endif
    using flags =
        std::integer_sequence<bool, true, false,
                              (void(sizeof(Scratch)), false)..., true>;
    core::detail::reduce_masked<Keep, core::Backend::NATIVE, Mode>(
        prepare, op, axes, flags{}, values, out,
        core::detail::scratch_output{scratch}..., mask);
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
        mdtensor::copyto(exec::default_policy.on<backend>(),
                         mdtensor::noalias(result), tmp);
    } else {
        reduce(result);
    }
}

} // namespace mdtensor::detail
