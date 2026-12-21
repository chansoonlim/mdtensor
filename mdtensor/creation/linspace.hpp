/**
 * @file
 * @brief Linspace utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <limits>
#include <type_traits>

#include "../core/base/checked_cast.hpp"
#include "../manipulation/transpose.hpp"
#include "../math/detail/tiny_ratio.hpp"
#include "detail/arguments.hpp"
#include "detail/sequence.hpp"

namespace mdtensor {
namespace detail {

// NumPy floors integer samples, including negative fractions. Keep the
// computation floating until the final conversion, even with a wider out.
template <typename Result, std::floating_point F>
[[nodiscard]] constexpr Result linspace_cast(F x) {
    if constexpr (core::floating_c<Result>) {
        return core::detail::fp_cast<Result>(x);
    } else if constexpr (core::bool_c<Result>) {
        if (!core::is_finite_value(x))
            throw std::invalid_argument("linspace sample outside dtype");
        return core::detail::truth(x);
    } else {
        if constexpr (std::is_unsigned_v<Result>) {
            if (core::cmp_less(x, F{0})) {
                // Convert the floored signed integer modulo the output width.
                return static_cast<Result>(linspace_cast<std::intmax_t>(x));
            }
        }
        auto value = core::checked_integer_cast<Result>(x);
        if (core::cmp_less(x, static_cast<F>(value))) {
            if (value == std::numeric_limits<Result>::lowest()) {
                throw std::invalid_argument("linspace sample outside dtype");
            }
            --value;
        }
        return value;
    }
}

// For finite endpoints, halving first preserves rounding at the overflow
// boundary. A difference just above max() can still round down to max().
template <std::floating_point F>
[[nodiscard]] constexpr bool linspace_delta_overflows(F first, F last) {
    constexpr F limit = std::numeric_limits<F>::max() / 2;
    F half = last / 2 - first / 2;
    if (!std::is_constant_evaluated()) {
        // Reassociation can move one endpoint across the comparison.
        const volatile F rounded = half;
        half = rounded;
    }
    return half > limit || half < -limit;
}

// A nonfinite start yields NaN at every interpolated sample. Handle it
// before subtraction so inf - inf is also valid in constant evaluation.
template <std::floating_point F>
[[nodiscard]] constexpr F linspace_delta(F first, F last) {
    using limits = std::numeric_limits<F>;
    if (!core::is_finite_value(first)) {
        return limits::quiet_NaN();
    }
    if (!core::is_finite_value(last)) {
        return last;
    }
    if (std::is_constant_evaluated() && linspace_delta_overflows(first, last)) {
        return last < first ? -limits::infinity() : limits::infinity();
    }
    return core::detail::fp_sum(last, -first);
}

// A rounded reciprocal can move a sample across an integer boundary or
// reverse a floating midpoint's sign. Round the quotient before multiplying.
template <std::floating_point F>
[[nodiscard]] constexpr F linspace_ratio(F value, F divisor) {
    if (!std::is_constant_evaluated()) {
        if constexpr (core::detail::binary_float<F>) {
            if (core::detail::tiny_ratio_possible(value, divisor))
                return core::detail::tiny_ratio(value, divisor);
        }
        const volatile F denom = divisor;
        const volatile F ratio = value / denom;
        return ratio;
    }
    return value / divisor;
}

template <typename Result, std::floating_point F, typename Index>
constexpr void with_linspace_samples(F first, F last, Index num, bool endpoint,
                                     bool scale_index, const auto &line,
                                     auto run) {
    const Index intervals = endpoint ? num - 1 : num;
    // NumPy evaluates start + 0 * step even for a single sample. Preserve
    // its zero sign and handle nonfinite offsets without evaluating 0 * inf.
    const F delta = linspace_delta(first, last);
    const bool finite = core::is_finite_value(delta);
    const F divisor = num == 1 ? F{1} : static_cast<F>(intervals);
    const F step = finite ? linspace_ratio(delta, divisor) : F{0};

    // Outside this range cancellation cannot produce a subnormal sum
    // and the smallest nonzero index fraction is at least 2^-64.
    const bool protect = [&] {
        if constexpr (core::detail::binary_float<F>) {
            constexpr F limit = std::numeric_limits<F>::min() * F{0x1p64};
            const auto tiny = [](F x) {
                return core::detail::truth(x) &&
                       core::detail::fp_magnitude(x) <
                           core::detail::fp_magnitude(limit);
            };
            return tiny(first) || tiny(delta);
        }
        return false;
    }();
    const bool scaled = scale_index || !core::detail::truth(step);

    if constexpr (core::detail::binary_float<F> && std::same_as<F, Result>) {
        if (!std::is_constant_evaluated() && !protect && !scaled && finite &&
            fill_sequence<0>(line, intervals, first, step)) {
            if (endpoint)
                line(intervals) = last;
            return;
        }
    }

    const auto sample = [=](Index i, bool preserve) {
        if (i != 0 && i == intervals) {
            return linspace_cast<Result>(last);
        }
        if (!finite) {
            constexpr F nan = std::numeric_limits<F>::quiet_NaN();
            return linspace_cast<Result>(i == 0 ? nan : delta);
        }

        const F index = static_cast<F>(i);
        const F factor = scaled ? linspace_ratio(index, divisor) : index;
        const F width = scaled ? delta : step;
        const F offset = preserve ? core::detail::fp_product(factor, width)
                                  : factor * width;

        // Match NumPy's separate multiply and add for every dtype. Fusing
        // them can make a symmetric midpoint nonzero even before flooring.
        if (!std::is_constant_evaluated()) {
            // GCC 14 may still contract a vectorized loop through
            // __builtin_assoc_barrier when targeting native FMA.
            const volatile F rounded = offset;
            if (preserve)
                return linspace_cast<Result>(
                    core::detail::fp_sum(first, static_cast<F>(rounded)));
            return linspace_cast<Result>(first + rounded);
        }
        return linspace_cast<Result>(first + offset);
    };
    // Select once per line so ordinary samples execute a straight loop.
    if (protect)
        run([&](Index i) { return sample(i, true); });
    else
        run([&](Index i) { return sample(i, false); });
}

} // namespace detail

template <std::int64_t axis = 0, core::ufunc_dtype_c dtype = void,
          core::policy_c P, detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(P, detail::creation_shape_c auto &&shape,
                                      detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    const auto exts = core::to_extents(std::forward<decltype(shape)>(shape));
    using exts_t = std::remove_cvref_t<decltype(exts)>;

    static_assert(exts_t::rank() == 1,
                  "The extents for linspace must be a 1D tensor.");

    const auto start_mds =
        core::to_const_mdspan(std::forward<decltype(start)>(start));
    const auto stop_mds =
        core::to_const_mdspan(std::forward<decltype(stop)>(stop));
    const auto bexts = core::get_broadcast_extents(std::index_sequence<0, 0>{},
                                                   start_mds, stop_mds);

    constexpr auto rank = decltype(bexts)::rank();
    constexpr auto baxis =
        static_cast<std::size_t>(core::bounding_index(axis, rank));

    // Infer interpolation precision from the endpoints. Integer pairs
    // use double. A wider floating dtype can also recover a finite
    // interval whose length would overflow the endpoint type.
    using calc_t =
        core::divide_calc_type_t<void, decltype(start_mds), decltype(stop_mds)>;
    using result_t = core::calc_type_t<dtype, calc_t>;

    auto out_md = core::resolve_output<result_t>(
        core::forward_output<out_t>(out),
        core::compose_extents(
            core::slice_extents_from_left<baxis>(bexts), exts,
            core::slice_extents_from_right<rank - baxis>(bexts)));

    if (out_md.size() == 0) {
        return out_md;
    }

    // Move the sample axis to the end of a view. Each batch item now writes
    // one line, without allocating tensors for the difference and step.
    const auto lines = [&]<std::size_t... Is>(std::index_sequence<Is...>) {
        if constexpr (baxis == rank) {
            return core::to_output_mdspan(out_md);
        } else {
            return mdtensor::transpose(
                out_md,
                std::index_sequence<(Is < baxis ? Is : Is + 1)..., baxis>{});
        }
    }(std::make_index_sequence<rank>{});

    const auto num = exts.extent(0);
    // Keep ordinary interpolation in the endpoint type, even for wider
    // results. Check the difference before evaluating it in a narrow type
    // so that overflowing finite intervals also work in constant evaluation.
    const auto with_precision = [](auto start, auto stop, auto run) {
        const auto a = core::detail::fp_cast<calc_t>(start);
        const auto b = core::detail::fp_cast<calc_t>(stop);
        if constexpr (std::numeric_limits<result_t>::max_exponent >
                      std::numeric_limits<calc_t>::max_exponent) {
            if (core::is_finite_value(a) && core::is_finite_value(b) &&
                detail::linspace_delta_overflows(a, b)) {
                return run(static_cast<result_t>(a), static_cast<result_t>(b));
            }
        }
        return run(a, b);
    };

    const auto generate = [&](const auto &first_view, const auto &last_view) {
        // NumPy scales the index first for the entire broadcast if *any*
        // step is zero. This changes rounding in other columns too. Inspect
        // the endpoint pairs without materializing a difference or step array.
        bool scale_index = false;
        if constexpr (rank > 0) {
            const auto intervals = endpoint ? num - 1 : num;
            if (intervals > 1) {
                scale_index = !core::batch_while(
                    [=](auto a, auto b) {
                        return with_precision(a, b, [=](auto lo, auto hi) {
                            const auto delta = detail::linspace_delta(lo, hi);
                            const auto n = static_cast<decltype(lo)>(intervals);
                            return !core::is_finite_value(delta) ||
                                   core::detail::truth(
                                       detail::linspace_ratio(delta, n));
                        });
                    },
                    first_view, last_view);
            }
        }

        const auto with_samples = [=](auto a, auto b, const auto &line,
                                      auto run) {
            with_precision(a, b, [&](auto lo, auto hi) {
                detail::with_linspace_samples<result_t>(
                    lo, hi, num, endpoint, scale_index, line, run);
            });
        };
        if constexpr (core::integral_c<result_t>) {
            // The interpolated sequence is monotone. Check its extremes and any
            // explicit endpoint before the first write or parallel dispatch.
            core::batch(
                [&](auto a, auto b) {
                    with_samples(a, b, std::nullopt, [&](auto sample) {
                        static_cast<void>(sample(0));
                        static_cast<void>(sample(num - 1));
                        if (endpoint && num > 2)
                            static_cast<void>(sample(num - 2));
                    });
                },
                std::integer_sequence<bool, true, true>{}, first_view,
                last_view);
        }

        constexpr auto policy = core::alias_mode_v<out_t>;
        core::batch<P::backend, policy>(
            [=](auto a, auto b, const auto &line) {
                with_samples(a, b, line, [&](auto sample) {
                    using line_t = std::remove_cvref_t<decltype(line)>;
                    using index_t = typename line_t::index_type;
                    using dst_t = typename line_t::value_type;
                    for (index_t i = 0; i < line.extent(0); ++i) {
                        line(i) = core::detail::fp_cast<dst_t>(sample(i));
                    }
                });
            },
            std::index_sequence<0, 0, 1>{},
            std::integer_sequence<bool, true, true, false>{}, first_view,
            last_view, lines);
    };
    core::detail::with_stable_inputs(start_mds, stop_mds, generate);

    return out_md;
}

template <std::size_t num, std::int64_t axis = 0,
          core::ufunc_dtype_c dtype = void, core::policy_c P,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(P policy,
                                      detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<axis, dtype>(
        policy, core::extents<std::size_t, num>{},
        std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

template <std::int64_t axis = 0, core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(detail::creation_shape_c auto &&shape,
                                      detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<axis, dtype>(
        exec::default_policy, std::forward<decltype(shape)>(shape),
        std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

template <std::size_t num, std::int64_t axis = 0,
          core::ufunc_dtype_c dtype = void,
          detail::creation_output_c out_t = std::nullopt_t>
[[nodiscard]] constexpr auto linspace(detail::creation_source_c auto &&start,
                                      detail::creation_source_c auto &&stop,
                                      const bool endpoint = true,
                                      out_t &&out = out_t{std::nullopt}) {
    return mdtensor::linspace<num, axis, dtype>(
        exec::default_policy, std::forward<decltype(start)>(start),
        std::forward<decltype(stop)>(stop), endpoint, std::forward<out_t>(out));
}

} // namespace mdtensor
