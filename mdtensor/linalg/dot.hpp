/**
 * @file
 * @brief Scalar multiplication and vector contractions for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../core/base/checked_cast.hpp"
#include "../manipulation/transpose.hpp"
#include "../util/fill.hpp"
#include "detail/contract.hpp"

namespace mdtensor::linalg {
namespace detail {

template <typename Calc, typename View>
constexpr void with_dot_operand(const View &v, auto &&run) {
    if constexpr (core::integral_c<Calc> && !core::bool_c<Calc> &&
                  core::floating_md_c<View>) {
        // Conversion is checked before the first write. Only custom or
        // volatile reads need storage to guarantee the same values are used.
        core::detail::with_stable_input(v, [&](const auto &values) {
            if (!core::batch_while(
                    [](typename View::value_type x) {
                        return core::integer_castable<Calc>(x);
                    },
                    values)) {
                throw std::invalid_argument(
                    "dot operand outside integer range");
            }
            run(values);
        });
    } else if constexpr (core::detail::checked_integer_input<View>) {
        // A floating proxy can also require a check at the declared
        // integer dtype, before promotion to the dot calculation type.
        core::detail::with_stable_input(v, run);
    } else {
        run(v);
    }
}

template <typename Calc>
constexpr void with_dot_operands(const auto &a, const auto &b, auto &&run) {
    with_dot_operand<Calc>(a, [&](const auto &x) {
        with_dot_operand<Calc>(b, [&](const auto &y) { run(x, y); });
    });
}

template <std::size_t extra, core::mdspan_c View>
[[nodiscard]] constexpr auto dot_rows(const View &a) {
    constexpr auto rank = View::rank();
    if constexpr (rank == 1 || extra == 0) {
        return a;

    } else {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return core::expand_dims(a,
                                     std::index_sequence<(rank - 1 + I)...>{});
        }(std::make_index_sequence<extra>{});
    }
}

template <core::mdspan_c View>
[[nodiscard]] constexpr auto dot_columns(const View &b) {
    constexpr auto rank = View::rank();

    if constexpr (rank == 1) {
        return b;

    } else {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return mdtensor::transpose(
                b, std::index_sequence<I..., rank - 1, rank - 2>{});
        }(std::make_index_sequence<rank - 2>{});
    }
}

} // namespace detail

namespace ufunc {

template <core::arithmetic_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr calc_t dot_ufunc(const auto &x, const auto &y) {
    return detail::contract<calc_t, calc_t, accuracy>(
        x.extent(0), [&](auto i) { return detail::product_element(x, i); },
        [&](auto i) { return detail::product_element(y, i); });
}

} // namespace ufunc

/// An explicit dot<dtype> is a C++ extension. For a non-bool integer dtype,
/// each floating operand is truncated toward zero before multiplication.
/// For example, dot<int>(2.9, 3.9) returns 6. Nonfinite inputs or truncated
/// values outside the integer range throw std::invalid_argument before writing.
/// matmul, matvec and vecmat use multiply's same_kind input rule instead.
template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto dot(P exec, auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::dot, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    constexpr auto backend = P::backend;
    const auto a = core::to_const_mdspan(std::forward<decltype(in1)>(in1));
    const auto b = core::to_const_mdspan(std::forward<decltype(in2)>(in2));

    constexpr auto ra = decltype(a)::rank();
    constexpr auto rb = decltype(b)::rank();
    constexpr auto policy = core::alias_mode_v<out_t>;

    using calc_t = core::calc_type_t<dtype, decltype(a), decltype(b)>;

    if constexpr (ra == 0 || rb == 0) {
        const auto shape = [&] {
            if constexpr (ra == 0) {
                return b.extents();

            } else {
                return a.extents();
            }
        }();

        auto result = core::resolve_output<calc_t>(
            core::forward_output<out_t>(out), shape);

        if (core::extents_size(shape) == 0)
            return result;

        // Snapshot rank-zero values before alias handling can try to copy a
        // proxy. The accessor's reference itself need not be arithmetic.
        const auto operand = []<class V>(const V &v) {
            if constexpr (V::rank() == 0) {
                return static_cast<typename V::value_type>(v());
            } else {
                return v;
            }
        };
        constexpr bool binary =
            std::same_as<calc_t, float> || std::same_as<calc_t, double>;
        bool protect = binary && core::detail::protect_subnormals();
#ifdef MDTENSOR_USE_OPENMP
        // Workers may have different floating-point modes. Use the safe
        // kernel for the entire team, without querying MXCSR in each lane.
        constexpr auto rank = decltype(shape)::rank();
        if constexpr (binary && rank > 0) {
            if (!std::is_constant_evaluated() && !protect)
                protect =
                    core::detail::select_elementwise_backend(
                        backend, shape.extent(0), shape.extent(rank - 1),
                        core::extents_size(shape)) == core::Backend::OPENMP;
        }
#endif
        const auto multiply = [=](typename decltype(a)::value_type x,
                                  typename decltype(b)::value_type y, auto &dst,
                                  const auto &where) {
            if constexpr (binary) {
                if (protect) {
                    const auto product = detail::scalar_product(
                        detail::product_input<calc_t>(x),
                        detail::product_input<calc_t>(y));
                    using out_type = std::remove_cvref_t<decltype(dst)>;
                    dst = detail::product_result<out_type>(product);
                    return;
                }
            }
            mdtensor::ufunc::multiply_ufunc<calc_t>(x, y, dst, where);
        };
        detail::with_dot_operands<calc_t>(
            a, b, [&](const auto &x, const auto &y) {
                static_cast<void>(
                    core::detail::apply_elementwise<calc_t, backend, policy>(
                        multiply, result, std::nullopt, operand(x),
                        operand(y)));
            });

        return result;

    } else {
        const auto columns = detail::dot_columns(b);

        core::assert_same_extents(
            core::slice_extents_from_right<1>(a.extents()),
            core::slice_extents_from_right<1>(columns.extents()));

        const auto shape = core::compose_extents(
            core::slice_extents_from_left<ra - 1>(a.extents()),
            core::slice_extents_from_left<rb - 1>(columns.extents()));

        auto result = core::resolve_output<calc_t>(
            core::forward_output<out_t>(out), shape);

        if (core::extents_size(shape) == 0) {
            return result;
        }

        if (a.extent(ra - 1) == 0) {
            mdtensor::fill(exec, result, calc_t{});
            return result;
        }

        constexpr bool scalar_result = ra == 1 && rb == 1;
        constexpr auto staging =
            scalar_result && policy == core::AliasMode::AUTO
                ? core::AliasMode::NO_ALIAS
                : policy;

        using storage_t =
            typename decltype(core::to_mdspan(result))::value_type;
        detail::with_dot_operands<calc_t>(
            a, columns, [&](const auto &rows, const auto &cols) {
                detail::product_batch<backend, staging>(
                    [](const auto &x, const auto &y, auto &&dst) {
                        dst = detail::product_result<storage_t>(
                            ufunc::dot_ufunc<calc_t, P::accuracy>(x, y));
                    },
                    std::index_sequence<1, 1, 0>{},
                    detail::dot_rows<rb - 1>(rows), cols, result);
            });

        return result;
    }
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto dot(auto &&in1, auto &&in2,
                                 out_t &&out = out_t{std::nullopt})
    requires detail::product_inputs_c<detail::product_kind::dot, dtype,
                                      decltype(in1), decltype(in2), out_t>
{
    return mdtensor::linalg::dot<dtype>(
        exec::default_policy, std::forward<decltype(in1)>(in1),
        std::forward<decltype(in2)>(in2), std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
