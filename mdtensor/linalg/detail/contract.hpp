/**
 * @file
 * @brief Shared product accumulation for vector and matrix contractions.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <cstddef>
#include <optional>
#include <type_traits>
#include <utility>

#include "../../math/add.hpp"
#include "../../math/multiply.hpp"

namespace mdtensor::linalg::detail {

enum class product_kind { dot, matmul, matvec, vecmat };

template <typename T>
using product_extents_t =
    typename decltype(core::to_mdspan(std::declval<T>()))::extents_type;

template <typename Out, typename Shape>
concept product_output_shape_c =
    core::nullopt_t_c<Out> ||
    (!core::is_always_different_extents<product_extents_t<Out>, Shape>());

// Reject only statically impossible shapes here. Dynamic dimensions are
// still checked against the actual operands before resolving the output.
template <product_kind Kind, typename A, typename B, typename Out>
[[nodiscard]] consteval bool product_shapes_match() {
    constexpr auto ra = A::rank();
    constexpr auto rb = B::rank();
    constexpr bool dot = Kind == product_kind::dot;
    if constexpr (ra == 0 || rb == 0) {
        // A scalar dot multiplies every element of the other operand.
        using shape = std::conditional_t<ra == 0, B, A>;
        return dot && product_output_shape_c<Out, shape>;
    } else if constexpr ((Kind == product_kind::matvec && ra < 2) ||
                         (Kind == product_kind::vecmat && rb < 2)) {
        return false;
    } else {
        // matvec and vecmat allow batches of vectors. matmul interprets
        // only rank-one arguments as vectors.
        constexpr std::size_t left =
            (Kind == product_kind::vecmat || ra == 1) ? 1 : 2;
        constexpr std::size_t right =
            (Kind == product_kind::matvec || rb == 1) ? 1 : 2;
        using x = core::slice_extents_from_right_t<1, A>;
        using y = core::slice_extents_type_t<rb - right, 1, B>;
        using batch_a = core::slice_extents_from_left_t<ra - left, A>;
        using batch_b = core::slice_extents_from_left_t<rb - right, B>;
        using cols = core::slice_extents_from_right_t<right - 1, B>;

        if constexpr (core::is_always_different_extents<x, y>()) {
            return false;
        } else if constexpr (
            !dot && core::always_cannot_broadcast_extents<batch_a, batch_b>()) {
            return false;
        } else if constexpr (core::nullopt_t_c<Out>) {
            return true;
        } else if constexpr (dot) {
            // Dot concatenates batch axes instead of broadcasting them.
            using rows = core::slice_extents_from_left_t<ra - 1, A>;
            using shape =
                decltype(core::compose_extents(rows{}, batch_b{}, cols{}));
            return product_output_shape_c<Out, shape>;
        } else {
            using batch =
                decltype(core::broadcast_extents(batch_a{}, batch_b{}));
            using rows = core::slice_extents_type_t<ra - left, left - 1, A>;
            using shape =
                decltype(core::compose_extents(batch{}, rows{}, cols{}));
            return product_output_shape_c<Out, shape>;
        }
    }
}

// Only dot accepts explicit operand truncation. Even a vector-vector
// matmul must satisfy multiply's same_kind rule before dispatch to dot.
template <product_kind Kind, typename D, typename A, typename B, typename Out>
concept product_inputs_c =
    core::ufunc_dtype_c<D> && core::arithmetic_tensor_c<A> &&
    core::arithmetic_tensor_c<B> &&
    (Kind == product_kind::dot || core::ufunc_inputs_c<D, A, B>) &&
    core::ufunc_output_c<Out, core::calc_type_t<D, A, B>> &&
    product_shapes_match<Kind, product_extents_t<A>, product_extents_t<B>, Out>();

// Float products and partial sums can overflow even when the final value
// is representable. Widen only after converting each operand to the requested
// dtype, and round back to that dtype even when out has wider storage.
template <core::arithmetic_c T> class product_accumulator {
    using wide_t = std::conditional_t<std::is_same_v<T, float>, double, T>;
    wide_t sum_{};

  public:
    constexpr void add(const auto &x, const auto &y) {
        if constexpr (core::integral_c<T>) {
            // Preserve modular arithmetic and Boolean AND/OR.
            T term{};
            mdtensor::ufunc::multiply_ufunc<T>(x, y, term, std::nullopt);
            mdtensor::ufunc::add_ufunc<T>(sum_, term, sum_, std::nullopt);
        } else {
            const wide_t a = static_cast<T>(x);
            const wide_t b = static_cast<T>(y);
            sum_ += a * b;
        }
    }

    [[nodiscard]] constexpr T value() const { return static_cast<T>(sum_); }
};

} // namespace mdtensor::linalg::detail
