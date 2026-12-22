/**
 * @file
 * @brief Ordered float32 vector expressions with borrowed lvalue leaves.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "math/divide.hpp"
#include "math/multiply.hpp"
#include "math/sin.hpp"
#include "math/subtract.hpp"
#include "static_tuning.hpp"

namespace mdtensor::lazy {
namespace detail {

using Input = mdspan<const float, dims<1>>;
using Output = mdspan<float, dims<1>>;

template <class T>
concept vector = !std::is_volatile_v<T> &&
                 (core::detail::packed_add_vector<std::remove_cv_t<T>> ||
                  tuning::detail::static_vector<std::remove_cv_t<T>>);

template <class T>
concept destination = vector<T> && !std::is_const_v<T> &&
                      !std::is_const_v<typename T::element_type>;

// Tags are persisted in mixed expression keys. Do not renumber.
enum class Operation : unsigned {
    add = 1,
    subtract = 2,
    multiply = 3,
    divide = 4,
    sin = 5
};

template <Operation Op> using Tag = std::integral_constant<Operation, Op>;

template <vector T> struct Leaf {
    static constexpr std::size_t operations = 0, leaves = 1;
    static constexpr bool add_only = true, dynamic = T::rank_dynamic() == 1;
    const T &source;

    void check(std::size_t n) const {
        if (source.size() != n)
            throw std::invalid_argument("lazy expression length mismatch");
    }
};

template <Operation Op, class L, class R> struct Binary {
    static constexpr Operation op = Op;
    static constexpr std::size_t operations = L::operations + R::operations + 1;
    static constexpr std::size_t leaves = L::leaves + R::leaves;
    static constexpr bool add_only =
        Op == Operation::add && L::add_only && R::add_only;
    static constexpr bool dynamic = L::dynamic && R::dynamic;
    L left;
    R right;

    void check(std::size_t n) const {
        left.check(n);
        right.check(n);
    }
};

template <class L, class R> using Sum = Binary<Operation::add, L, R>;

template <class L> struct Sine {
    static constexpr Operation op = Operation::sin;
    static constexpr std::size_t operations = L::operations + 1;
    static constexpr std::size_t leaves = L::leaves;
    static constexpr bool add_only = false, dynamic = L::dynamic;
    L left;

    void check(std::size_t n) const { left.check(n); }
};

template <class T> inline constexpr bool is_expression = false;
template <Operation Op, class L, class R>
inline constexpr bool is_expression<Binary<Op, L, R>> = true;
template <class L> inline constexpr bool is_expression<Sine<L>> = true;
template <class T>
concept expression = is_expression<T>;

// Capture nodes by value, leaves by reference. Binding a temporary owner or
// view would leave the plan dangling after the constructing statement.
template <vector T> constexpr auto capture(T &x) { return Leaf<T>{x}; }
template <vector T> void capture(const T &&) = delete;
template <expression E> constexpr auto capture(E node) { return node; }

template <class T>
concept operand = requires(T &&x) { capture(std::forward<T>(x)); };

template <Operation Op, class A, class B> constexpr auto binary(A &&a, B &&b) {
    auto left = capture(std::forward<A>(a));
    auto right = capture(std::forward<B>(b));
    return Binary<Op, decltype(left), decltype(right)>{left, right};
}

template <class T> auto view(T &x) { return core::to_mdspan(x).data_handle(); }

// Materialize in postorder. No user storage is written until all child
// expressions have completed. Only the root can overlap an input.
template <class Node, class F>
Input visit(const Node &node, Output final, float *&next, F &invoke,
            bool root = false) {
    const auto n = final.size();
    if constexpr (!Node::operations) {
        return Input{view(node.source), n};
    } else {
        auto finish = [&](const auto &...args) {
            Output dst = root ? final : Output{next, n};
            if (!root && n)
                next += n;
            invoke(Tag<Node::op>{}, dst, args...);
            return Input{dst.data_handle(), n};
        };
        auto a = visit(node.left, final, next, invoke);
        if constexpr (Node::op == Operation::sin)
            return finish(a);
        else {
            auto b = visit(node.right, final, next, invoke);
            return finish(a, b);
        }
    }
}

inline constexpr auto ordinary = []<Operation Op>(Tag<Op>, Output dst,
                                                  const auto &...args) {
    if constexpr (Op == Operation::add)
        static_cast<void>(mdtensor::add(args..., dst));
    else if constexpr (Op == Operation::subtract)
        static_cast<void>(mdtensor::subtract(args..., dst));
    else if constexpr (Op == Operation::multiply)
        static_cast<void>(mdtensor::multiply(args..., dst));
    else if constexpr (Op == Operation::divide)
        static_cast<void>(mdtensor::divide(args..., dst));
    else
        static_cast<void>(mdtensor::sin(args..., dst));
};

// Keep every intermediate rounded to float, even when contraction is
// enabled. The protected path reuses the public kernels for DAZ/FTZ.
template <Operation Op, bool Protect>
inline float scalar(const auto &...values) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    float result{};
    if constexpr (Op == Operation::add)
        ufunc::add_ufunc<float, Protect>(values..., result, std::nullopt);
    else if constexpr (Op == Operation::subtract)
        ufunc::subtract_ufunc<float, Protect>(values..., result, std::nullopt);
    else if constexpr (Op == Operation::multiply)
        ufunc::multiply_ufunc<float, Protect>(values..., result, std::nullopt);
    else if constexpr (Op == Operation::divide)
        ufunc::divide_ufunc<float, Protect>(values..., result, std::nullopt);
    else
        ufunc::sin_ufunc<float>(values..., result, std::nullopt);
#if defined(REAL_GCC) && REAL_GCC >= 12
    if constexpr (Op == Operation::multiply)
        return __builtin_assoc_barrier(result);
#ifdef __ASSOCIATIVE_MATH__
    return __builtin_assoc_barrier(result);
#endif
#else
    if constexpr (Op == Operation::multiply) {
        const volatile float rounded = result;
        return rounded;
    }
#if defined(__ASSOCIATIVE_MATH__) || defined(_M_FP_FAST)
    const volatile float rounded = result;
    return rounded;
#endif
#endif
    return result;
}

template <Operation Op, class... Children>
auto bind_operation(Tag<Op>, Children... child) {
    return [=](std::size_t i, auto protect) {
        return scalar<Op, decltype(protect)::value>(child(i, protect)...);
    };
}

inline auto read_lane(const float *data) {
    return [data](std::size_t i, auto) { return data[i]; };
}

template <class Expr> auto bind_lanes(const Expr &expr) {
    if constexpr (!Expr::operations)
        return read_lane(view(expr.source));
    else if constexpr (Expr::op == Operation::sin)
        return bind_operation(Tag<Expr::op>{}, bind_lanes(expr.left));
    else
        return bind_operation(Tag<Expr::op>{}, bind_lanes(expr.left),
                              bind_lanes(expr.right));
}

} // namespace detail

template <detail::operand A, detail::operand B>
[[nodiscard]] constexpr auto add(A &&a, B &&b) {
    return detail::binary<detail::Operation::add>(std::forward<A>(a),
                                                  std::forward<B>(b));
}

template <detail::operand A, detail::operand B>
[[nodiscard]] constexpr auto subtract(A &&a, B &&b) {
    return detail::binary<detail::Operation::subtract>(std::forward<A>(a),
                                                       std::forward<B>(b));
}

template <detail::operand A, detail::operand B>
[[nodiscard]] constexpr auto multiply(A &&a, B &&b) {
    return detail::binary<detail::Operation::multiply>(std::forward<A>(a),
                                                       std::forward<B>(b));
}

template <detail::operand A, detail::operand B>
[[nodiscard]] constexpr auto divide(A &&a, B &&b) {
    return detail::binary<detail::Operation::divide>(std::forward<A>(a),
                                                     std::forward<B>(b));
}

template <detail::operand A> [[nodiscard]] constexpr auto sin(A &&a) {
    auto child = detail::capture(std::forward<A>(a));
    return detail::Sine<decltype(child)>{child};
}

template <detail::expression Expr, detail::destination Out>
void eval(Expr expr, Out &out) {
    const auto n = out.size();
    expr.check(n);
    if (!n)
        return;
    if constexpr (Out::rank_dynamic() == 0 && Out::static_extent(0) <= 64) {
        // One bounded snapshot protects even shifted aliases. No heap
        // storage, dispatch table or parallel region for short fixed outputs.
        constexpr auto count = Out::static_extent(0);
        std::array<float, count> values;
        const auto lane = detail::bind_lanes(expr);
        // GCC can contract through a scalar barrier after vectorization.
        auto run = [&](auto protect)
#ifdef REAL_GCC
                       __attribute__((optimize("fp-contract=off")))
#endif
        {
            for (std::size_t i = 0; i < count; ++i)
                values[i] = lane(i, protect);
        };
        if (core::detail::protect_subnormals())
            run(std::true_type{});
        else
            run(std::false_type{});
        auto *dst = detail::view(out);
        for (std::size_t i = 0; i < count; ++i)
            dst[i] = values[i];
    } else {
        std::vector<float> scratch;
        if constexpr (Expr::operations > 1) {
            constexpr auto slots = Expr::operations - 1;
            if (n > scratch.max_size() / slots)
                throw std::length_error("lazy expression scratch overflow");
            scratch.resize(n * slots);
        }
        auto *next = scratch.data();
        detail::visit(expr, detail::Output{detail::view(out), n}, next,
                      detail::ordinary, true);
    }
}

} // namespace mdtensor::lazy
