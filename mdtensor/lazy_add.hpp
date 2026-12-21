/**
 * @file
 * @brief Deferred, ordered additions on dynamic float vectors.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "add_planner.hpp"

namespace mdtensor::lazy {
namespace detail {

using Input = mdspan<const float, dims<1>>;
using Output = mdspan<float, dims<1>>;
using Policy = std::remove_cv_t<decltype(exec::balanced)>;

template <class T>
concept vector = !std::is_volatile_v<T> &&
                 core::detail::packed_add_vector<std::remove_cv_t<T>>;

template <class T>
concept destination = vector<T> && !std::is_const_v<T> &&
                      !std::is_const_v<typename T::element_type>;

template <vector T> struct Leaf {
    static constexpr std::size_t operations = 0;
    const T &source;

    void check(std::size_t n) const {
        if (source.size() != n)
            throw std::invalid_argument("lazy add length mismatch");
    }
};

template <class L, class R> struct Sum {
    static constexpr std::size_t operations = L::operations + R::operations + 1;
    L left;
    R right;

    void check(std::size_t n) const {
        left.check(n);
        right.check(n);
    }
};

// Only an lvalue can provide storage. Subexpressions are always captured by
// value, so add(add(a,b),c) has no reference to the temporary inner node.
template <vector T> constexpr auto capture(T &x) { return Leaf<T>{x}; }
template <vector T> void capture(const T &&) = delete;

template <class L, class R> constexpr auto capture(Sum<L, R> node) {
    return node;
}

template <class T>
concept operand = requires(T &&x) { capture(std::forward<T>(x)); };

template <class T> auto view(T &x) {
    return core::to_mdspan(x).data_handle();
}

// Child results occupy disjoint scratch slices. Only the last call writes
// the user's output. Ordinary add protects any overlap at that boundary.
template <class Node, class F>
Input visit(const Node &node, Output final, float *&next, F &invoke,
            bool root = false) {
    const auto n = final.size();
    if constexpr (!Node::operations) {
        return Input{view(node.source), n};
    } else {
        auto a = visit(node.left, final, next, invoke);
        auto b = visit(node.right, final, next, invoke);
        Output dst = root ? final : Output{next, n};
        if (!root && n)
            next += n;
        invoke(a, b, dst);
        return Input{dst.data_handle(), n};
    }
}

} // namespace detail

template <detail::operand A, detail::operand B>
[[nodiscard]] constexpr auto add(A &&a, B &&b) {
    return detail::Sum{detail::capture(std::forward<A>(a)),
                       detail::capture(std::forward<B>(b))};
}

template <class Expr, detail::destination Out> class AddPlan {
    using Route = tuning::AddRoute;
    std::shared_ptr<const tuning::Context> direct_;
    tuning::AddWorkload group_;
    Expr expression_;
    Out &out_;
    std::size_t n_;
    std::vector<float> scratch_;
    Route route_ = Route::automatic;
    std::optional<tuning::PreparedAdd<detail::Policy>> prepared_;

    void walk(auto &&invoke) {
        auto *next = scratch_.data();
        detail::visit(expression_, detail::Output{detail::view(out_), n_},
                      next, invoke, true);
    }

  public:
    AddPlan(const tuning::AddPlanner &model, tuning::AddWorkload repetitions,
            Expr expr, Out &out)
        : group_(repetitions.kernels(Expr::operations)),
          expression_(expr), out_(out), n_(out.size()) {
        expression_.check(n_);
        if constexpr (Expr::operations > 1) {
            constexpr auto slots = Expr::operations - 1;
            if (n_ > scratch_.max_size() / slots)
                throw std::length_error("lazy add scratch is too large");
            scratch_.resize(n_ * slots);
        }
        route_ = model.costs(group_, n_).route();
        if (route_ == Route::automatic)
            return;
        // One homogeneous group shares one selection. Never time or perform
        // the arithmetic during planning. Recheck bindings on every execution.
        const auto ctx = model.bind(group_);
        walk([&](const auto &a, const auto &b, auto &z) {
            if (!core::detail::packed_add_length(a, b, z)) {
                route_ = Route::automatic;
            } else if (route_ == Route::prepared && !prepared_) {
                prepared_ = ctx->prepare_add(exec::balanced, a, b, z);
                if (!prepared_->has_selection())
                    route_ = Route::automatic;
            }
        });
        if (route_ == Route::direct)
            direct_ = ctx;
    }

    [[nodiscard]] auto workload() const noexcept { return group_; }
    [[nodiscard]] auto route() const noexcept { return route_; }

    // The owner or view objects may be rebound to live, equal-length storage.
    // All shapes are checked before a single element is written.
    void execute() {
        if (out_.size() != n_ || scratch_.size() != n_ * (Expr::operations - 1))
            throw std::invalid_argument("lazy add plan mismatch");
        expression_.check(n_);
        if (route_ == Route::prepared) {
            prepared_->with_executor([&](auto execute) { walk(execute); });
        } else if (direct_) {
            walk([&](const auto &a, const auto &b, auto &z) {
                static_cast<void>(direct_->add(exec::balanced, a, b, z));
            });
        } else {
            walk([](const auto &a, const auto &b, auto &z) {
                static_cast<void>(mdtensor::add(a, b, z));
            });
        }
    }
};

template <class L, class R, detail::destination Out>
[[nodiscard]] auto prepare(const tuning::AddPlanner &planner,
                           tuning::AddWorkload repetitions,
                           detail::Sum<L, R> expr, Out &out) {
    return AddPlan{planner, repetitions, expr, out};
}

template <class L, class R, detail::destination Out>
void eval(detail::Sum<L, R> expr, Out &out) {
    prepare({}, tuning::AddWorkload::first(), expr, out).execute();
}

} // namespace mdtensor::lazy
