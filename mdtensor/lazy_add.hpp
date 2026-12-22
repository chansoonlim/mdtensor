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
#include "lazy_expression.hpp"

namespace mdtensor::lazy {
namespace detail {

using Policy = std::remove_cv_t<decltype(exec::balanced)>;

} // namespace detail

template <detail::expression Expr, detail::destination Out>
    requires(Expr::add_only && Expr::dynamic && Out::rank_dynamic() == 1)
class AddPlan {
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
        auto add = [&](auto, auto &z, const auto &a, const auto &b) {
            invoke(a, b, z);
        };
        detail::visit(expression_, detail::Output{detail::view(out_), n_}, next,
                      add, true);
    }

  public:
    AddPlan(const tuning::AddPlanner &model, tuning::AddWorkload repetitions,
            Expr expr, Out &out)
        : group_(repetitions.kernels(Expr::operations)), expression_(expr),
          out_(out), n_(out.size()) {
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
    requires(detail::Sum<L, R>::add_only && detail::Sum<L, R>::dynamic &&
             Out::rank_dynamic() == 1)
[[nodiscard]] auto prepare(const tuning::AddPlanner &planner,
                           tuning::AddWorkload repetitions,
                           detail::Sum<L, R> expr, Out &out) {
    return AddPlan{planner, repetitions, expr, out};
}

} // namespace mdtensor::lazy
