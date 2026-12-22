/**
 * @file
 * @brief Bind one ordered expression tree to an audited steady-state schedule.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "expression_ir.hpp"
#include "expression_kernels.hpp"
#include "expression_model.hpp"

namespace mdtensor::lazy {
namespace detail {

template <class Node>
void collect_inputs(const Node &node, Input *&next, std::size_t n) {
    if constexpr (!Node::operations) {
        *next++ = Input{view(node.source), n};
    } else {
        collect_inputs(node.left, next, n);
        if constexpr (Node::op != Operation::sin)
            collect_inputs(node.right, next, n);
    }
}

// Storage can be rebound between executions. Never cache even a leaf pointer.
template <class Expr> bool independent(const Expr &expr, Output out) {
    std::array<Input, Expr::leaves + 1> spans{};
    auto *next = spans.data();
    *next++ = Input{out.data_handle(), out.size()};
    collect_inputs(expr, next, out.size());
    for (std::size_t i = 1; i < spans.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            if (core::detail::span_relation(spans[i], spans[j]) !=
                core::detail::overlap_status::disjoint)
                return false;
    return true;
}

// This bound is below both AUTO parallel thresholds, even for sine.
inline constexpr std::size_t short_auto_limit = 128;
static_assert(short_auto_limit < core::detail::arithmetic_threshold.minimum &&
              short_auto_limit < core::detail::sine_threshold.minimum);

template <class Expr, destination Out> class OptimizedAdd {
    using Route = tuning::ExpressionRoute;
    Expr expr_;
    Out &out_;
    std::size_t n_;
    tuning::detail::Guard guard_;
    tuning::ExpressionChoice choice_;
    std::vector<float> scratch_;

    [[nodiscard]] Output output() const { return Output{view(out_), n_}; }

    // Postorder materialization consumes nested leaves before the first
    // user write. Only direct leaf operands of the root can still alias it.
    bool root_disjoint(Output out) const {
        auto safe = [&]<class Node>(const Node &node) {
            if constexpr (Node::operations)
                return true;
            else
                return core::detail::span_relation(Input{view(node.source), n_},
                                                   out) ==
                       core::detail::overlap_status::disjoint;
        };
        if constexpr (Expr::op == Operation::sin)
            return safe(expr_.left);
        else
            return safe(expr_.left) && safe(expr_.right);
    }

    // Inspect the caller's FP controls once, then materialize each node into
    // the private scratch spans without re-entering broadcast dispatch.
    template <bool Protect> void short_auto() {
        auto *next = scratch_.data();
        auto pass = []<Operation Op>(Tag<Op>, Output dst, auto... args) {
            auto *p = dst.data_handle();
            for (std::size_t i = 0; i < dst.size(); ++i)
                p[i] = scalar<Op, Protect>(args.data_handle()[i]...);
        };
        visit(expr_, output(), next, pass, true);
    }

    // Keep this path alias-safe even after a previously disjoint binding
    // changes. A fused plan needs scratch only on this exceptional path.
    unsigned ordinary() {
        if (choice_.route == Route::fused) {
            lazy::eval(expr_, out_);
        } else {
            auto *next = scratch_.data();
            visit(expr_, output(), next, detail::ordinary, true);
        }
        return 0;
    }

  public:
    OptimizedAdd(tuning::Environment env, tuning::ExpressionChoice choice,
                 Expr expr, Out &out)
        : expr_(expr), out_(out), n_(out.size()),
          guard_{env.workers,
                 env.caller_fp.value_or(tuning::detail::fp_mode())},
          choice_(choice) {
        expr_.check(n_);
        if (!env.valid() || !n_ || !choice.supported(env.workers) ||
            !guard_.matches() || !independent(expr_, output()))
            choice_ = {};
        if (choice_.route != Route::fused) {
            if constexpr (Expr::operations > 1) {
                constexpr auto slots = Expr::operations - 1;
                if (n_ > scratch_.max_size() / slots)
                    throw std::length_error("expression scratch overflow");
                scratch_.resize(n_ * slots);
            }
        }
    }

    [[nodiscard]] auto choice() const noexcept { return choice_; }
    [[nodiscard]] auto scratch_size() const noexcept { return scratch_.size(); }

    // Returns the measured team used (one for serial), or zero for an
    // ordinary execution or an undersized team. All branches produce output.
    unsigned execute() {
        if (out_.size() != n_ ||
            (choice_.route != Route::fused &&
             scratch_.size() != n_ * (Expr::operations - 1)))
            throw std::invalid_argument("expression plan length mismatch");
        expr_.check(n_);
        if (!n_)
            return 0;
        const auto [route, backend, workers] = choice_;
        if (route == Route::automatic && n_ <= short_auto_limit &&
            root_disjoint(output())) {
            if (core::detail::protect_subnormals())
                short_auto<true>();
            else
                short_auto<false>();
            return 0;
        }
        if (route == Route::automatic || !guard_.matches() ||
            !independent(expr_, output()))
            return ordinary();
        if (route == Route::fused)
            return run_fused(expr_, output(), backend, workers);
        if (route == Route::prepared)
            return run_prepared(expr_, output(), scratch_.data(), backend,
                                workers);
        return run_direct(expr_, output(), scratch_.data(), backend, workers);
    }
};

// Benchmark-only entry. It exercises the same binding and execution guards.
template <class Expr, destination Out>
[[nodiscard]] auto trial_plan(tuning::Environment env,
                              tuning::ExpressionChoice choice, Expr expr,
                              Out &out) {
    constexpr auto ir = expression_ir<Expr>();
    if (!ir.key ||
        (choice.route == tuning::ExpressionRoute::fused && !ir.fusable))
        throw std::invalid_argument("unsupported expression candidate");
    return OptimizedAdd{env, choice, expr, out};
}

} // namespace detail

// Warm repeated execution only. Existing prepare(planner, workload, ...)
// remains the interface for finite groups and externally paced workloads.
template <detail::expression Expr, detail::destination Out>
    requires(Expr::dynamic && Out::rank_dynamic() == 1)
[[nodiscard]] auto optimize(const tuning::ExpressionModel &model, Expr expr,
                            Out &out) {
    constexpr auto ir = expression_ir<decltype(expr)>();
    const auto choice = model.select(ir, out.size());
    return detail::OptimizedAdd{model.environment(), choice, expr, out};
}

} // namespace mdtensor::lazy
