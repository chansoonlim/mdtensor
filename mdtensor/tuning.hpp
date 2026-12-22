/**
 * @file
 * @brief Opt-in, measured dispatch for add with a caller-owned destination.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/dispatch/profile.hpp"
#include "math/add.hpp"

namespace mdtensor::tuning {

enum class Reason {
    baseline,
    unsupported,
    environment_changed,
    profile_miss,
    plan_mismatch,
    measured
};

struct Decision {
    // AUTO means no loop ran (empty output or false scalar mask).
    Backend backend = Backend::AUTO;
    bool hit = false;
    Reason reason = Reason::baseline;
};

namespace detail {

// The ordinary add overload remains the authority for type conversions,
// output writability and masks. Only the out= form can return a Decision.
template <class A, class B, class Out>
concept add_call =
    core::arithmetic_tensor_c<A> && core::arithmetic_tensor_c<B> &&
    !core::nullopt_t_c<Out> &&
    core::ufunc_output_c<Out, core::calc_type_t<void, A, B>>;

struct Candidate {
    Backend backend = Backend::AUTO;
    Reason reason = Reason::baseline;
};

template <class T>
concept packed_vector = core::detail::packed_add_vector<T>;

template <class P, class A, class B, class Out, class Where>
inline constexpr bool supported =
    core::detail::packed_add_call<P, A, B, Out, Where>;

inline std::size_t length(const auto &a, const auto &b, const auto &out) {
    return core::detail::packed_add_length(a, b, out);
}

// The dynamic kernel only needs to return the actual backend. Keep
// Decision construction with the caller. On GCC, inlining the full set
// of scalar, SIMD and OpenMP loops into both entry points duplicates
// their code and spills the aggregate return value even on a miss.
#if defined(REAL_GCC)
[[gnu::noinline]]
#endif
inline Backend observed_packed(const auto &a, const auto &b, auto &&out,
                               Backend requested) {
    auto actual = Backend::AUTO;
    auto call = core::detail::routed_kernel{
        core::detail::packed_add_kernel(), requested, actual};
    core::detail::run_packed_add<Backend::AUTO>(call, a, b, out);
    return actual;
}

// Requires nonempty, matching, pairwise disjoint packed operands.
template <Backend Choice>
inline Decision run_fixed(const auto &a, const auto &b, auto &&out,
                          Candidate choice = {}) {
    if constexpr (Choice == Backend::AUTO) {
        const auto actual = observed_packed(a, b, out, choice.backend);
        const bool hit = choice.reason == Reason::measured &&
                         actual == choice.backend;
        return {actual, hit, choice.reason};
    } else {
        auto kernel = core::detail::packed_add_kernel();
        core::detail::run_packed_add<Choice>(kernel, a, b, out);
        return {Choice, true, Reason::measured};
    }
}

template <core::policy_c P, class A, class B, class Out, class Where>
constexpr Decision run(P, const A &a, const B &b, Out &&out,
                       const Where &where, Candidate choice) {
    using T = core::calc_type_t<void, const A &, const B &>;
    Decision result{Backend::AUTO, false, choice.reason};
    auto kernel = core::detail::routed_kernel{
        core::detail::add_kernel<T>(), Backend::AUTO, result.backend};
    // Dispatch inside the same shape, alias, mask and FP machinery as add.
    static_cast<void>(
        core::detail::apply_elementwise<T, P::backend, core::AliasMode::AUTO,
                                        core::detail::arithmetic_threshold>(
            kernel, std::forward<Out>(out), where, a, b));
    return result;
}

struct Guard {
    std::uint32_t workers{};
    std::uint64_t fp{};

    [[nodiscard]] bool matches() const noexcept {
        if (!workers || fp_mode() != fp)
            return false;
#ifdef MDTENSOR_USE_OPENMP
        return omp_get_level() == 0 && !omp_get_dynamic() &&
               (workers == 1 || omp_get_max_active_levels() > 0) &&
               std::cmp_equal(omp_get_max_threads(), workers) &&
               std::cmp_greater_equal(omp_get_thread_limit(), workers);
#else
        return workers == 1;
#endif
    }
};

// A miss has no preferred backend. Specialize the packed loop for AUTO
// independently of measured hits, preserving the actual loop and reason.
// Recheck the current arguments before any write, including nested calls.
template <core::policy_c P, class A, class B, class Out>
constexpr Decision run_baseline(P p, const A &a, const B &b, Out &&out,
                                Reason reason) {
    if constexpr (supported<P, A, B, Out, std::nullopt_t>) {
        if (!std::is_constant_evaluated() && detail::length(a, b, out))
            return detail::run_fixed<Backend::AUTO>(a, b, out,
                                                    {Backend::AUTO, reason});
    }
    return detail::run(p, a, b, std::forward<Out>(out), std::nullopt,
                       {Backend::AUTO, reason});
}

} // namespace detail

// An instrumented baseline for the benchmark. The recorded choice comes
// from the actual validated loop, including a fallback to native.
template <core::policy_c P, class A, class B, class Out>
    requires detail::add_call<A, B, Out>
constexpr Decision baseline_add(P p, const A &a, const B &b, Out &&out) {
    return detail::run_baseline(p, a, b, std::forward<Out>(out),
                                Reason::baseline);
}

class Context;

// No tensor, view, temporary or profile pointer is retained. Rebinding is
// allowed, subject to the same contract on every execution.
template <core::policy_c P> class PreparedAdd {
    friend class Context;
    detail::Guard guard_;
    std::size_t n_;
    detail::Candidate choice_;

    constexpr PreparedAdd(detail::Guard guard, std::size_t n,
                          detail::Candidate choice)
        : guard_(guard), n_(n), choice_(choice) {}

    template <class A, class B, class Out>
    detail::Candidate check(const A &a, const B &b, const Out &out) const {
        if (choice_.reason != Reason::measured)
            return choice_;
        if constexpr (detail::supported<P, A, B, Out, std::nullopt_t>) {
            if (!guard_.matches())
                return {Backend::AUTO, Reason::environment_changed};
            if (detail::length(a, b, out) == n_)
                return choice_;
        }
        return {Backend::AUTO, Reason::plan_mismatch};
    }

  public:
    // Query once before a loop. If false, calling ordinary add directly
    // avoids paying the fallback cost on every iteration.
    [[nodiscard]] constexpr bool has_selection() const noexcept {
        return choice_.reason == Reason::measured;
    }

    template <class A, class B, class Out>
        requires detail::add_call<A, B, Out>
    Decision execute(const A &a, const B &b, Out &&out) const {
        const auto choice = check(a, b, out);
        if constexpr (detail::supported<P, A, B, Out, std::nullopt_t>) {
            if (choice.reason == Reason::measured)
                return detail::run_fixed<Backend::AUTO>(a, b, out, choice);
            if (choice.reason != Reason::plan_mismatch)
                return detail::run_baseline(P{}, a, b, std::forward<Out>(out),
                                            choice.reason);
        }
        return detail::run(P{}, a, b, std::forward<Out>(out), std::nullopt,
                           choice);
    }

    // Invoke the caller's loop once with a void add(a, b, out) operation.
    // Misses pay no per-call plan or Decision cost. Selected plans still
    // validate the environment and the current arguments on each call.
    template <class F> void with_executor(F &&loop) const {
        if (!has_selection()) {
            std::forward<F>(loop)(
                []<class A, class B, class Out>(const A &a, const B &b,
                                                Out &&out)
                    requires detail::add_call<A, B, Out>
                {
                    static_cast<void>(
                        mdtensor::add(P{}, a, b, std::forward<Out>(out)));
                });
            return;
        }
        std::forward<F>(loop)(
            [plan = *this]<class A, class B, class Out>(
                const A &a, const B &b, Out &&out)
                requires detail::add_call<A, B, Out>
            {
                static_cast<void>(plan.execute(a, b, std::forward<Out>(out)));
            });
    }

    // A caller that cannot accept fallback (e.g. alias staging) can
    // reject a miss before any output write. No search or file access.
    template <class A, class B, class Out>
        requires detail::add_call<A, B, Out>
    [[nodiscard]] bool try_execute(const A &a, const B &b, Out &&out) const {
        if constexpr (detail::supported<P, A, B, Out, std::nullopt_t>) {
            const auto choice = check(a, b, out);
            if (choice.reason == Reason::measured)
                return detail::run_fixed<Backend::AUTO>(a, b, out, choice).hit;
        }
        return false;
    }
};

class Context {
    friend class AddPlanner;

    Profile profile_;
    detail::Guard guard_{};

    template <class P, class Where, class A, class B, class Out>
    detail::Candidate choose(Scope scope, const A &a, const B &b,
                             const Out &out, std::size_t &n) const {
        if constexpr (detail::supported<P, A, B, Out, Where>) {
            // Probe OpenMP state only for an actual candidate.
            const auto backend = profile_.lookup(a.size(), scope);
            if (!backend)
                return {Backend::AUTO, Reason::profile_miss};
            if (!guard_.matches())
                return {Backend::AUTO, Reason::environment_changed};
            n = detail::length(a, b, out);
            if (n)
                return {*backend, Reason::measured};
        }
        return {Backend::AUTO, Reason::unsupported};
    }

  public:
    Context() = default;

    Context(Profile profile, Environment env) {
        if (env.valid() && env == profile.environment()) {
            profile_ = std::move(profile);
            guard_ = {env.workers, env.caller_fp.value_or(detail::fp_mode())};
        }
    }

    template <core::policy_c P, class A, class B, class Out,
              core::ufunc_optional_input_c Where = std::nullopt_t>
        requires detail::add_call<A, B, Out>
    Decision add(P p, const A &a, const B &b, Out &&out,
                 const Where &where = std::nullopt) const {
        std::size_t n{};
        const auto choice = choose<P, Where>(Scope::api_out, a, b, out, n);
        if constexpr (detail::supported<P, A, B, Out, Where>) {
            if (choice.reason == Reason::measured)
                return detail::run_fixed<Backend::AUTO>(a, b, out, choice);
            if (choice.reason != Reason::unsupported)
                return detail::run_baseline(p, a, b, std::forward<Out>(out),
                                            choice.reason);
        }
        return detail::run(p, a, b, std::forward<Out>(out), where, choice);
    }

    template <core::policy_c P, class A, class B, class Out>
        requires detail::add_call<A, B, Out>
    [[nodiscard]] PreparedAdd<P> prepare_add(P, const A &a, const B &b,
                                              Out &&out) const {
        std::size_t n{};
        const auto choice =
            choose<P, std::nullopt_t>(Scope::prepared_execute, a, b, out, n);
        return {guard_, n, choice};
    }
};

[[nodiscard]] inline Context make_context(Profile profile, Environment env) {
    return {std::move(profile), env};
}

} // namespace mdtensor::tuning
