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

template <core::policy_c P, class A, class B, class Out, class Where>
constexpr Decision run(P, const A &a, const B &b, Out &&out,
                       const Where &where, Candidate choice) {
    using T = core::calc_type_t<void, const A &, const B &>;
    Decision result{Backend::AUTO, false, choice.reason};
    auto kernel = core::detail::routed_kernel{
        core::detail::add_kernel<T>(), choice.backend, result.backend};
    // Dispatch inside the same shape, alias, mask and FP machinery as add.
    static_cast<void>(core::detail::apply_elementwise<T, P::backend>(
        kernel, std::forward<Out>(out), where, a, b));
    if (choice.reason == Reason::measured) {
        result.hit = result.backend == choice.backend;
        if (!result.hit)
            result.reason = Reason::unsupported;
    }
    return result;
}

// Do not inspect the address of a custom accessor or a storage adapter.
// Scope, operation, precision and layout are fixed by the MDTADD01 schema.
template <class T>
concept packed_vector =
    core::md_c<T> && (T::rank() == 1) && (T::rank_dynamic() == 1) &&
    std::same_as<typename T::value_type, float> &&
    std::same_as<typename T::layout_type, core::stdex::layout_right> &&
    ((core::mdspan_c<T> && core::detail::direct_view<T>) ||
     (core::mdarray_c<T> &&
      std::same_as<typename T::container_type, std::vector<float>>));

template <class P, class A, class B, class Out, class Where>
inline constexpr bool supported =
    P::backend == Backend::AUTO && P::accuracy == Accuracy::BALANCED &&
    core::nullopt_t_c<Where> && packed_vector<A> && packed_vector<B> &&
    packed_vector<std::remove_cvref_t<Out>>;

// Check the caller's original operands. A snapshot or broadcast created
// later for safe execution must never turn a miss into a profile hit.
inline std::size_t length(const auto &a, const auto &b, const auto &out) {
    const auto x = core::to_mdspan(a);
    const auto y = core::to_mdspan(b);
    const auto z = core::to_mdspan(out);
    if (!x.size() || x.size() != y.size() || x.size() != z.size())
        return 0;
    using core::detail::overlap_status;
    using core::detail::span_relation;
    if (span_relation(x, z) != overlap_status::disjoint ||
        span_relation(y, z) != overlap_status::disjoint ||
        span_relation(x, y) != overlap_status::disjoint)
        return 0;
    return x.size();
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

} // namespace detail

// An instrumented baseline for the benchmark. The recorded choice comes
// from the actual validated loop, including a fallback to native.
template <core::policy_c P, class A, class B, class Out>
    requires detail::add_call<A, B, Out>
constexpr Decision baseline_add(P p, const A &a, const B &b, Out &&out) {
    return detail::run(p, a, b, std::forward<Out>(out), std::nullopt, {});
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
    template <class A, class B, class Out>
        requires detail::add_call<A, B, Out>
    Decision execute(const A &a, const B &b, Out &&out) const {
        return detail::run(P{}, a, b, std::forward<Out>(out), std::nullopt,
                           check(a, b, out));
    }

    // A caller that cannot accept fallback (e.g. alias staging) can
    // reject a miss before any output write. No search or file access.
    template <class A, class B, class Out>
        requires detail::add_call<A, B, Out>
    [[nodiscard]] bool try_execute(const A &a, const B &b, Out &&out) const {
        const auto choice = check(a, b, out);
        if (choice.reason != Reason::measured)
            return false;
        return detail::run(P{}, a, b, std::forward<Out>(out), std::nullopt,
                           choice).hit;
    }
};

class Context {
    Profile profile_;
    detail::Guard guard_{};

    template <class P, class Where, class A, class B, class Out>
    detail::Candidate choose(Scope scope, const A &a, const B &b,
                             const Out &out, std::size_t &n) const {
        if constexpr (detail::supported<P, A, B, Out, Where>) {
            if (!profile_.valid())
                return {Backend::AUTO, Reason::profile_miss};
            if (!guard_.matches())
                return {Backend::AUTO, Reason::environment_changed};
            n = detail::length(a, b, out);
            if (n) {
                if (auto backend = profile_.lookup(n, scope))
                    return {*backend, Reason::measured};
                return {Backend::AUTO, Reason::profile_miss};
            }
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
