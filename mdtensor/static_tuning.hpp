/**
 * @file
 * @brief Opt-in, compile-time selection for measured fixed-size add calls.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <concepts>
#include <optional>
#include <type_traits>
#include <utility>

#include "tuning.hpp"

namespace mdtensor::tuning {
namespace detail {

template <class T>
concept static_vector =
    core::md_c<T> && (T::rank() == 1) && (T::rank_dynamic() == 0) &&
    (T::static_extent(0) > 0) && std::same_as<typename T::value_type, float> &&
    !std::is_volatile_v<typename T::element_type> &&
    std::same_as<typename T::layout_type, core::stdex::layout_right> &&
    ((core::mdspan_c<T> && core::detail::direct_view<T>) ||
     (core::mdarray_c<T> &&
      std::same_as<typename T::container_type,
                   std::array<float, T::static_extent(0)>>));

template <class A, class B, class Out>
concept static_triplet =
    static_vector<A> && static_vector<B> && static_vector<Out> &&
    (A::static_extent(0) == B::static_extent(0)) &&
    (A::static_extent(0) == Out::static_extent(0));

// Shared by calibration and deployment. The backend is fixed, but neither
// the caller's execution state nor the addresses are compile-time facts.
template <Backend Choice, class A, class B, class Out>
    requires(Choice != Backend::AUTO &&
             static_triplet<A, B, std::remove_cvref_t<Out>>)
Decision run_static(const Guard &guard, const A &a, const B &b, Out &&out) {
    auto reason = Reason::environment_changed;
    if (guard.matches()) {
        if (length(a, b, out))
            return run_fixed<Choice>(a, b, out);
        reason = Reason::unsupported;
    }
    return run(exec::balanced, a, b, std::forward<Out>(out), std::nullopt,
               {Backend::AUTO, reason});
}

} // namespace detail

// Bytes is a generated, inline constexpr unsigned char array. Each eligible
// instantiation uses only its own exact static_add record. No profile data
// is read at execution time.
template <auto &Bytes> class StaticContext {
    detail::Guard guard_{};

  public:
    explicit constexpr StaticContext(Environment env) noexcept {
        constexpr auto expected = profile_environment<Bytes>();
        if (!std::is_constant_evaluated() && expected.valid() &&
            env.fingerprint == expected.fingerprint &&
            env.workers == expected.workers)
            guard_ = {env.workers, env.caller_fp.value_or(detail::fp_mode())};
    }

    template <core::policy_c P, class A, class B, class Out,
              core::ufunc_optional_input_c Where = std::nullopt_t>
        requires detail::add_call<A, B, Out>
    constexpr Decision add(P p, const A &a, const B &b, Out &&out,
                           const Where &where = std::nullopt) const {
        auto reason = Reason::unsupported;
        if constexpr (P::backend == Backend::AUTO &&
                      P::accuracy == Accuracy::BALANCED &&
                      core::nullopt_t_c<Where> &&
                      detail::static_triplet<A, B, std::remove_cvref_t<Out>>) {
            constexpr auto choice =
                static_backend<Bytes, A::static_extent(0)>();
            if constexpr (choice != Backend::AUTO) {
                if (!std::is_constant_evaluated())
                    return detail::run_static<choice>(
                        guard_, a, b, std::forward<Out>(out));
            }
            reason = Reason::profile_miss;
        }
        return detail::run(p, a, b, std::forward<Out>(out), where,
                           {Backend::AUTO, std::is_constant_evaluated()
                                               ? Reason::baseline
                                               : reason});
    }
};

template <auto &Bytes>
[[nodiscard]] constexpr StaticContext<Bytes>
make_static_context(Environment env) noexcept {
    return StaticContext<Bytes>{env};
}

} // namespace mdtensor::tuning
