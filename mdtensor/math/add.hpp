/**
 * @file
 * @brief Element-wise addition utilities for mdtensor.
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

#include "../core/core.hpp"

namespace mdtensor {
namespace ufunc {

template <core::arithmetic_c calc_t, bool protect = true>
constexpr void
add_ufunc(const core::arithmetic_c auto &in1,
          const core::arithmetic_c auto &in2, core::arithmetic_c auto &out,
          const core::arithmetic_or_nullopt_t_c auto &where) noexcept {
    if (!core::detail::where_enabled(where)) {
        return;
    }

    const auto in1_casted = core::detail::fp_cast<calc_t>(in1);
    const auto in2_casted = core::detail::fp_cast<calc_t>(in2);

    if constexpr (core::bool_c<calc_t>) {
        out = in1_casted || in2_casted;

    } else if constexpr (core::integral_c<calc_t>) {
        using sum_t = std::make_unsigned_t<decltype(in1_casted + in2_casted)>;

        out = static_cast<calc_t>(static_cast<sum_t>(in1_casted) +
                                  static_cast<sum_t>(in2_casted));

    } else if constexpr (!protect) {
        out = in1_casted + in2_casted;
    } else {
        core::detail::store_result(
            out, core::detail::fp_sum(in1_casted, in2_casted));
    }
}

} // namespace ufunc

namespace core::detail {

// Share the exact guarded and gradual kernels with observed add calls.
template <class T> constexpr auto add_kernel() {
    return arithmetic_kernel<T>([]<bool protect>(auto &&...xs) {
        ufunc::add_ufunc<T, protect>(xs...);
    });
}

// Do not inspect the address of a custom accessor or a storage adapter.
template <class T>
concept packed_add_vector =
    core::md_c<T> && (T::rank() == 1) && (T::rank_dynamic() == 1) &&
    std::same_as<typename T::value_type, float> &&
    !std::is_volatile_v<typename T::element_type> &&
    std::same_as<typename T::layout_type, core::stdex::layout_right> &&
    ((core::mdspan_c<T> && core::detail::direct_view<T>) ||
     (core::mdarray_c<T> &&
      std::same_as<typename T::container_type, std::vector<float>>));

template <class P, class A, class B, class Out, class Where>
inline constexpr bool packed_add_call =
    P::backend == Backend::AUTO && P::accuracy == Accuracy::BALANCED &&
    core::nullopt_t_c<Where> && packed_add_vector<std::remove_cvref_t<A>> &&
    packed_add_vector<std::remove_cvref_t<B>> &&
    packed_add_vector<std::remove_cvref_t<Out>>;

// Check original operands before staging or broadcasting. A zero length
// means the general path must handle shapes, aliases and empty outputs.
inline std::size_t packed_add_length(const auto &a, const auto &b,
                                     const auto &out) {
    const auto x = core::to_mdspan(a);
    const auto y = core::to_mdspan(b);
    const auto z = core::to_mdspan(out);
    if (!x.size() || x.size() != y.size() || x.size() != z.size())
        return 0;
    if (span_relation(x, z) != overlap_status::disjoint ||
        span_relation(y, z) != overlap_status::disjoint ||
        span_relation(x, y) != overlap_status::disjoint)
        return 0;
    return x.size();
}

inline auto packed_add_kernel() {
    return arithmetic_kernel<float>(
        []<bool protect>(const float &lhs, const float &rhs, float &dst) {
            ufunc::add_ufunc<float, protect>(lhs, rhs, dst, std::nullopt);
        });
}

// Requires equal, non-empty and pairwise disjoint packed operands.
// Keep AUTO selection and each worker's floating-point policy in run_builtin.
template <Backend Choice>
inline auto run_packed_add(auto &kernel, const auto &a, const auto &b,
                           auto &&out) {
    const auto x = core::to_mdspan(a);
    const auto y = core::to_mdspan(b);
    const auto z = core::to_output_mdspan(std::forward<decltype(out)>(out));
    constexpr std::integer_sequence<bool, true, true, false> inputs{};
    run_builtin<Choice, arithmetic_threshold>(kernel, x.extents(), inputs, x, y,
                                              z);
    return z;
}

} // namespace core::detail

template <core::ufunc_dtype_c dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(P, const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    using calc_t = core::calc_type_t<dtype, decltype(in1), decltype(in2)>;
    if constexpr (std::same_as<calc_t, float> &&
                  core::detail::packed_add_call<P, decltype(in1), decltype(in2),
                                                out_t, where_t>) {
        if (!std::is_constant_evaluated() &&
            core::detail::packed_add_length(in1, in2, out)) {
            auto kernel = core::detail::packed_add_kernel();
            return core::detail::run_packed_add<core::Backend::AUTO>(
                kernel, in1, in2, std::forward<out_t>(out));
        }
    }
    return core::detail::apply_elementwise<calc_t, P::backend,
                                           core::AliasMode::AUTO,
                                           core::detail::arithmetic_threshold>(
        core::detail::add_kernel<calc_t>(), std::forward<out_t>(out), where,
        in1, in2);
}

template <core::ufunc_dtype_c dtype = void, typename out_t = std::nullopt_t,
          core::ufunc_optional_input_c where_t = std::nullopt_t>
[[nodiscard]] constexpr auto add(const core::arithmetic_tensor_c auto &in1,
                                 const core::arithmetic_tensor_c auto &in2,
                                 out_t &&out = out_t{std::nullopt},
                                 const where_t &where = std::nullopt)
    requires core::ufunc_inputs_c<dtype, decltype(in1), decltype(in2)> &&
             core::ufunc_output_c<
                 out_t, core::calc_type_t<dtype, decltype(in1), decltype(in2)>>
{
    return mdtensor::add<dtype>(exec::default_policy, in1, in2,
                                std::forward<out_t>(out), where);
}

namespace operators {
namespace detail {

inline constexpr auto add_assign =
    compound_assignment([](auto &...args) { return mdtensor::add(args...); });

} // namespace detail

template <typename in1_t, typename in2_t>
    requires detail::binary_operands_c<in1_t, in2_t>
[[nodiscard]] constexpr auto operator+(const in1_t &in1, const in2_t &in2) {
    return mdtensor::add(in1, in2);
}

template <typename in1_t, typename in2_t>
    requires detail::compound_assignable_c<in1_t, in2_t>
constexpr in1_t &operator+=(in1_t &in1, const in2_t &in2) {
    return detail::add_assign(in1, in2);
}

} // namespace operators

namespace core {

template <AliasMode Mode, mdspan_c View, typename Rhs>
    requires requires(View &v, const Rhs &r) { operators::operator+=(v, r); }
constexpr auto operator+=(const alias_output<Mode, View> &out, const Rhs &rhs) {
    return operators::detail::add_assign(out, rhs);
}

} // namespace core
} // namespace mdtensor
