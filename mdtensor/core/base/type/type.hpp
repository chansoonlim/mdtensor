/**
 * @file
 * @brief Type utilities for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

// TODO: include std headers at each file instead of this header
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "concept.hpp"
#include "kokkos.hpp"
#include "promote_type.hpp"

namespace mdtensor::core {

enum class Backend {
    AUTO,   // Automatically select backend based on input types and sizes
    NATIVE, // Native mdtensor implementation
    SIMD,   // SIMD parallelization

#ifdef MDTENSOR_USE_OPENMP
    OPENMP, // CPU multi-processing with OpenMP
#endif
};

enum class Accuracy { FAST, BALANCED, ACCURATE };

// Only algorithm and dispatch choices travel with a computation. The caller
// can promise disjoint storage for a particular output, never for a policy.
template <Accuracy A = Accuracy::BALANCED, Backend B = Backend::AUTO>
struct Policy final {
    static_assert(A == Accuracy::FAST || A == Accuracy::BALANCED ||
                  A == Accuracy::ACCURATE);
    static_assert(B == Backend::AUTO || B == Backend::NATIVE ||
                  B == Backend::SIMD
#ifdef MDTENSOR_USE_OPENMP
                  || B == Backend::OPENMP
#endif
    );
    static constexpr Accuracy accuracy = A;
    static constexpr Backend backend = B;

    template <Backend Next>
    [[nodiscard]] constexpr auto on() const noexcept {
        return Policy<A, Next>{};
    }

    template <Accuracy Next>
    [[nodiscard]] constexpr auto with_accuracy() const noexcept {
        return Policy<Next, B>{};
    }
};

namespace detail {
template <class> inline constexpr bool is_policy = false;
template <Accuracy A, Backend B>
inline constexpr bool is_policy<Policy<A, B>> = true;
} // namespace detail

template <typename T>
concept policy_c = detail::is_policy<std::remove_cvref_t<T>>;

enum class AliasMode {
    AUTO,        // Preserve inputs when a write could change a later read.
    NO_ALIAS,    // Skip alias checks and input snapshots.
    ALWAYS_COPY, // Snapshot all arithmetic inputs before broadcasting.
};

enum class CopyMode {
    TRUE,  // CopyMode the input tensor to a new tensor
    FALSE, // Do not copy the input tensor; return a view of the input tensor
    AUTO,  // Automatically determine whether to copy or not based on input
};

} // namespace mdtensor::core

namespace mdtensor {

using core::Accuracy;
using core::Policy;

namespace exec {
inline constexpr Policy<> default_policy{};
inline constexpr Policy<Accuracy::ACCURATE> accurate{};
inline constexpr Policy<Accuracy::BALANCED> balanced{};
inline constexpr Policy<Accuracy::FAST> fast{};
inline constexpr auto native = default_policy.on<core::Backend::NATIVE>();
inline constexpr auto simd = default_policy.on<core::Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
inline constexpr auto openmp = default_policy.on<core::Backend::OPENMP>();
#endif
} // namespace exec

} // namespace mdtensor
