/**
 * @file
 * @brief Preserve inputs that overlap a batch destination.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../base/base.hpp"

namespace mdtensor::core::detail {

// A contiguous range along the innermost axis can yield a padded submdspan.
template <typename Layout> inline constexpr bool is_padded_layout_v = false;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_left_padded<P>> = true;

template <std::size_t P>
inline constexpr bool is_padded_layout_v<stdex::layout_right_padded<P>> = true;

// Only standard strided layouts with ordinary accessors permit reasoning
// about the addresses from the data handle alone.
template <typename View>
concept direct_view =
    std::same_as<typename View::accessor_type,
                 stdex::default_accessor<typename View::element_type>> &&
    (std::same_as<typename View::layout_type, stdex::layout_right> ||
     std::same_as<typename View::layout_type, stdex::layout_left> ||
     std::same_as<typename View::layout_type, stdex::layout_stride> ||
     is_padded_layout_v<typename View::layout_type>);

enum class overlap_status { disjoint, overlap, unknown };

// Every reachable element lies in a block of width contiguous elements
// starting at a multiple of pitch. Ignore singleton and broadcast axes.
template <direct_view V>
[[nodiscard]] constexpr auto stride_blocks(const V &view) {
    std::size_t pitch = 0, width = 1;
    if constexpr (V::rank() > 0) {
        for (std::size_t i = 0; i < V::rank(); i++) {
            if (view.extent(i) <= 1 || view.stride(i) == 0) {
                continue;
            }
            const auto stride = static_cast<std::size_t>(view.stride(i));
            if (stride == 1) {
                width += static_cast<std::size_t>(view.extent(i)) - 1;
            } else {
                pitch = pitch == 0 ? stride : std::gcd(pitch, stride);
            }
        }
    }
    return std::pair{pitch, width};
}

// The second view starts delta elements inside the first view's span.
template <direct_view A, direct_view B>
[[nodiscard]] constexpr overlap_status strided_relation(const A &a, const B &b,
                                                        std::size_t delta) {
    if (delta == 0 || A::is_always_exhaustive()) {
        return overlap_status::overlap;
    }
    if constexpr (A::rank() == 1 && B::rank() == 1) {
        if (a.stride(0) > 0 && cmp_equal(a.stride(0), b.stride(0))) {
            return delta % static_cast<std::size_t>(a.stride(0)) == 0
                       ? overlap_status::overlap
                       : overlap_status::disjoint;
        }
    }

    // Test the two blocks modulo their common pitch. An intersection
    // modulo pitch is only a possibility for finite views.
    const auto [sa, wa] = stride_blocks(a);
    if (sa == 0) {
        // A single contiguous block, possibly repeated by broadcasting.
        return overlap_status::overlap;
    }
    const auto [sb, wb] = stride_blocks(b);
    const auto pitch = sa == sb ? sa : std::gcd(sa, sb);
    if (pitch > 1) {
        const auto offset = delta % pitch;
        if (offset >= wa && pitch - offset >= wb) {
            return overlap_status::disjoint;
        }
    }
    return overlap_status::unknown;
}

template <direct_view A, direct_view B>
[[nodiscard]] constexpr overlap_status span_relation(const A &a, const B &b) {
    const auto n = a.mapping().required_span_size();
    const auto m = b.mapping().required_span_size();
    if (n == 0 || m == 0) {
        return overlap_status::disjoint;
    }

    constexpr bool same_type =
        std::same_as<typename A::value_type, typename B::value_type>;
    const auto *p = a.data_handle();
    const auto *q = b.data_handle();
    if (std::is_constant_evaluated()) {
        // Only equality is defined for unrelated arrays at compile time.
        if constexpr (same_type) {
            for (typename A::index_type i = 0; i < n; i++) {
                if (p + i == q) {
                    return strided_relation(a, b, i);
                }
            }
            for (typename B::index_type i = 0; i < m; i++) {
                if (q + i == p) {
                    return strided_relation(b, a, i);
                }
            }
        }
        return overlap_status::disjoint;
    }

    const std::less<const void *> before;
    if (!before(p, q + m) || !before(q, p + n)) {
        return overlap_status::disjoint;
    }
    if constexpr (A::is_always_exhaustive() && B::is_always_exhaustive()) {
        return overlap_status::overlap;
    } else if constexpr (same_type) {
        // Avoid pointer subtraction across unrelated arrays. Verify the
        // candidate distance using the actual pointers before relying on it.
        const auto x = reinterpret_cast<std::uintptr_t>(p);
        const auto y = reinterpret_cast<std::uintptr_t>(q);
        const auto d = (x <= y ? y - x : x - y) / sizeof(*p);
        if (x <= y && cmp_less(d, n) && p + d == q) {
            return strided_relation(a, b, d);
        }
        if (y < x && cmp_less(d, m) && q + d == p) {
            return strided_relation(b, a, d);
        }
    }
    return overlap_status::unknown;
}

// Compare mappings, not just handles. A transpose can start at exactly the
// same address while a broadcast row can be read after its first update.
template <bool Elementwise, direct_view In, direct_view Out>
[[nodiscard]] constexpr bool needs_snapshot(const In &in, const Out &out) {
    constexpr bool same_type =
        std::same_as<typename In::value_type, typename Out::value_type>;
    // Only scalar kernels finish reading a position before overwriting it.
    // A matrix or vector kernel can reuse that position for another result.
    if constexpr (Elementwise && In::rank() == 0 && Out::rank() == 0) {
        return false;
    } else if constexpr (Elementwise && same_type &&
                         In::rank() == Out::rank()) {
        if (in.data_handle() == out.data_handle() &&
            is_same_extents(in.extents(), out.extents())) {
            if (in.mapping().required_span_size() == 0) {
                return false;
            }
            for (std::size_t i = 0; i < In::rank(); i++) {
                if (in.extent(i) > 1 &&
                    !cmp_equal(in.stride(i), out.stride(i))) {
                    return true;
                }
            }
            return false;
        }
    }

    return span_relation(in, out) != overlap_status::disjoint;
}

// Avoid an lvalue-to-rvalue conversion of a masked-off, uninitialized
// arithmetic element. Custom accessors may instead return a proxy.
template <typename Src, typename T>
constexpr void snapshot_element(const Src &src, T &dst) {
    if constexpr (std::same_as<Src, T>) {
        if (!std::is_constant_evaluated()) {
            std::memcpy(&dst, &src, sizeof(T));
            return;
        }
    }
    dst = src;
}

// Use real T storage, including for mdspan<bool> (vector<bool> has no data()).
// Keep small fixed-size temporaries local without placing large views on the
// stack. The callback finishes, including any OpenMP work, before release.
template <typename T, extents_c E>
constexpr void with_snapshot_storage(const E &exts, auto &&run) {
    constexpr std::size_t stack_bytes = 4096;
    constexpr auto local_size = E::rank_dynamic() == 0 ? extents_size(E{}) : 0;
    if constexpr (local_size > 0 && local_size <= stack_bytes / sizeof(T)) {
        std::array<T, local_size> buffer;
        run(buffer.data());
    } else {
        const auto size = extents_size(exts);
        if (std::is_constant_evaluated()) {
            // unique_ptr is not constexpr until C++23.
            auto *buffer = new T[size];
            run(buffer);
            delete[] buffer;
        } else {
            run(std::make_unique_for_overwrite<T[]>(size).get());
        }
    }
}

} // namespace mdtensor::core::detail
