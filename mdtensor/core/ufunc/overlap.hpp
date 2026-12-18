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
#include <cstring>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../base/base.hpp"

namespace mdtensor::core::detail {

// Only standard strided layouts with ordinary accessors permit reasoning
// about the addresses from the data handle alone.
template <typename View>
concept direct_view =
    std::same_as<typename View::accessor_type,
                 stdex::default_accessor<typename View::element_type>> &&
    (std::same_as<typename View::layout_type, stdex::layout_right> ||
     std::same_as<typename View::layout_type, stdex::layout_left> ||
     std::same_as<typename View::layout_type, stdex::layout_stride>);

// Compare mappings, not just handles. A transpose can start at exactly the
// same address while a broadcast row can be read after its first update.
template <bool Elementwise, direct_view In, direct_view Out>
[[nodiscard]] constexpr bool needs_snapshot(const In &in, const Out &out) {
    const auto n = in.mapping().required_span_size();
    const auto m = out.mapping().required_span_size();
    if (n == 0 || m == 0) {
        return false;
    }

    constexpr bool same_type =
        std::same_as<typename In::value_type, typename Out::value_type>;
    // Only scalar kernels finish reading a position before overwriting it.
    // A matrix or vector kernel can reuse that position for another result.
    if constexpr (Elementwise && In::rank() == 0 && Out::rank() == 0) {
        return false;
    } else if constexpr (Elementwise && same_type && In::rank() == Out::rank()) {
        if (in.data_handle() == out.data_handle() &&
            is_same_extents(in.extents(), out.extents())) {
            for (std::size_t i = 0; i < In::rank(); ++i) {
                if (in.extent(i) > 1 &&
                    !cmp_equal(in.stride(i), out.stride(i))) {
                    return true;
                }
            }
            return false;
        }
    }

    // Ordering pointers into unrelated arrays is not a constant expression.
    // At run time use the total order on pointers and half-open spans. Gaps
    // in strided views can cause a conservative copy, never a missed overlap.
    if (std::is_constant_evaluated()) {
        // In a constant expression, two live arithmetic arrays can share
        // elements only if their types agree. Test starts without ordering.
        if constexpr (same_type) {
            for (typename In::index_type i = 0; i < n; ++i) {
                if (in.data_handle() + i == out.data_handle()) {
                    return true;
                }
            }
            for (typename Out::index_type i = 0; i < m; ++i) {
                if (out.data_handle() + i == in.data_handle()) {
                    return true;
                }
            }
        }
        return false;
    }
    const std::less<const void *> before;
    return before(in.data_handle(), out.data_handle() + m) &&
           before(out.data_handle(), in.data_handle() + n);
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
