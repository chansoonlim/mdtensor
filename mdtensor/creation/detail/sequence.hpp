/**
 * @file
 * @brief Contiguous samples for arange and linspace.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>

#include "../../core/ufunc/overlap.hpp"

namespace mdtensor::detail {

// NumPy rounds the multiplication before the addition. GCC can contract
// through __builtin_assoc_barrier after vectorization. Disable contraction
// only on this loop. Keep the scalar fallback on other compilers because
// -ffp-contract=fast can override a lexical contract(off) on Clang.
#if defined(REAL_GCC)
template <int Begin, typename F>
__attribute__((optimize("fp-contract=off"))) inline void
sequence_kernel(F *dst, int end, F first, F step) {
    for (int i = Begin; i < end; ++i)
        dst[i] = first + static_cast<F>(i) * step;
}
#endif

template <int Begin, typename F, typename Out>
[[nodiscard]] inline bool fill_sequence(Out &out, std::size_t end, F first,
                                        F step) {
#if defined(REAL_GCC)
    using view_t = std::remove_cvref_t<Out>;
    if constexpr (std::same_as<typename view_t::value_type, F> &&
                  (core::mdarray_c<view_t> ||
                   core::detail::direct_view<view_t>)) {
        // Use signed 32-bit indices where possible. Many targets cannot
        // vectorize conversion from size_t to float without AVX-512.
        if (end >= 16 && end <= std::numeric_limits<int>::max() &&
            out.stride(0) == 1) {
            sequence_kernel<Begin>(std::addressof(out(0)),
                                   static_cast<int>(end), first, step);
            return true;
        }
    }
#else
    (void)out;
    (void)end;
    (void)first;
    (void)step;
#endif
    return false;
}

} // namespace mdtensor::detail
