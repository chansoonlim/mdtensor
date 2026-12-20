/**
 * @file
 * @brief Select independent batch axes for built-in row kernels.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>

#include "batch.hpp"

#ifdef MDTENSOR_USE_OPENMP

namespace mdtensor::core::detail {

// Use only as many independent axes as needed to fill this team. All
// dimensions are from a validated nonempty shape, so every prefix fits.
// For fixed shapes the possible prefix sizes are compile-time constants.
template <std::size_t Axes>
[[nodiscard]] constexpr std::size_t split_count(const auto &shape,
                                                std::size_t workers) {
    std::size_t tasks = shape.extent(0);
    for (std::size_t i = 1; i < Axes && tasks < workers; ++i) {
        tasks *= shape.extent(i);
    }
    return tasks;
}

// Decode the worker's contiguous interval once per short prefix, not once
// per row. Slice every staged view at the same coordinate, including seeds,
// broadcast masks and strided outputs. Leave the suffix to its native loop.
template <std::size_t Axes>
inline void split_range(std::size_t tasks, std::size_t begin, std::size_t end,
                        const auto &run, const auto &first,
                        const auto &...rest) {
    if constexpr (Axes > 1) {
        const std::size_t outer = first.extent(0);
        if (tasks > outer) {
            const auto width = tasks / outer;
            auto i = begin / width;
            auto offset = begin % width;
            while (begin < end) {
                const auto n = std::min(width - offset, end - begin);
                split_range<Axes - 1>(width, offset, offset + n, run,
                                      submdspan_from_left(first, i),
                                      submdspan_from_left(rest, i)...);
                ++i;
                begin += n;
                offset = 0;
            }
            return;
        }
    }
    run.template operator()<Axes>(begin, end, first, rest...);
}

// Only built-in kernels opt in. User callbacks keep their traversal.
template <std::size_t Axes>
inline void split_batch(const auto &run, const auto &first,
                        const auto &...rest) {
    static_assert(Axes > 0);
#pragma omp parallel
    {
        const std::size_t workers = omp_get_num_threads();
        const std::size_t id = omp_get_thread_num();
        const auto tasks = split_count<Axes>(first.extents(), workers);
        const auto chunk = tasks / workers;
        const auto extra = tasks % workers;
        const auto begin = id * chunk + std::min(id, extra);
        const auto end = begin + chunk + (id < extra);
        if (begin < end) {
            split_range<Axes>(tasks, begin, end, run, first, rest...);
        }
    }
}

template <std::size_t Rank>
inline void batch_range(auto &op, std::size_t begin, std::size_t end,
                        const auto &...views) {
    for (auto i = begin; i < end; ++i) {
        batch_impl_native<Rank - 1, false>(op,
                                           submdspan_from_left(views, i)...);
    }
}

} // namespace mdtensor::core::detail

#endif
