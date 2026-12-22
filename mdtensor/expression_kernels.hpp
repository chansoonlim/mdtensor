/**
 * @file
 * @brief Measured loops for ordered float vector expressions.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "lazy_add.hpp"

namespace mdtensor::lazy::detail {

template <Backend B>
void evaluate_slice(const auto &lane, float *dst, std::size_t first,
                    std::size_t last) {
    // GCC can contract through a scalar barrier after vectorization.
    auto run = [&](auto protect)
#ifdef REAL_GCC
                   __attribute__((optimize("fp-contract=off")))
#endif
    {
        if constexpr (B == Backend::NATIVE) {
            for (auto i = first; i < last; ++i)
                dst[i] = lane(i, protect);
        } else {
#ifdef MDTENSOR_USE_OPENMP
#pragma omp simd
#elif defined(REAL_GCC)
#pragma GCC ivdep
#endif
            for (auto i = first; i < last; ++i)
                dst[i] = lane(i, protect);
        }
    };
    // Reused OpenMP workers may differ from the calling thread.
    if (core::detail::protect_subnormals())
        run(std::true_type{});
    else
        run(std::false_type{});
}

// The caller validates the worker limit and the disjoint packed bindings.
// A smaller team still covers the entire vector, but cannot be credited as
// a sample of the requested configuration. Never change the caller's ICVs.
template <Backend B>
unsigned expression_loop(const auto &lane, Output out, unsigned workers) {
    const auto n = out.size();
    auto *dst = out.data_handle();
#ifdef MDTENSOR_USE_OPENMP
    if constexpr (B == Backend::OPENMP) {
        unsigned actual = 0;
#pragma omp parallel num_threads(workers) shared(actual)
        {
            const auto count = static_cast<unsigned>(omp_get_num_threads());
            if (!omp_get_thread_num())
                actual = count;
            const auto [first, last] = core::detail::worker_interval(n, count);
            evaluate_slice<B>(lane, dst, first, last);
        }
        return actual == workers ? actual : 0u;
    }
#else
    static_cast<void>(workers);
#endif
    evaluate_slice<B>(lane, dst, 0, n);
    return 1;
}

template <Backend B, Operation Op>
unsigned operation_pass(Tag<Op> tag, Output dst, unsigned workers,
                        const auto &...args) {
    if constexpr (Op == Operation::add &&
                  (B == Backend::NATIVE || B == Backend::SIMD)) {
        auto kernel = core::detail::packed_add_kernel();
        core::detail::run_packed_add<B>(kernel, args..., dst);
        return 1;
    } else {
        auto lane = bind_operation(tag, read_lane(args.data_handle())...);
        return expression_loop<B>(lane, dst, workers);
    }
}

inline unsigned dispatch_expression(Backend backend, auto invoke) {
    switch (backend) {
    case Backend::NATIVE:
        return invoke.template operator()<Backend::NATIVE>();
    case Backend::SIMD:
        return invoke.template operator()<Backend::SIMD>();
#ifdef MDTENSOR_USE_OPENMP
    case Backend::OPENMP:
        return invoke.template operator()<Backend::OPENMP>();
#endif
    default:
        throw std::invalid_argument("expected an explicit expression backend");
    }
}

template <class Expr>
unsigned run_fused(const Expr &expr, Output out, Backend backend,
                   unsigned workers) {
    const auto lane = bind_lanes(expr);
    return dispatch_expression(backend, [&]<Backend B>() {
        return expression_loop<B>(lane, out, workers);
    });
}

// A materialized tree needs one disjoint scratch slice per non-root operation.
// Direct validates each call and dispatches it at the operation boundary.
template <class Expr>
unsigned run_direct(const Expr &expr, Output out, float *scratch,
                    Backend backend, unsigned workers) {
    unsigned actual = 1;
    auto direct = [&](auto tag, Output dst, const auto &...args) {
        const bool valid = [&] {
            if constexpr (sizeof...(args) == 2)
                return core::detail::packed_add_length(args..., dst) != 0;
            else
                return ((args.size() == dst.size() &&
                         core::detail::span_relation(args, dst) ==
                             core::detail::overlap_status::disjoint) &&
                        ...);
        }();
        if (!valid) {
            ordinary(tag, dst, args...);
            actual = 0;
            return;
        }
        const auto used = dispatch_expression(backend, [&]<Backend B>() {
            return operation_pass<B>(tag, dst, workers, args...);
        });
        if (actual)
            actual = used;
    };
    visit(expr, out, scratch, direct, true);
    return actual;
}

// Prepared hoists the backend switch above the whole traversal.
template <class Expr>
unsigned run_prepared(const Expr &expr, Output out, float *scratch,
                      Backend backend, unsigned workers) {
    return dispatch_expression(backend, [&]<Backend B>() {
        unsigned actual = 1;
        auto apply = [&](auto tag, Output dst, const auto &...args) {
            const auto used = operation_pass<B>(tag, dst, workers, args...);
            if (actual)
                actual = used;
        };
        visit(expr, out, scratch, apply, true);
        return actual;
    });
}

} // namespace mdtensor::lazy::detail
