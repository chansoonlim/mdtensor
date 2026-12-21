/**
 * @file
 * @brief Measured loops for ordered float vector additions.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "lazy_add.hpp"

namespace mdtensor::lazy::detail {

// Bind the current data handles once per execution. Preserve the two operands
// of each addition even when the expression is lowered to a single SIMD loop.
template <class Expr> auto bind_lanes(const Expr &expr) {
    if constexpr (!Expr::operations) {
        return [data = view(expr.source)](std::size_t i, auto) {
            return data[i];
        };
    } else {
        return [lhs = bind_lanes(expr.left), rhs = bind_lanes(expr.right)](
                   std::size_t i, auto protect) {
#if defined(__clang__)
#pragma clang fp reassociate(off)
#endif
            const float x = lhs(i, protect), y = rhs(i, protect);
            const float sum = decltype(protect)::value
                                  ? core::detail::fp_sum(x, y)
                                  : x + y;
#if defined(REAL_GCC) && REAL_GCC >= 12 && defined(__ASSOCIATIVE_MATH__)
            return __builtin_assoc_barrier(sum);
#elif (defined(__ASSOCIATIVE_MATH__) && !defined(__clang__)) ||               \
    defined(_M_FP_FAST)
            const volatile float rounded = sum;
            return rounded;
#else
            return sum;
#endif
        };
    }
}

template <Backend B>
void evaluate_slice(const auto &lane, float *dst, std::size_t first,
                    std::size_t last) {
    auto run = [&](auto protect) {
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

template <Backend B>
unsigned binary_pass(Input a, Input b, Output dst, unsigned workers) {
#ifdef MDTENSOR_USE_OPENMP
    if constexpr (B == Backend::OPENMP)
        return expression_loop<B>(bind_lanes(lazy::add(a, b)), dst, workers);
#else
    static_cast<void>(workers);
#endif
    auto kernel = core::detail::packed_add_kernel();
    core::detail::run_packed_add<B>(kernel, a, b, dst);
    return 1;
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

// A materialized tree needs one disjoint scratch slice per non-root sum.
// Direct validates each call and dispatches it at the operation boundary.
template <class Expr>
unsigned run_direct(const Expr &expr, Output out, float *scratch,
                    Backend backend, unsigned workers) {
    unsigned actual = 1;
    auto add = [&](Input a, Input b, Output dst) {
        if (!core::detail::packed_add_length(a, b, dst)) {
            static_cast<void>(mdtensor::add(a, b, dst));
            actual = 0;
            return;
        }
        const auto used = dispatch_expression(backend, [&]<Backend B>() {
            return binary_pass<B>(a, b, dst, workers);
        });
        if (actual)
            actual = used;
    };
    visit(expr, out, scratch, add, true);
    return actual;
}

// Prepared hoists the backend switch above the whole traversal.
template <class Expr>
unsigned run_prepared(const Expr &expr, Output out, float *scratch,
                      Backend backend, unsigned workers) {
    return dispatch_expression(backend, [&]<Backend B>() {
        unsigned actual = 1;
        auto add = [&](Input a, Input b, Output dst) {
            const auto used = binary_pass<B>(a, b, dst, workers);
            if (actual)
                actual = used;
        };
        visit(expr, out, scratch, add, true);
        return actual;
    });
}

} // namespace mdtensor::lazy::detail
