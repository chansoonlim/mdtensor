// SPDX-License-Identifier: Apache-2.0
// Validate the same product semantics across vector and matrix entry points.
#include "tests/common/gtest.hpp"
#include "tests/common/property.hpp"

#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/creation/full.hpp"
#include "mdtensor/linalg/linalg.hpp"
#endif

namespace {
namespace md = mdtensor;
template <class T, std::size_t... D>
using Fixed = md::tensor<T, md::extents<std::size_t, D...>>;

constexpr auto fast = md::exec::fast;
constexpr auto balanced = md::exec::balanced;
constexpr auto accurate = md::exec::accurate;

constexpr bool fixed_products(auto p) {
    const Fixed<float, 2, 3> a{{1, 2, 3, -1, 2, 0}};
    const Fixed<float, 3, 1> b{{1, -1, 2}};
    const auto out = md::matmul(p, a, b);
    static_assert(std::same_as<decltype(out), const Fixed<float, 2, 1>>);
    return out(0, 0) == 5 && out(1, 0) == -3;
}
static_assert(fixed_products(fast));
static_assert(fixed_products(balanced));
static_assert(fixed_products(accurate));

// Magnitude-scaled error avoids dividing by a nearly cancelled result.
// Use the same independent reference for every shape and policy.
template <class T> void compare_rows(auto policy) {
    md_test::for_cases(0x3141u, 4, [&](auto &rng) {
        for (const int n :
             {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 31, 32, 33, 257, 1024, 1025}) {
            SCOPED_TRACE(n);
            auto a = md::full(md::dims<2>{5, n}, T{});
            auto b = md::full(n, T{});
            for (int j = 0; j < n; ++j) {
                b(j) = T(rng.integer(-15, 15)) / T{7};
                for (int i = 0; i < 5; ++i)
                    a(i, j) = T(rng.integer(-21, 21)) / T{11};
            }
            const md::mdspan<const T, md::dims<2>> col(b.data(), n, 1);
            const auto mv = md::matvec(policy, a, b);
            const auto mm = md::matmul(policy, a, col);
            const auto routed = md::matmul(policy, a, b);
            for (int i = 0; i < 5; ++i) {
                const md::mdspan<const T, md::dims<1>> row(
                    n ? &a(i, 0) : a.data(), n);
                const auto d = md::dot(policy, row, b);
                const auto vm = md::vecmat(policy, row, col);
                long double expected = 0, scale = 0;
                for (int j = 0; j < n; ++j) {
                    const auto term = static_cast<long double>(a(i, j)) * b(j);
                    expected += term;
                    scale += std::abs(term);
                }
                const auto tolerance =
                    (n + 3) * std::numeric_limits<T>::epsilon() * scale;
                for (T v : {d, vm(0), mv(i), mm(i, 0), routed(i)})
                    EXPECT_LE(std::abs(v - expected), tolerance);
            }
        }
    });
}

TEST(ProductPolicy, ShapesAndTailsAgainstIndependentReference) {
    const auto check = [](auto p) {
        compare_rows<float>(p);
        compare_rows<double>(p);
    };
    check(fast);
    check(balanced);
    check(accurate);
}

TEST(ProductPolicy, WideningAndCancellationBeforeWritingOverlaps) {
    const volatile float large = 0x1p60f;
    const Fixed<float, 4, 4> a{
        {large, 1, -large, .5f, 1, 2, 3, 4, 0, 1, 0, 0, 0, 0, 0, 1}};
    const Fixed<float, 4> ones{{1, 1, 1, 1}};
    const auto check = [&](auto p) {
        auto out = ones;
        const auto value = md::matvec(p, a, out, out);
        EXPECT_EQ(value(0), 1.5f);
        EXPECT_EQ(out(1), 10.f);
        EXPECT_EQ(out(2), 1.f);
        EXPECT_EQ(out(3), 1.f);
    };
    check(balanced);
    check(accurate);
    EXPECT_EQ(md::matvec(a, ones)(0), 1.5f);

    const Fixed<double, 5> x{{0x1p100, 1., -0x1p100, -1., 2.}};
    const Fixed<double, 5> y{{1., 1., 1., 1., 1.}};
    EXPECT_EQ(md::dot(x, y), 2.);
    EXPECT_EQ(md::dot(balanced, x, y), 2.);
}

TEST(ProductPolicy, MidpointAccuracyIsExplicit) {
    const volatile float tail = 0x1p-54f;
    const Fixed<float, 3> x{{1.f, 0x1p-24f, tail}}, y{{1., 1., 1.}};
    // The third term breaks a midpoint tie in exact arithmetic. BALANCED
    // can round either way within one float ulp after widening the sum.
    const auto d = md::dot(balanced, x, y);
    EXPECT_TRUE(d == 1.f || d == 0x1.000002p0f);
    EXPECT_EQ(md::dot(accurate, x, y), 0x1.000002p0f);
    EXPECT_EQ(md::dot(x, y), d);
}

// With 2^28 copies of 2^100 each binary32 lane stops advancing at
// 2^124. Their sum looks ordinary at 2^126, but the exact sum overflows.
// Test the dispatch boundary without walking the full broadcast row.
using md::linalg::detail::fast_product_length;
static_assert(fast_product_length<float>((1u << 23) - 2));
static_assert(!fast_product_length<float>((1u << 23) - 1));
static_assert(!fast_product_length<float>(1u << 28));
static_assert(fast_product_length<double>(1u << 28));
static_assert(!fast_product_length<double>(std::uint64_t{1} << 52));

TEST(ProductPolicy, CheckRoundedLanesAtBothRangeBoundaries) {
    md_test::for_each_denormal_mode([] {
        const auto run = []<class T>(T head, T half, T u, T v) {
            using U = std::conditional_t<sizeof(T) == 4, std::uint32_t,
                                         std::uint64_t>;
            using Limits = std::numeric_limits<T>;
            for (const T sign : {T{1}, T{-1}}) {
                for (int first = 0; first < 4; ++first) {
                    SCOPED_TRACE(first);
                    const int n = first + 17;
                    auto x = md::full(n, T{}), y = md::full(n, T{1});
                    const md::mdspan<const T, md::dims<2>> row(x.data(), 1, n);
                    const md::mdspan<const T, md::dims<2>> col(y.data(), n, 1);
                    const auto check = [&](U expected) {
                        const auto probe = [&](auto p) {
                            for (T t : {md::dot(p, x, y),
                                        md::matmul(p, row, col)(0, 0),
                                        md::matvec(p, row, y)(0),
                                        md::vecmat(p, x, col)(0)})
                                EXPECT_EQ(std::bit_cast<U>(t), expected);
                        };
                        probe(fast);
                        probe(balanced);
                        probe(accurate);
                    };
                    // The predecessor of max() plus four half-ulps is
                    // exactly 2^max_exponent. Each tie alone rounds down.
                    x(first) = sign * head;
                    for (int i = first + 4; i < n; i += 4)
                        x(i) = sign * half;
                    check(std::bit_cast<U>(sign * Limits::infinity()));

                    // Subtract two half-units from the smallest normal.
                    // A zero product or a discarded tie loses the change.
                    x(first) = sign * Limits::min();
                    for (int i = first + 4; i < n; i += 4) {
                        x(i) = i <= first + 8 ? -sign * u : 0;
                        y(i) = v;
                    }
                    check(std::bit_cast<U>(sign * Limits::min()) - 1);
                }
            }
        };
        const volatile float head = 0x1.fffffcp127f;
        const volatile double wide = 0x1.ffffffffffffep1023;
        run(head, 0x1p103f, 0x1p-75f, 0x1p-75f);
        run(wide, 0x1p970, 0x1p-537, 0x1p-538);
    });
}

TEST(ProductPolicy, CancellingLargeTermsPreserveCallerFlags) {
#if defined(FE_OVERFLOW) && defined(FE_INVALID) && defined(FE_INEXACT) && \
    defined(FE_DIVBYZERO)
    // The true sum is zero. Individual products, lane sums and diagnostic
    // sums of magnitudes may all overflow if evaluated before checking.
    const auto run = []<class T>(T) {
        SCOPED_TRACE(sizeof(T));
        const volatile T top = std::numeric_limits<T>::max();
        for (int n : {2, 4, 8, 16}) {
            SCOPED_TRACE(n);
            for (T weight : {T{1}, T{2}}) {
                SCOPED_TRACE(weight);
                auto x = md::full(n, T{});
                const auto y = md::full(n, weight);
                for (int i = 0; i < n; ++i)
                    x(i) = i % 2 ? -top : top;
                const auto check = [&](auto p) {
                    SCOPED_TRACE(static_cast<int>(p.accuracy));
                    std::fenv_t saved;
                    if (std::feholdexcept(&saved) != 0)
                        GTEST_SKIP();
                    const auto error = std::feraiseexcept(FE_DIVBYZERO);
                    const volatile T value = md::dot(p, x, y);
                    const auto raised = std::fetestexcept(
                        FE_INVALID | FE_OVERFLOW | FE_INEXACT | FE_DIVBYZERO);
                    ASSERT_EQ(std::fesetenv(&saved), 0);
                    if (error)
                        GTEST_SKIP();
                    EXPECT_EQ(value, T{0});
                    EXPECT_EQ(raised, FE_DIVBYZERO);
                };
                check(fast);
                check(balanced);
                check(accurate);
            }
        }
    };
    run(0.f);
    run(0.);
#else
    GTEST_SKIP();
#endif
}

TEST(ProductPolicy, PreserveRangeAndRequestedDtype) {
    md_test::for_each_denormal_mode([] {
        const volatile float small = std::numeric_limits<float>::denorm_min();
        const Fixed<float, 2> x{{small, 1}}, y{{0x1p127f, -0x1p-23f}};
        const Fixed<double, 2> a{{0x1p24 + 1., -0x1p24}}, b{{1., 1.}};
        const Fixed<double, 2> u{{0x1p1023, -0x1p1023}}, v{{2., 2.}};
        const Fixed<double, 2> tiny{{0x1p-538, 0x1p-538}};
        const Fixed<double, 2> weight{{0x1p-537, 0x1p-537}};
        const auto check = [&](auto p) {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(md::dot(p, tiny, weight)),
                      1u);
            EXPECT_EQ(md::dot(p, x, y), 0x1p-23f);
            EXPECT_EQ(md::dot(p, u, v), 0.);
            double dst{};
            (void)md::dot<float>(p, a, b, md::noalias(dst));
            EXPECT_EQ(dst, 0.);
        };
        check(fast);
        check(balanced);
        check(accurate);
    });
}
} // namespace
