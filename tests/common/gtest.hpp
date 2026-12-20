/**
 * @file
 * @brief Tensor diagnostics for the public GoogleTest predicate interface.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <gtest/gtest.h>

#include <array>
#include <iomanip>
#include <limits>
#include <sstream>
#include <type_traits>

#include "static_assert.hpp"

namespace md_test {

// Test each independent x86 DAZ/FTZ combination.
// Use volatile input loads inside the callback to exercise runtime arithmetic.
template <class Check> void for_each_denormal_mode(Check check) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    struct Restore {
        unsigned saved = __builtin_ia32_stmxcsr();
        ~Restore() { __builtin_ia32_ldmxcsr(saved); }
    } state;
    constexpr unsigned daz = 1u << 6;
    constexpr unsigned ftz = 1u << 15;
    for (unsigned mode : {0u, daz, ftz, daz | ftz}) {
        SCOPED_TRACE(mode);
        __builtin_ia32_ldmxcsr((state.saved & ~(daz | ftz)) | mode);
        check();
        EXPECT_EQ(__builtin_ia32_stmxcsr() & (daz | ftz), mode);
    }
#else
    check();
#endif
}

} // namespace md_test

namespace md_test::detail {

template <std::size_t N>
void print_tuple(std::ostream &os, const std::array<std::size_t, N> &values) {
    os << '(';
    for (std::size_t i = 0; i < N; ++i) {
        if (i != 0)
            os << ", ";
        os << values[i];
    }
    if constexpr (N == 1)
        os << ',';
    os << ')';
}

template <class T> void print_value(std::ostream &os, T value) {
    if constexpr (std::is_floating_point_v<T>) {
        os << std::setprecision(std::numeric_limits<T>::max_digits10) << value;
    } else if constexpr (std::is_same_v<T, bool>) {
        os << std::boolalpha << value;
    } else {
        os << +value; // Print bytes as numbers.
    }
}

inline void print_value(std::ostream &os, integer_gap gap) {
    if (!gap.carry) {
        os << gap.low;
        return;
    }
    // Divide (UINTMAX_MAX + 1 + low) by ten without overflowing.
    constexpr auto max = std::numeric_limits<word>::max();
    const auto units = max % 10 + 1 + gap.low % 10;
    os << (max / 10 + gap.low / 10 + units / 10) << (units % 10);
}

constexpr const char *relation(op check) {
    switch (check) {
    case op::eq:
        return "==";
    case op::eq_nan:
        return "== (equal NaNs)";
    case op::ne:
        return "!=";
    case op::lt:
        return "<";
    case op::le:
        return "<=";
    case op::gt:
        return ">";
    case op::ge:
        return ">=";
    case op::near_abs:
        return "near";
    case op::close:
        return "allclose";
    case op::all:
        return "all";
    case op::any:
        return "any";
    case op::none:
        return "none";
    }
    return "unknown";
}

template <op Op>
::testing::AssertionResult report(const char *lhs, const char *rhs,
                                  const auto &a, const auto &b,
                                  tolerance t = {}) {
    const auto check = compare<Op>(a, b, t);
    if (check.passed())
        return ::testing::AssertionSuccess();

    // Avoid formatting entire arrays. Report only the first logical mismatch.
    std::ostringstream os;
    os << "Expected ";
    if (rhs) {
        os << lhs << ' ' << relation(Op) << ' ' << rhs;
    } else {
        os << relation(Op) << '(' << lhs << ')';
    }
    os << "\nshape=";
    print_tuple(os, shape(a));
    if (rhs) {
        os << " vs ";
        print_tuple(os, shape(b));
    }
    switch (check.reason) {
    case failure::shape:
        os << " (shape mismatch)";
        break;
    case failure::element:
        os << "\nindex=";
        print_tuple(os, check.index);
        os << " actual=";
        print_value(os, check.actual);
        os << " expected=";
        print_value(os, check.expected);
        if constexpr (Op == op::near_abs || Op == op::close) {
            os << " abs_error=";
            print_value(os, distance(check.actual, check.expected));
        }
        break;
    case failure::identical:
        os << " (no unequal pair)";
        break;
    case failure::no_true:
        os << " (no true element)";
        break;
    case failure::invalid_tolerance:
        os << " (tolerances must be nonnegative)";
        break;
    case failure::none:
        break;
    }
    if constexpr (Op == op::near_abs || Op == op::close) {
        os << " atol=";
        print_value(os, t.atol);
        if constexpr (Op == op::close) {
            os << " rtol=";
            print_value(os, t.rtol);
            os << " equal_nan=" << std::boolalpha << t.equal_nan;
        }
    }
    return ::testing::AssertionFailure() << os.str();
}

template <op Op>
::testing::AssertionResult binary(const char *x, const char *y, const auto &a,
                                  const auto &b) {
    return report<Op>(x, y, a, b);
}

template <op Op>
::testing::AssertionResult mask(const char *expr, const auto &a) {
    return report<Op>(expr, nullptr, a, Op != op::none);
}

inline ::testing::AssertionResult near_abs(const char *x, const char *y,
                                           const char *, const auto &a,
                                           const auto &b, double error) {
    return report<op::near_abs>(x, y, a, b, {0., error});
}

inline ::testing::AssertionResult allclose(const char *x, const char *y,
                                           const char *, const auto &a,
                                           const auto &b, tolerance t) {
    return report<op::close>(x, y, a, b, t);
}

} // namespace md_test::detail

// NEAR(a, b, atol) uses the absolute distance at least in double precision.
// ALLCLOSE(a, b[, rtol, atol, equal_nan]) tests |a-b| <= atol + rtol*|b|.
// EQ_NAN also accepts paired NaNs. ALL, ANY and NONE reduce masks.
// Pass the original expressions to GoogleTest exactly once. Parenthesize
// arguments containing top-level commas, including template argument lists.
#define MDTENSOR_CHECK_2(check, kind, a, b)                                    \
    check(::md_test::detail::binary<::md_test::op::kind>, a, b)

#define EXPECT_MD_EQ(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, eq, a, b)
#define EXPECT_MD_EQ_NAN(a, b)                                                 \
    MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, eq_nan, a, b)
#define EXPECT_MD_NE(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, ne, a, b)
#define EXPECT_MD_LT(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, lt, a, b)
#define EXPECT_MD_LE(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, le, a, b)
#define EXPECT_MD_GT(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, gt, a, b)
#define EXPECT_MD_GE(a, b) MDTENSOR_CHECK_2(EXPECT_PRED_FORMAT2, ge, a, b)

#define ASSERT_MD_EQ(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, eq, a, b)
#define ASSERT_MD_EQ_NAN(a, b)                                                 \
    MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, eq_nan, a, b)
#define ASSERT_MD_NE(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, ne, a, b)
#define ASSERT_MD_LT(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, lt, a, b)
#define ASSERT_MD_LE(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, le, a, b)
#define ASSERT_MD_GT(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, gt, a, b)
#define ASSERT_MD_GE(a, b) MDTENSOR_CHECK_2(ASSERT_PRED_FORMAT2, ge, a, b)

#define EXPECT_MD_NEAR(a, b, error)                                            \
    EXPECT_PRED_FORMAT3(::md_test::detail::near_abs, a, b, error)
#define ASSERT_MD_NEAR(a, b, error)                                            \
    ASSERT_PRED_FORMAT3(::md_test::detail::near_abs, a, b, error)
#define EXPECT_MD_ALLCLOSE(a, b, ...)                                          \
    EXPECT_PRED_FORMAT3(::md_test::detail::allclose, a, b,                     \
                        (::md_test::tolerance(__VA_ARGS__)))
#define ASSERT_MD_ALLCLOSE(a, b, ...)                                          \
    ASSERT_PRED_FORMAT3(::md_test::detail::allclose, a, b,                     \
                        (::md_test::tolerance(__VA_ARGS__)))

#define MDTENSOR_CHECK_MASK(check, kind, ...)                                  \
    check(::md_test::detail::mask<::md_test::op::kind>, (__VA_ARGS__))

#define EXPECT_MD_ALL(...)                                                     \
    MDTENSOR_CHECK_MASK(EXPECT_PRED_FORMAT1, all, __VA_ARGS__)
#define EXPECT_MD_ANY(...)                                                     \
    MDTENSOR_CHECK_MASK(EXPECT_PRED_FORMAT1, any, __VA_ARGS__)
#define EXPECT_MD_NONE(...)                                                    \
    MDTENSOR_CHECK_MASK(EXPECT_PRED_FORMAT1, none, __VA_ARGS__)
#define ASSERT_MD_ALL(...)                                                     \
    MDTENSOR_CHECK_MASK(ASSERT_PRED_FORMAT1, all, __VA_ARGS__)
#define ASSERT_MD_ANY(...)                                                     \
    MDTENSOR_CHECK_MASK(ASSERT_PRED_FORMAT1, any, __VA_ARGS__)
#define ASSERT_MD_NONE(...)                                                    \
    MDTENSOR_CHECK_MASK(ASSERT_PRED_FORMAT1, none, __VA_ARGS__)
