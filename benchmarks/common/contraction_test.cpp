// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <limits>

#include "benchmarks/common/contraction.hpp"

namespace {
using benchmarking::contraction_reference;

template <md::Accuracy A>
void check_controls(const contraction_reference &reference, float expected,
                    std::size_t length) {
    EXPECT_NO_THROW(reference.checked_error<A>(expected, length));
    for (const float value : {0.f, -expected, expected + 1,
                              std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()})
        EXPECT_THROW(reference.checked_error<A>(value, length),
                     std::runtime_error);
}

TEST(ContractionCheck, LongSeededInputsRejectCorruptResults) {
    for (const std::size_t n : {100'000, 1'000'000}) {
        const auto x =
            benchmarking::contraction_input<float>(md::dims<1>{n}, 1);
        const auto y =
            benchmarking::contraction_input<float>(md::dims<1>{n}, 2);
        contraction_reference reference;
        for (std::size_t i = 0; i < n; ++i)
            reference.add(static_cast<long double>(x(i)) * y(i));
        const auto verify = [&](auto policy) {
            const float result = md::dot(policy, x, y);
            check_controls<policy.accuracy>(reference, result, n);
        };
        verify(md::exec::fast);
        verify(md::exec::balanced);
        verify(md::exec::accurate);
    }
}

TEST(ContractionCheck, KnownSignAfterCancellation) {
    contraction_reference positive, cancelling;
    constexpr std::size_t length = 1'000'001;
    for (std::size_t i = 0; i < length; ++i) {
        positive.add(0.25L);
        cancelling.add(i % 2 ? -1 : 1);
    }
    const auto verify = [&](auto policy) {
        check_controls<policy.accuracy>(cancelling, 1.f, length);
        EXPECT_NO_THROW(positive.checked_error<policy.accuracy>(
            0.25f * length, length));
        for (float value : {0.f, -0.25f * length})
            EXPECT_THROW(positive.checked_error<policy.accuracy>(value, length),
                         std::runtime_error);
    };
    verify(md::exec::fast);
    verify(md::exec::balanced);
    verify(md::exec::accurate);
    contraction_reference zero;
    EXPECT_EQ(zero.checked_error<md::Accuracy::FAST>(0.f, 0), 0);
    EXPECT_THROW(zero.checked_error<md::Accuracy::FAST>(1.f, 0),
                 std::runtime_error);
}
} // namespace
