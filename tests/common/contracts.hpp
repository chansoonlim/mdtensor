/**
 * @file
 * @brief Shared contracts for binary, masked elementwise operations.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <optional>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#endif
#include "combinations.hpp"
#include "gtest.hpp"

namespace md_test {

// Store the public call adapter and an independent scalar reference together.
// Keep result type explicit so an accidental promotion change fails to compile.
template <class Left, class Right, class Result, auto Apply, auto Scalar>
struct binary_contract {
    using left = Left;
    using right = Right;
    using result = Result;
    static constexpr auto reference = Scalar;

    template <auto Exec, class... Args>
    static constexpr auto call(Args &&...args) {
        return Apply(Exec, std::forward<Args>(args)...);
    }

    // Keep the mask in the fourth argument for all for_each_output variants.
    template <auto Exec, class... Out>
    static auto masked(const auto &x, const auto &y, const auto &mask,
                       Out &&...out) {
        if constexpr (sizeof...(out) == 0)
            return call<Exec>(x, y, std::nullopt, mask);
        else
            return call<Exec>(x, y, std::forward<Out>(out)..., mask);
    }
};

// Exercise both policy axes while keeping the contract test small enough
// for normal CI builds. Include the current default as a control.
template <class Check> void for_each_policy(Check check) {
    namespace md = mdtensor;
    check.template operator()<md::exec::accurate>();
    check.template operator()<md::exec::fast>();
    check.template operator()<md::exec::default_policy>();
    check.template operator()<md::exec::fast.on<md::Backend::NATIVE>()>();
    check.template operator()<md::exec::balanced.on<md::Backend::SIMD>()>();
#ifdef MDTENSOR_USE_OPENMP
    check.template operator()<md::exec::openmp>();
#endif
}

// The static probe uses exactly representable small integers.
// Register operations with an exact reference over that domain.
template <class Op> constexpr bool static_binary_contract() {
    namespace md = mdtensor;
    using Row = md::extents<std::size_t, 3>;
    const md::tensor<typename Op::left, Row> x{{-3, 2, 7}};
    const typename Op::right y = 2;
    const auto out = Op::template call<md::exec::accurate>(x, y);
    static_assert(decltype(out)::rank() == 1);
    static_assert(decltype(out)::static_extent(0) == 3);
    static_assert(std::same_as<typename decltype(out)::value_type,
                               typename Op::result>);
    for (std::size_t i = 0; i < 3; ++i)
        if (out(i) != Op::reference(x(i), y))
            return false;
    return true;
}

template <class Op, auto Exec>
void check_binary_contract(std::size_t n, bool broadcast) {
    namespace md = mdtensor;
    using X = typename Op::left;
    using Y = typename Op::right;
    using R = typename Op::result;
    using Shape = md::dims<1>;
    constexpr std::size_t capacity = 65;
    ASSERT_LE(n, capacity);
    SCOPED_TRACE(::testing::Message()
                 << "accuracy=" << static_cast<int>(Exec.accuracy)
                 << " backend=" << static_cast<int>(Exec.backend)
                 << " n=" << n << " broadcast=" << broadcast);

    std::array<X, capacity + 1> a{};
    std::array<Y, capacity> b{};
    std::array<bool, capacity> selected{};
    std::array<R, capacity + 1> dst{};
    for (std::size_t i = 0; i <= n; ++i)
        a[i] = static_cast<X>(static_cast<int>(i % 13) - 6);
    for (std::size_t i = 0; i < b.size(); ++i)
        b[i] = static_cast<Y>(2 + i % 4);
    // A round trip through float would erase this bit before the addition.
    if constexpr (std::same_as<X, double> && std::same_as<Y, float>)
        a[0] = 1. + 0x1p-30;
    const auto original = a;
    const md::mdspan<const X, Shape> x(a.data(), n);
    const md::mdspan<const Y, Shape> y(b.data(), broadcast ? 1 : n);
    const md::mdspan<const bool, Shape> mask(selected.data(), n);
    md::mdspan<R, Shape> out(dst.data(), n);

    for (int pattern : {0, 1, 2}) {
        SCOPED_TRACE(::testing::Message() << "mask pattern=" << pattern);
        for (std::size_t i = 0; i < n; ++i)
            selected[i] = pattern == 1 || (pattern == 2 && i % 3 != 1);
        const auto reference = [&](std::size_t i) {
            return Op::reference(original[i], b[broadcast ? 0 : i]);
        };
        for_each_output(out, [&](auto &&...dest) {
            a = original;
            // Invert the expected Boolean value too, so a missed write fails.
            for (std::size_t i = 0; i < n; ++i)
                dst[i] = static_cast<R>(!reference(i));
            const auto before = dst;
            const auto result = Op::template masked<Exec>(
                x, y, mask, std::forward<decltype(dest)>(dest)...);
            static_assert(
                std::same_as<typename decltype(result)::value_type, R>);
            ASSERT_EQ(result.extent(0), n);
            if constexpr (sizeof...(dest) != 0) {
                ASSERT_EQ(result.data_handle(), dst.data());
            }
            // Only supplied destinations promise preserved false lanes.
            for (std::size_t i = 0; i < n; ++i) {
                if (selected[i]) {
                    ASSERT_EQ(result(i), reference(i)) << i;
                } else if constexpr (sizeof...(dest) != 0) {
                    ASSERT_EQ(dst[i], before[i]) << i;
                }
            }
            EXPECT_EQ(dst[n], before[n]);
            EXPECT_EQ(a, original);
        });

        // Shifted views can overwrite a future input. NO_ALIAS would violate
        // its precondition. Use the original values even for false lanes.
        if constexpr (std::same_as<X, R>) {
            md::mdspan<R, Shape> shifted(a.data() + 1, n);
            const auto overlap = [&](auto &&dest) {
                a = original;
                (void)Op::template call<Exec>(
                    x, y, std::forward<decltype(dest)>(dest), mask);
                EXPECT_EQ(a[0], original[0]);
                for (std::size_t i = 0; i < n; ++i) {
                    const R expected =
                        selected[i] ? reference(i) : original[i + 1];
                    ASSERT_EQ(shifted(i), expected) << i;
                }
            };
            {
                SCOPED_TRACE("shifted AUTO");
                overlap(shifted);
            }
            {
                SCOPED_TRACE("shifted ALWAYS_COPY");
                overlap(md::always_copy(shifted));
            }
        }
    }
}

} // namespace md_test
