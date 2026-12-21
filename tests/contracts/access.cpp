// SPDX-License-Identifier: Apache-2.0
// Cross an input proxy, masks, destination tags and both kinds of extent.
// Convert a floating-point proxy to the declared integer type before
// comparing or adding. Only a full snapshot consumes excluded values.
#include "tests/common/contracts.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

#ifndef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor/logic/equal.hpp"
#include "mdtensor/manipulation/copyto.hpp"
#include "mdtensor/math/add.hpp"
#endif

namespace {
namespace md = mdtensor;

struct Reader {
    using element_type = const int;
    using data_handle_type = const int *;
    using reference = double;
    using offset_policy = Reader;
    const int *base;
    unsigned *reads;
    double access(const int *p, std::size_t i) const {
        ++reads[p + i - base];
        return p[i] < 0 ? std::numeric_limits<double>::infinity() : p[i] + .25;
    }
    const int *offset(const int *p, std::size_t i) const { return p + i; }
};

template <class Shape, class T, class Apply>
void exercise(Shape shape, Apply apply, T selected, T sentinel) {
    using View =
        md::mdspan<const int, Shape, md::core::stdex::layout_right, Reader>;
    int values[]{3, 3, 3, 3};
    std::array<unsigned, 4> reads{};
    const View x(values, typename View::mapping_type(shape),
                 Reader{values, reads.data()});
    bool flags[4]{};
    const md::mdspan<const bool, Shape> mask(flags, shape);
    T dst[4]{};
    md::mdspan<T, Shape> out(dst, shape);
    for (unsigned bits : {0u, 5u, 15u}) {
        SCOPED_TRACE(bits);
        for (unsigned i = 0; i < 4; ++i)
            flags[i] = bits & (1u << i);
        md_test::for_each_output(out, [&](auto &&...dest) {
            constexpr bool supplied = sizeof...(dest) != 0;
            constexpr auto mode =
                md::core::combined_alias_mode_v<md::AliasMode::AUTO,
                                                decltype(dest)...>;
            constexpr bool full = mode == md::AliasMode::ALWAYS_COPY;
            const auto run = [&] {
                if constexpr (supplied)
                    return apply(x, dest..., mask);
                else
                    return apply(x, std::nullopt, mask);
            };
            for (unsigned i = 0; i < 4; ++i) {
                values[i] = 3;
                dst[i] = sentinel;
            }
            reads.fill(0);
            const auto y = run();
            for (unsigned i = 0; i < 4; ++i) {
                if (flags[i]) {
                    EXPECT_EQ(y(i / 2, i % 2), selected);
                } else if constexpr (supplied) {
                    EXPECT_EQ(dst[i], sentinel);
                }
                EXPECT_EQ(reads[i], unsigned(full || flags[i]));
                dst[i] = sentinel;
            }
            // The final selected conversion fails. An explicitly full
            // snapshot also reads unselected coordinates.
            values[3] = -1;
            if (flags[3] || full) {
                EXPECT_THROW((void)run(), std::invalid_argument);
                for (const auto v : dst) {
                    EXPECT_EQ(v, sentinel);
                }
            } else {
                EXPECT_NO_THROW((void)run());
            }
        });
    }
}

TEST(AccessContract, DeclaredTypeReadCountsAndExceptionBeforeWrite) {
    const auto check = [](auto shape) {
        exercise(
            shape,
            [](const auto &x, auto &&out, const auto &mask) {
                return md::add(x, 4, out, mask);
            },
            7, 9);
        exercise(
            shape,
            [](const auto &x, auto &&out, const auto &mask) {
                return md::equal(x, 3, out, mask);
            },
            true, false);
    };
    check(md::extents<std::size_t, 2, 2>{});
    check(md::dims<2>{2, 2});
}

// Declared and returned types match. The accessor may still observe each
// offset and each access, even when its offset_policy is the same type.
struct Observed {
    using element_type = const int;
    using data_handle_type = const int *;
    using reference = int;
    using offset_policy = Observed;

    unsigned *reads;
    const int *forbidden{};
    int access(const int *p, std::size_t i) const {
        return p[i] + static_cast<int>((*reads)++);
    }
    auto offset(const int *p, std::size_t i) const {
        if (p + i == forbidden)
            throw std::invalid_argument("unselected offset");
        return p + i;
    }
};

auto observed(auto shape, const int *p, unsigned &reads,
              const int *forbidden = nullptr) {
    using V = md::mdspan<const int, decltype(shape),
                         md::core::stdex::layout_right, Observed>;
    return V(p, typename V::mapping_type(shape), Observed{&reads, forbidden});
}

TEST(AccessContract, SingletonAxesReuseSelectedValuesAndMask) {
    const auto check = [](auto shape) {
        int value = 10, flag = 0;
        unsigned reads = 0, masks = 0;
        const auto input = observed(shape, &value, reads);
        const auto where = observed(shape, &flag, masks);
        using E = md::extents<std::size_t, 4>;
        md::tensor<int, E> out{};
        const md::tensor<bool, E> use{{true, false, true, true}};
        md_test::for_each_output(out, [&](auto &&...dest) {
            constexpr bool supplied = sizeof...(dest) != 0;
            constexpr auto mode =
                md::core::combined_alias_mode_v<md::AliasMode::AUTO,
                                                decltype(dest)...>;
            constexpr bool full = mode == md::AliasMode::ALWAYS_COPY;
            const auto run = [&](const auto &x, const auto &mask) {
                if constexpr (supplied)
                    return md::add(x, 1, dest..., mask);
                else
                    return md::add(x, 1, std::nullopt, mask);
            };
            reads = 0;
            const auto y = run(input, use);
            EXPECT_EQ(reads, 1u);
            for (int i : {0, 2, 3})
                EXPECT_EQ(y(i), 11);

            // The first mask read is false. A second one would enable a
            // write and cause the custom input to be read unnecessarily.
            for (int i = 0; i < 4; ++i)
                out(i) = 23;
            reads = masks = 0;
            if constexpr (supplied)
                (void)run(input, where);
            else
                (void)run(use, where);
            EXPECT_EQ(masks, 1u);
            EXPECT_EQ(reads, unsigned(full));
            for (int i = 0; i < 4; ++i)
                EXPECT_EQ(out(i), 23);

            if constexpr (supplied) {
                reads = masks = 0;
                md::copyto(dest..., input, where);
                EXPECT_EQ(masks, 1u);
                EXPECT_EQ(reads, unsigned(full));
                for (int i = 0; i < 4; ++i)
                    EXPECT_EQ(out(i), 23);
                reads = 0;
                md::copyto(dest..., input, use);
                EXPECT_EQ(reads, 1u);
                for (auto i : {0, 1, 2, 3})
                    EXPECT_EQ(out(i), use(i) ? 10 : 23);
            }
        });

        reads = 0;
        md::noalias(out) = input;
        EXPECT_EQ(reads, 1u);
        for (int i = 0; i < 4; ++i)
            EXPECT_EQ(out(i), 10);
    };
    check(md::extents<std::size_t, 1>{});
    check(md::dims<1>{1});
}

TEST(AccessContract, SelectBeforeTakingAnOffset) {
    using E = md::extents<std::size_t, 2>;
    int values[]{2, 7};
    unsigned reads = 0;
    const auto input = observed(E{}, values, reads, values + 1);
    const md::tensor<bool, E> use{{true, false}};
    md::tensor<int, E> out{};
    md_test::for_each_output(out, [&](auto &&...dest) {
        constexpr auto mode =
            md::core::combined_alias_mode_v<md::AliasMode::AUTO,
                                            decltype(dest)...>;
        out(0) = out(1) = 19;
        reads = 0;
        if constexpr (sizeof...(dest) == 0) {
            const auto y = md::add(input, 1, std::nullopt, use);
            EXPECT_EQ(y(0), 3);
        } else if constexpr (mode == md::AliasMode::ALWAYS_COPY) {
            EXPECT_THROW((void)md::add(input, 1, dest..., use),
                         std::invalid_argument);
            EXPECT_EQ(out(0), 19);
        } else {
            (void)md::add(input, 1, dest..., use);
            EXPECT_EQ(out(0), 3);
            reads = 0;
            md::copyto(dest..., input, use);
            EXPECT_EQ(out(0), 2);
        }
        EXPECT_EQ(reads, 1u);
        EXPECT_EQ(out(1), 19);
    });
}

TEST(AccessContract, CopyDefersLeadingSingletonOffsets) {
    int values[]{2, 7};
    unsigned reads = 0;
    const auto input =
        observed(md::extents<std::size_t, 1, 2>{}, values, reads, values);
    md::tensor<int, md::extents<std::size_t, 2>> out{{17, 19}};
    md::copyto(out, input, false);
    md::copyto(md::noalias(out), input, false);
    EXPECT_EQ(reads, 0u);
    EXPECT_EQ(out(0), 17);
    EXPECT_EQ(out(1), 19);
    EXPECT_THROW(md::copyto(md::always_copy(out), input, false),
                 std::invalid_argument);
}
} // namespace
