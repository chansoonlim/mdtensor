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
} // namespace
