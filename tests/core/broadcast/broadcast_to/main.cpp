/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/zeros.hpp"
#include "mdtensor/logic/any.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/manipulation/transpose.hpp"
#include "mdtensor/math/max.hpp"
#include "mdtensor/math/min.hpp"
#include "mdtensor/math/sum.hpp"
#endif

namespace md = mdtensor;

TEST(broadcast_to, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::core::tensor<value_t, md::core::extents<index_t, 3>>{{1, 2, 3}};
    constexpr auto b =
        md::core::tensor<value_t, md::core::extents<index_t, 3, 3>>{
            {1, 2, 3, 1, 2, 3, 1, 2, 3}};

    static_assert([&] {
        const auto c =
            md::core::broadcast_to(a, md::core::extents<index_t, 3, 3>{});

        if (!md::core::is_same_extents(b.extents(), c.extents())) {
            return false;
        }

        for (std::size_t i = 0; i < b.extent(0); i++) {
            for (std::size_t j = 0; j < b.extent(1); j++) {
                if (b(i, j) != c(i, j)) {
                    return false;
                }
            }
        }
        return true;
    }());
}

namespace {
namespace ex = md::core::stdex;

TEST(BroadcastTo, NarrowTargetKeepsMaskPitch) {
    const md::tensor<int, md::dims<2, std::uint8_t>> x{{1, 2, 4, 8}, 2, 2};
    auto storage = md::zeros<bool>(md::dims<2>{2, 258});
    storage(1, 0) = storage(1, 1) = true;
    const auto mask =
        md::submdspan(storage, md::full_extent, md::slice<0, 2>{});
    const auto view = md::broadcast_to(mask, x.extents());

    EXPECT_EQ(view.stride(0), mask.stride(0));
    EXPECT_EQ(&view(1, 0), &storage(1, 0));
    EXPECT_EQ(md::sum(x, 0, mask), 12);
    EXPECT_EQ(md::sum(x, 0, view), 12);
    EXPECT_EQ(md::min(x, 99, view), 4);
    EXPECT_EQ(md::max(x, -99, view), 8);
    EXPECT_TRUE(md::any(x, view));
}

constexpr bool wide_span() {
    // Each stride fits in uint8_t but the last element's offset does not.
    using E = md::dims<2>;
    using L = ex::layout_stride;
    bool data[403]{};
    const md::mdspan<bool, E, L> mask{
        data, L::mapping<E>{E{3, 2}, std::array<std::size_t, 2>{200, 2}}};
    using Target = md::extents<std::uint8_t, 4, md::dyn, 2>;
    const auto view = md::broadcast_to(mask, Target{3});
    static_assert(decltype(view)::static_extent(0) == 4);
    static_assert(decltype(view)::static_extent(1) == md::dyn);
    return view.stride(0) == 0 && &view(3, 2, 1) == &data[402] &&
           view.mapping().required_span_size() ==
               mask.mapping().required_span_size();
}

TEST(BroadcastTo, NarrowTargetKeepsFullSpan) {
    static_assert(wide_span());
    EXPECT_TRUE(wide_span());
}

// Store logical elements at offsets 1, 3, 5, ... relative to the handle.
struct OddLayout {
    template <class E> struct mapping : ex::layout_right::mapping<E> {
        using base = ex::layout_right::mapping<E>;
        using base::base;
        using layout_type = OddLayout;
        using index_type = typename E::index_type;

        constexpr index_type operator()(auto... indices) const noexcept {
            return 1 + 2 * base::operator()(indices...);
        }
        constexpr index_type stride(std::size_t axis) const noexcept
            requires(E::rank() > 0)
        {
            return 2 * base::stride(axis);
        }
        constexpr index_type required_span_size() const noexcept {
            return 2 * base::required_span_size();
        }
        static constexpr bool is_always_exhaustive() noexcept { return false; }
        constexpr bool is_exhaustive() const noexcept {
            return required_span_size() == 0;
        }

        // Slicing a vector for an alias snapshot yields a scalar.
        friend constexpr auto submdspan_mapping(const mapping &m, index_type i)
            requires(E::rank() == 1)
        {
            using scalar = ex::layout_right::mapping<md::extents<index_type>>;
            return ex::submdspan_mapping_result<scalar>{scalar{}, m(i)};
        }
    };
};

TEST(BroadcastTo, WherePreservesOriginAcrossAliasModes) {
    using E = md::dims<1>;
    const md::tensor<int, E> x{{1, 2, 4}, 3};
    bool data[]{false, true, false, false, false, true};
    const md::mdspan<bool, E, OddLayout> mask{data,
                                              OddLayout::mapping<E>{E{3}}};
    const auto view = md::broadcast_to(mask, x.extents());
    EXPECT_EQ(&view(0), &data[1]);
    EXPECT_EQ(&view(2), &data[5]);
    EXPECT_EQ(md::sum(x, 0, mask), 5);
    EXPECT_TRUE(md::any(x, mask));

    constexpr auto axis = md::axes<0>{};
    std::intptr_t out = 0;
    static_cast<void>(md::sum(x, axis, md::noalias(out), 0, mask));
    EXPECT_EQ(out, 5);
    out = 0;
    static_cast<void>(md::sum(x, axis, md::always_copy(out), 0, mask));
    EXPECT_EQ(out, 5);
    out = 0;
    static_cast<void>(md::sum(x, axis, out, 0, mask));
    EXPECT_EQ(out, 5);
}

// offset() consumes the accessor's shift and returns an ordinary pointer.
struct Shift {
    using element_type = int;
    using data_handle_type = int *;
    using reference = int &;
    using offset_policy = ex::default_accessor<int>;

    std::size_t start;
    constexpr operator offset_policy() const { return {}; }
    constexpr int &access(int *p, std::size_t i) const { return p[start + i]; }
    constexpr int *offset(int *p, std::size_t i) const { return p + start + i; }
};

constexpr bool shifted_views() {
    int data[10]{};
    using E = md::dims<2>;
    const md::mdspan<int, E, OddLayout, Shift> matrix{
        data, OddLayout::mapping<E>{E{2, 2}}, Shift{2}};
    const auto b = md::broadcast_to(matrix, md::dims<3>{3, 2, 2});
    const auto again = md::broadcast_to(b, md::dims<4>{2, 3, 2, 2});
    using S = md::extents<std::size_t>;
    const md::mdspan<int, S, OddLayout, Shift> scalar{
        data, OddLayout::mapping<S>{S{}}, Shift{2}};
    const auto repeated = md::broadcast_to(scalar, md::dims<1>{3});
    return &b(0, 0, 0) == &data[3] && &b(2, 1, 1) == &data[9] &&
           &again(1, 2, 0, 1) == &data[5] && &repeated(2) == &data[3];
}

TEST(BroadcastTo, AppliesLayoutAndAccessorOffsetsOnce) {
    static_assert(shifted_views());
    EXPECT_TRUE(shifted_views());
}

constexpr bool transformed_views() {
    int data[14]{};
    using E = md::dims<2>;
    md::mdspan<int, E, OddLayout, Shift> matrix{
        data, OddLayout::mapping<E>{E{2, 3}}, Shift{2}};
    const auto t = md::transpose(matrix);
    t(0, 0) = 7;
    t(2, 1) = 9;
    using S = md::extents<std::size_t>;
    md::mdspan<int, S, OddLayout, Shift> scalar{
        data, OddLayout::mapping<S>{S{}}, Shift{2}};
    const auto row = md::reshape<md::core::CopyMode::FALSE>(scalar, 1);
    return &t(0, 1) == &matrix(1, 0) && data[3] == 7 && data[13] == 9 &&
           &row(0) == &scalar() && row(0) == 7;
}

TEST(ViewOrigin, TransposeAndReshapeApplyBothOffsetsOnce) {
    static_assert(transformed_views());
    EXPECT_TRUE(transformed_views());
}

TEST(BroadcastTo, EmptyCustomViewDoesNotComputeAnOrigin) {
    using E = md::dims<1>;
    constexpr md::mdspan<const bool, E, OddLayout> empty{
        nullptr, OddLayout::mapping<E>{E{0}}};
    constexpr auto view = md::broadcast_to(empty, md::dims<2>{3, 0});
    static_assert(view.data_handle() == nullptr && view.extent(1) == 0);
    EXPECT_THROW(static_cast<void>(md::broadcast_to(empty, E{2})),
                 std::invalid_argument);
}
} // namespace
