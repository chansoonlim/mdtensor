/**
 * @file
 * @brief test
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#include <gtest/gtest.h>

#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER // for single header include
#include "mdtensor.hpp"
#else
#include "mdtensor/core/base/submdspan.hpp"
#include "mdtensor/core/core.hpp"
#include "mdtensor/creation/copy.hpp"
#include "mdtensor/logic/array_equiv.hpp"
#include "mdtensor/manipulation/broadcast.hpp"
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/expand_dims.hpp"
#include "mdtensor/manipulation/reshape.hpp"
#include "mdtensor/util/to_string.hpp"
#endif

namespace md = mdtensor;

TEST(test, 1) {
    using value_t = int;
    using index_t = std::size_t;

    constexpr auto a =
        md::core::mdarray<value_t, md::core::extents<index_t, 2, 2>,
                          md::core::stdex::layout_right,
                          std::array<value_t, 9>>{{1, 2, 3, 4, 5, 6, 7, 8, 9}};

    auto b = md::core::submdspan(a, std::pair{0, 1}, 1);

    std::cout << "a: " << md::to_string(a) << std::endl;
    std::cout << "b: " << md::to_string(b) << std::endl;
}

TEST(submdspan, static_range_and_strided_extent) {
    md::tensor<int, md::extents<std::size_t, 6>> a{{0, 1, 2, 3, 4, 5}};

    const auto range = md::core::submdspan(a, md::core::slice<1, 4>{});
    static_assert(decltype(range)::static_extent(0) == 3);
    EXPECT_EQ(range(2), 3);

    const auto view =
        md::core::submdspan(a, md::core::stdex::extent_slice{1, 3, 2});
    ASSERT_EQ(view.extent(0), 3u);
    EXPECT_EQ(view.stride(0), 2u);
    EXPECT_EQ(view(2), 5);
    view(1) = 42;
    EXPECT_EQ(a(3), 42);
}

namespace {
// Define these probes before importing public names so only ADL can succeed.
template <typename T>
concept bare_view = requires(T &&a) { to_mdspan(std::forward<T>(a)); };
template <typename T>
concept bare_read = requires(T &&a) { to_const_mdspan(std::forward<T>(a)); };
template <typename T>
concept bare_write = requires(T &&a) { to_output_mdspan(std::forward<T>(a)); };

TEST(submdspan, UnqualifiedArrayConversions) {
    using A = md::tensor<int, md::dims<2>>;
    static_assert(bare_view<A &> && bare_read<A &> && bare_write<A &>);
    static_assert(bare_view<const A &> && bare_read<const A &> &&
                  !bare_write<const A &>);
    static_assert(!bare_view<A> && !bare_read<A> && !bare_write<A>);
    static_assert(!bare_view<const A> && !bare_read<const A> &&
                  !bare_write<const A>);
    using Tag = decltype(md::noalias(std::declval<A &>()));
    static_assert(bare_view<Tag> && bare_read<Tag> && bare_write<Tag>);
    static_assert(!md::core::writable_output_c<Tag>);
    static_assert(!bare_view<const md::Policy<> &> &&
                  !bare_read<const md::Policy<> &>);
    A a(2, 2);
    const auto read = to_const_mdspan(a);
    static_assert(std::is_const_v<typename decltype(read)::element_type>);
    to_output_mdspan(a)(1, 1) = 42;
    EXPECT_EQ(read(1, 1), 42);
    EXPECT_EQ(to_mdspan(std::as_const(a))(1, 1), 42);
}

using md::broadcast;
using md::broadcast_to;
using md::expand_dims;
using md::reshape;
using md::submdspan;
using md::submdspan_from_left;
using md::submdspan_from_right;
using md::submdspan_with_space;
using md::to_const_mdspan;
using md::to_mdspan;
using md::to_output_mdspan;

using Shape = md::extents<std::size_t, 2, 2>;
using Owner = md::tensor<int, Shape>;

// Include ADL candidates by deliberately calling each function unqualified.
template <typename T>
concept can_escape =
    requires { to_mdspan(std::declval<T>()); } ||
    requires { to_const_mdspan(std::declval<T>()); } ||
    requires { to_output_mdspan(std::declval<T>()); } ||
    requires { expand_dims<0>(std::declval<T>()); } ||
    requires { expand_dims(std::declval<T>(), md::axes<0>{}); } ||
    requires {
        reshape<md::core::CopyMode::FALSE>(std::declval<T>(), Shape{});
    } || requires { submdspan(std::declval<T>(), 0, md::full_extent); } ||
    requires { submdspan_from_left(std::declval<T>(), 0); } ||
    requires { submdspan_from_right(std::declval<T>(), 0); } ||
    requires { submdspan_with_space<0, 1>(std::declval<T>(), 0); } ||
    requires { broadcast_to(std::declval<T>(), Shape{}); };

TEST(submdspan, AdlRespectsOwnerLifetime) {
    static_assert(!can_escape<Owner> && !can_escape<const Owner>);
    static_assert([] {
        Owner a{{1, 2, 3, 4}};
        const auto &b = a;
        const auto tag = md::noalias(a);
        const auto row = submdspan(to_mdspan(a), 0, md::full_extent);
        row(1) = 8;
        return to_output_mdspan(a).data_handle() == a.data() &&
               to_mdspan(tag).data_handle() == a.data() &&
               to_const_mdspan(b)(0, 1) == 8 &&
               submdspan_from_left(a, 0)(1) == 8 &&
               submdspan_from_right(b, 1)(0) == 8 &&
               submdspan_with_space<0, 1>(a, 0)(1) == 8 &&
               broadcast_to(to_mdspan(b), Shape{})(0, 1) == 8;
    }());

    // Eager operations still read temporaries within a single expression.
    const auto copied = md::copy(Owner{{1, 2, 3, 4}});
    EXPECT_EQ(copied(1, 1), 4);
}

TEST(submdspan, TemporaryBorrowedStorageAndAliasTags) {
    using Borrow = md::core::mdarray<int, Shape, md::core::stdex::layout_right,
                                     std::span<int>>;
    static_assert(bare_view<Borrow> && bare_read<Borrow> && bare_write<Borrow>);
    static_assert(bare_view<const Borrow> && bare_read<const Borrow> &&
                  !bare_write<const Borrow>);
    static_assert([] {
        int data[] = {1, 2, 3, 4};
        auto borrow = [&] { return Borrow(Shape{}, std::span<int>{data}); };
        const auto row = submdspan(borrow(), 0, md::full_extent);
        const auto b = broadcast_to(borrow(), Shape{});
        const auto flat = reshape(borrow(), md::dims<1>{4});
        static_assert(md::mdspan_c<decltype(flat)>);
        to_output_mdspan(borrow())(0, 1) = 5;
        if (data[1] != 5 || row(1) != 5 || b(0, 1) != 5 || flat(1) != 5) {
            return false;
        }
        Owner a{{1, 2, 3, 4}};
        const auto v = to_mdspan(md::noalias(a));
        const auto r = to_const_mdspan(md::always_copy(a));
        md::to_output_mdspan(md::noalias(a))(0, 0) = 6;
        return v(0, 0) == 6 && r(0, 0) == 6 && a(0, 0) == 6;
    }());
}

template <typename In, typename Out>
concept indexed_broadcast = requires {
    broadcast(std::index_sequence<0, 0>{},
              std::integer_sequence<bool, true, false>{}, std::declval<In>(),
              std::declval<Out>());
};

TEST(submdspan, IndexedBroadcastRespectsOwnerLifetime) {
    using A = md::tensor<int, md::dims<2>>;
    static_assert(!indexed_broadcast<A, A &>);
    static_assert(!indexed_broadcast<const A, A &>);
    static_assert(!indexed_broadcast<A &, A>);
    static_assert(!indexed_broadcast<int, A &>);
    static_assert(indexed_broadcast<const A &, A &>);
    using Tag = decltype(md::noalias(std::declval<A &>()));
    static_assert(!indexed_broadcast<Tag, A &>);
    static_assert(indexed_broadcast<A &, Tag>);

    using Borrow = md::core::mdarray<int, Shape, md::core::stdex::layout_right,
                                     std::span<int>>;
    constexpr auto flags = std::integer_sequence<bool, true, false>{};
    int data[] = {1, 2, 3, 4};
    Owner out{};
    const auto result =
        broadcast(std::index_sequence<0, 0>{}, flags,
                  Borrow(Shape{}, std::span<int>{data}), md::noalias(out));
    const auto &[src, dst] = std::get<0>(result);
    data[3] = 7;
    dst(1, 1) = src(1, 1);
    EXPECT_EQ(out(1, 1), 7);

    // Eager consumers can safely use temporary owners and scalars.
    EXPECT_TRUE(md::core::can_broadcast(std::index_sequence<0, 0>{}, flags,
                                        Owner{}, out));
    md::core::batch([](int x, int &y) { y = x; }, flags, Owner{{2, 2, 2, 2}},
                    md::noalias(out));
    EXPECT_TRUE(md::array_equiv(Owner{{2, 2, 2, 2}}, 2));
    EXPECT_TRUE(md::array_equiv(out, 2));
}

TEST(submdspan, UnqualifiedReshapeAndExpandDims) {
    static_assert([] {
        using enum md::core::CopyMode;
        Owner a{{1, 2, 3, 4}};
        const auto shape = md::dims<1>{4};
        auto flat = reshape(a, shape);
        const auto view = reshape<FALSE>(a, shape);
        const auto copy = reshape<TRUE>(a, shape);
        const auto owned = reshape(Owner{{1, 2, 3, 4}}, shape);
        static_assert(md::mdspan_c<decltype(flat)> &&
                      md::mdarray_c<decltype(owned)>);
        const auto left = expand_dims<0>(a);
        const auto right = expand_dims(a, md::axes<2>{});
        flat(1) = 7;
        return view(1) == 7 && left(0, 0, 1) == 7 && right(0, 1, 0) == 7 &&
               copy(1) == 2 && owned(1) == 2;
    }());
}
} // namespace
