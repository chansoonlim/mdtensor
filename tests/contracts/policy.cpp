// SPDX-License-Identifier: Apache-2.0
// Compile the same entry points against modular and amalgamated headers.
#include "tests/common/gtest.hpp"

#include <concepts>
#include <type_traits>
#include <utility>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/mdtensor.hpp"
#endif

namespace {
namespace md = mdtensor;
using A = md::Accuracy;
using B = md::Backend;

constexpr auto control = md::exec::fast.on<B::NATIVE>();
constexpr auto other = md::exec::native.with_accuracy<A::FAST>();
static_assert(std::is_empty_v<md::Policy<>>);
static_assert(std::same_as<decltype(control), decltype(other)>);
static_assert(
    std::same_as<decltype(control), const md::Policy<A::FAST, B::NATIVE>>);
static_assert(md::Policy<>::accuracy == A::BALANCED);
static_assert(std::same_as<decltype(md::exec::default_policy),
                           const md::Policy<A::BALANCED, B::AUTO>>);
static_assert(std::same_as<decltype(md::exec::balanced),
                           decltype(md::exec::default_policy)>);
static_assert(md::exec::accurate.accuracy == A::ACCURATE);
static_assert(md::exec::native.accuracy == A::BALANCED);
static_assert(md::exec::native.backend == B::NATIVE);
static_assert(md::Policy<>::backend == B::AUTO);
static_assert(md::exec::simd.accuracy == A::BALANCED);
static_assert(md::exec::balanced.on<B::SIMD>().accuracy == A::BALANCED);
#ifdef MDTENSOR_USE_OPENMP
static_assert(md::exec::openmp.accuracy == A::BALANCED);
static_assert(md::exec::openmp.backend == B::OPENMP);
#endif

struct Impostor {
    static constexpr A accuracy = A::FAST;
    static constexpr B backend = B::AUTO;
};
static_assert(md::core::policy_c<decltype((control))>);
static_assert(Impostor::accuracy == md::exec::fast.accuracy &&
              Impostor::backend == md::exec::fast.backend);
static_assert(!md::core::policy_c<Impostor>);

template <class T>
concept CanAdd = requires(T t) { md::add(t, 2., 3.); };
template <class T>
concept AsInput = requires(T t) { md::isclose(1, t); };
template <class T>
concept AsTolerance = requires(T t) { md::allclose(control, 1., 2., t); };
template <class T>
concept Twice = requires(T t) { md::isclose(t, t, 1., 2.); };
static_assert(!CanAdd<Impostor> && CanAdd<decltype(control)>);
static_assert(!AsInput<decltype(control)> && !AsTolerance<decltype(control)>);
static_assert(!Twice<decltype(control)>);

using Matrix = md::tensor<int, md::extents<std::size_t, 2, 2>>;
using Tag = decltype(md::noalias(std::declval<Matrix &>()));
template <class T>
concept IsRtol = requires(T t) { md::isclose(control, 1., 2., t); };
template <class T>
concept AsSource = requires(T t) { md::copy(control, t); };
template <class T>
concept AsPrototype = requires(T t) { md::full_like(control, t, 0); };
static_assert(!AsInput<Tag> && !IsRtol<Tag> && !AsTolerance<Tag>);
static_assert(!AsSource<Tag> && !AsPrototype<Tag>);
static_assert(AsSource<Matrix> && AsPrototype<Matrix>);
struct OwnerAdapter {
    Matrix to_mdspan() const;
};
static_assert(!AsSource<OwnerAdapter> && !AsInput<OwnerAdapter>);

// Policy-free APIs must reject misplaced selectors during overload resolution.
// In particular a mismatched rank must not silently turn a policy into false.
template <class T>
concept ComparedAsData =
    requires(T t, Matrix &m) { md::array_equal(t, m); } ||
    requires(T t, Matrix &m) { md::array_equal(m, t, true); } ||
    requires(T t, Matrix &m) { md::array_equiv(t, m); } ||
    requires(T t, Matrix &m) { md::array_equiv(m, t); };

template <class T>
concept UsedAsData =
    requires(T t) { md::empty_like<int>(t); } ||
    requires(T t) { md::flatten(t); } || requires(T t) { md::reshape(t, 4); } ||
    requires(T t) { md::expand_dims<0>(t); } ||
    requires(T t) { md::transpose(t); } ||
    requires(T t) { md::broadcast(t); } ||
    requires(T t) { md::broadcast_to(t, md::dims<2>{2, 2}); } ||
    requires(T t, Matrix &m) { md::concatenate(m, t); };

template <class T>
concept UsedAsShape = requires(T t) { md::empty(t); } ||
                      requires(T t, Matrix &m) { md::reshape(m, t); } ||
                      requires(T t, Matrix &m) { md::broadcast_to(m, t); } ||
                      requires(T t) { md::random::rand(t); } ||
                      requires(T t) { md::random::uniform(t); } ||
                      requires(T t) { md::random::randint(t); };

template <class T>
concept UsedAsBound = requires(T t) { md::random::uniform(2, t, 5.); } ||
                      requires(T t) { md::random::uniform(2, 1., t); } ||
                      requires(T t) { md::random::randint(2, t, 5); } ||
                      requires(T t) { md::random::randint(2, 1, t); };

template <class T>
constexpr bool reserved_input =
    !ComparedAsData<T> && !UsedAsData<T> && !UsedAsShape<T> && !UsedAsBound<T>;
static_assert(reserved_input<decltype(control)>);
static_assert(reserved_input<md::Policy<> &>);
static_assert(reserved_input<Tag>);
static_assert(reserved_input<OwnerAdapter &>);
static_assert(reserved_input<decltype(md::always_copy(std::declval<int &>()))>);

template <class T>
concept UsedAsGeneratorOutput =
    requires(T t) { md::random::rand(2, t); } ||
    requires(T t) { md::random::uniform(2, 0., 1., t); } ||
    requires(T t) { md::random::randint(2, 0, 1, t); } ||
    requires(T t) { md::arange(0, 2, 1, t); } ||
    requires(T t) { md::arange<2>(0, 1, t); } ||
    requires(T t) { md::arange(md::dims<1>{2}, 0, 1, t); };

static_assert(!UsedAsGeneratorOutput<md::Policy<> &>);
static_assert(!UsedAsGeneratorOutput<OwnerAdapter &>);

static_assert([] {
    struct Buffer {
        md::tensor<int, md::extents<std::size_t, 2>> storage{};
        constexpr auto to_mdspan() { return storage.to_mdspan(); }
    } out;
    const auto view = md::arange<2>(1, 2, out);
    return view.data_handle() == out.storage.data() && out.storage(1) == 3;
}());

// Shape operations do not require arithmetic elements. A caller can still
// explicitly obtain the underlying view to read a tagged destination.
static_assert([] {
    struct Label {
        int id;
    };
    md::tensor<Label, md::extents<std::size_t, 2>> labels{};
    auto a = md::empty_like<int>(labels);
    a(1) = 3;
    auto tag = md::noalias(a);
    return md::reshape(labels, 2).size() == 2 &&
           md::array_equal(md::to_const_mdspan(tag), a);
}());

constexpr Matrix m{{1, 2, 3, 4}};
static_assert(md::sum(m, 1) == 11);
static_assert(md::sum(control, m, 1) == 11);
constexpr auto row = md::sum<double, true>(control, m, md::axes<-1>{});
static_assert(std::same_as<typename decltype(row)::value_type, double>);
static_assert(decltype(row)::static_extent(1) == 1 && row(1, 0) == 7);

template <auto Exec> constexpr bool pipeline() {
    const auto a = md::multiply(Exec, m, 2);
    const auto b = md::subtract(Exec, a, m);
    const auto bits = md::bitwise_and(Exec, b, 1);
    const auto mask = md::less(Exec, b, 3);
    Matrix out{{9, 9, 9, 9}};
    (void)md::add(Exec, b, bits, md::noalias(out), mask);
    return out(0, 0) == 2 && out(0, 1) == 2 && out(1, 0) == 9 &&
           out(1, 1) == 9 && md::allclose(Exec, b, m);
}
static_assert(pipeline<control>());
static_assert(pipeline<md::exec::balanced>());
static_assert(pipeline<md::exec::simd>());

// A user accessor brings its own namespace into argument-dependent lookup.
// Explicit policy selection must still call the library's output helpers.
namespace external {
struct Shape {
    std::size_t size;
};
constexpr auto to_extents(Shape shape) { return md::dims<1>{shape.size}; }

struct Access {
    using reference = double &;
    using data_handle_type = double *;
    using offset_policy = Access;
    using element_type = double;
    constexpr double &access(double *p, std::size_t i) const { return p[i]; }
    constexpr double *offset(double *p, std::size_t i) const { return p + i; }
};
using View = md::mdspan<double, md::extents<std::size_t, 2>,
                        md::core::stdex::layout_right, Access>;
template <auto> void with_alias_mode(View &) = delete;
template <class, class T> void empty_like(const T &) = delete;
} // namespace external

static_assert([] {
    double data[2]{1, 2};
    external::View v(data, external::View::mapping_type{}, external::Access{});
    const external::Shape shape{2};
    if (md::reshape(v, shape)(1) != 2 || md::broadcast_to(v, shape)(1) != 2)
        return false;
    const auto saved = md::copy(control, v);
    (void)md::add(control, saved, 1., md::noalias(v));
    (void)md::add(control, v, 1., md::always_copy(v));
    return data[0] == 3 && data[1] == 4;
}());

TEST(Policy, OrdinaryAndBackendOnlyCallsUseBalanced) {
    // Use non-dyadic decimal inputs across different pairwise block sizes.
    // Compare equivalent calls in this build, without fixing historical bits.
    for (std::size_t n : {129u, 193u, 256u, 257u, 1025u}) {
        auto a = md::full<float>(md::dims<1>{n}, .1f);
        const auto expected = md::sum(md::exec::balanced, a);
        EXPECT_EQ(md::sum(a), expected);
        EXPECT_EQ(md::sum(md::exec::native, a), expected);
        EXPECT_EQ(md::sum(md::exec::simd, a), expected);
#ifdef MDTENSOR_USE_OPENMP
        EXPECT_EQ(md::sum(md::exec::openmp, a), expected);
#endif
    }
}

TEST(Policy, ReuseExecutionChoiceAcrossDifferentDestinations) {
    Matrix out{};
    (void)md::matmul(control, m, m, md::noalias(out));
    // Here the output aliases the left input. Neither FAST nor NATIVE
    // makes a promise about the storage of a later operation.
    (void)md::matmul(control, out, m, out);
    EXPECT_EQ(out(0, 0), 37);
    EXPECT_EQ(out(1, 1), 118);
    (void)md::subtract(control, out, m, md::always_copy(out));
    EXPECT_EQ(out(0, 0), 36);
    EXPECT_EQ(out(1, 1), 114);
    EXPECT_TRUE(pipeline<control>());
}
} // namespace
