/**
 * @file
 * @brief Count C++ array and scalar allocations separately from timing.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tests/common/gtest.hpp"

#include <cstddef>
#include <cstdint>

#ifdef MDTENSOR_USE_SINGLE_HEADER
#include "mdtensor.hpp"
#else
#include "mdtensor/manipulation/broadcast_to.hpp"
#include "mdtensor/manipulation/concatenate.hpp"
#include "mdtensor/manipulation/flatten.hpp"
#include "mdtensor/math/add.hpp"
#endif

namespace md = mdtensor;

namespace {
struct Count {
    std::size_t calls = 0;
    std::size_t bytes = 0;
};

thread_local Count *active = nullptr;

Count measure(auto op) {
    Count cost;
    struct Reset {
        ~Reset() { active = nullptr; }
    } reset;
    active = &cost;
    op();
    return cost;
}

void record(std::size_t n) {
    if (active) {
        ++active->calls;
        active->bytes += n;
    }
}
} // namespace

// Only this Linux x86-64 test uses GNU ld's wrappers for operator new/new[].
// The library and measured benchmarks have no instrumentation.
extern "C" void *__real__Znwm(std::size_t);
extern "C" void *__real__Znam(std::size_t);
extern "C" void *__wrap__Znwm(std::size_t n) {
    record(n);
    return __real__Znwm(n);
}
extern "C" void *__wrap__Znam(std::size_t n) {
    record(n);
    return __real__Znam(n);
}

TEST(AliasCost, DirectTaggedConversionNeedsNoScratch) {
    md::tensor<double, md::dims<1>> source(4096);
    md::tensor<std::int8_t, md::dims<1>> out(4096);
    for (std::size_t i = 0; i < source.size(); ++i)
        source(i) = i + 0.75;

    const auto direct = measure([&] { md::noalias(out) = source; });
    EXPECT_EQ(out(4095), -1);
    EXPECT_EQ(direct.calls, 0u);
    const auto automatic = measure([&] {
        md::with_alias_mode<md::AliasMode::AUTO>(out) = source;
    });
    EXPECT_EQ(out(4095), -1);
    EXPECT_EQ(automatic.calls, 0u);

    const auto forced = measure([&] { md::always_copy(out) = source; });
    EXPECT_EQ(out(4095), -1);
    EXPECT_GE(forced.bytes, source.size() * sizeof(double));
}

TEST(AliasCost, RepeatedScalarUsesOneLocalValue) {
    md::tensor<int, md::dims<2>> out(2048, 1024);
    out(0, 0) = 1;
    const auto repeated = md::broadcast_to(out(0, 0), out.extents());
    const auto automatic = measure([&] {
        static_cast<void>(md::add(repeated, 1, out));
    });
    EXPECT_EQ(out(2047, 1023), 2);
    EXPECT_EQ(automatic.calls, 0u);
    RecordProperty("scalar_snapshot_bytes", static_cast<int>(automatic.bytes));

    // Check that we really instrumented a dynamic snapshot and that
    // explicitly requesting a full copy still copies the whole input.
    const auto forced = measure([&] {
        static_cast<void>(md::add(repeated, 1, md::always_copy(out)));
    });
    EXPECT_EQ(out(2047, 1023), 3);
    EXPECT_GE(forced.bytes, out.size() * sizeof(int));
}

namespace {
struct Reader {
    using element_type = const int;
    using data_handle_type = const int *;
    using reference = int;
    using offset_policy = Reader;
    int access(const int *p, std::size_t i) const { return p[i]; }
    auto offset(const int *p, std::size_t i) const { return p + i; }
};
} // namespace

TEST(AliasCost, FreshResultsAllocateOnlyTheirOwnStorage) {
    using E = md::dims<1>;
    using V = md::mdspan<const int, E, md::core::stdex::layout_right, Reader>;
    md::tensor<int, E> source(4096);
    source(0) = 7;
    const V v(source.data(), V::mapping_type(source.extents()), Reader{});
    int first = 0;
    const auto flat = measure([&] { first = md::flatten(v)(0); });
    EXPECT_EQ(first, 7);
    EXPECT_EQ(flat.calls, 1u);
    EXPECT_EQ(flat.bytes, source.size() * sizeof(int));

    const auto joined = measure([&] { first = md::concatenate(v, v)(4096); });
    EXPECT_EQ(first, 7);
    EXPECT_EQ(joined.calls, 1u);
    EXPECT_EQ(joined.bytes, 2 * source.size() * sizeof(int));
}
