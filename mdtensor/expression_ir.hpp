/**
 * @file
 * @brief Compile-time equality saturation for ordered vector expressions.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "lazy_add.hpp"

namespace mdtensor::lazy {

// Only this summary escapes constant evaluation. Costs describe complete
// executions of this tree. Zero means no measurement for that alternative.
struct ExpressionIR {
    std::uint64_t key{};
    std::size_t operations{};
    bool saturated{}, fusable{};
    std::size_t nodes{}, classes{};

    [[nodiscard]] constexpr bool prefer_fused(std::uint64_t materialized_ps,
                                              std::uint64_t fused_ps) const {
        return fusable && fused_ps &&
               (!materialized_ps || fused_ps < materialized_ps);
    }
};

namespace detail::ir {

// Both the vector call and its scalar body carry the original operation.
// Their operands always refer to the same implicit lane.
enum class Op { input, apply, map, at, scalar, add = apply, plus = scalar };
using Id = std::size_t;

struct Node {
    Op op;
    Id left, right{};
    Operation fn = Operation::add;

    constexpr bool binary() const {
        return (op == Op::apply || op == Op::scalar) && fn != Operation::sin;
    }
    constexpr bool operator==(const Node &) const = default;
};

template <std::size_t Capacity> class Graph {
    static_assert(Capacity > 0);
    std::array<Node, Capacity> nodes_{};
    std::array<Id, Capacity> parents_{};
    Id size_{}, classes_{};
    bool failed_{};

    // Index by the first child (or operand slot) with one-based links.
    std::array<Id, Capacity> head_{}, next_{};

    constexpr Node canonical(Node node) const {
        if (node.op != Op::input)
            node.left = find(node.left);
        if (node.binary())
            node.right = find(node.right);
        return node;
    }

    constexpr Id lookup(Node node) const {
        for (Id p = head_[node.left]; p; p = next_[p - 1])
            if (nodes_[p - 1] == node)
                return p - 1;
        return Capacity;
    }

    constexpr void index(Id i) {
        auto &head = head_[nodes_[i].left];
        next_[i] = head;
        head = i + 1;
    }

    constexpr bool merge(Id a, Id b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return false;
        if (a > b)
            std::swap(a, b);
        parents_[b] = a;
        --classes_;
        return true;
    }

    // Unifying scalar bodies may also unify previously distinct parents.
    // Every successful merge strictly decreases the number of classes.
    constexpr void rebuild() {
        bool changed;
        do {
            changed = false;
            head_.fill(0);
            for (Id i = 0; i < size_; ++i) {
                auto &node = nodes_[i];
                node = canonical(node);
                const Id match = lookup(node);
                if (match == Capacity)
                    index(i);
                else
                    changed |= merge(i, match);
            }
        } while (changed);
    }

  public:
    constexpr Id size() const { return size_; }
    constexpr Id classes() const { return classes_; }
    constexpr Id find(Id id) const {
        while (id != parents_[id])
            id = parents_[id];
        return id;
    }

    constexpr Id intern(Node node) {
        if (failed_ || node.left >= (node.op == Op::input ? Capacity : size_) ||
            (node.binary() && node.right >= size_)) {
            failed_ = true;
            return 0;
        }
        node = canonical(node);
        const Id match = lookup(node);
        if (match != Capacity)
            return find(match);
        if (size_ == Capacity) {
            failed_ = true;
            return 0;
        }
        const Id id = size_++;
        nodes_[id] = node;
        parents_[id] = id;
        ++classes_;
        index(id);
        return id;
    }

    constexpr bool saturate() {
        Id pending = 0;
        for (;;) {
            if (failed_)
                return false;
            const Id limit = size_;
            bool changed = false;
            // Apply F(x,...) = map(f(at(x),...)) once per vector call.
            for (Id i = pending; i < limit; ++i) {
                const auto n = nodes_[i];
                if (n.op == Op::apply) {
                    const auto x = intern({Op::at, n.left});
                    const auto y = n.binary() ? intern({Op::at, n.right}) : 0;
                    const auto body = intern({Op::scalar, x, y, n.fn});
                    const auto map = intern({Op::map, body});
                    if (failed_)
                        return false;
                    changed |= merge(i, map);
                }
            }
            pending = limit;

            // at(map(body)) = body. Match through equivalent vectors.
            std::array<Id, Capacity> bodies{};
            for (Id i = 0; i < limit; ++i)
                if (nodes_[i].op == Op::map)
                    bodies[find(i)] = nodes_[i].left + 1;
            for (Id i = 0; i < limit; ++i) {
                const auto n = nodes_[i];
                if (n.op != Op::at)
                    continue;
                if (const Id body = bodies[find(n.left)])
                    changed |= merge(i, body - 1);
            }
            if (!changed && size_ == limit)
                return true;
            rebuild();
        }
    }

    // A map is fully fused only when its body can be built from leaf
    // reads and scalar operations. A read of an intermediate is not a leaf.
    constexpr bool has_scalar_map(Id root) const {
        if (failed_)
            return false;
        std::array<bool, Capacity> scalar{};
        bool changed;
        do {
            changed = false;
            for (Id i = 0; i < size_; ++i) {
                const auto n = nodes_[i];
                auto &ok = scalar[find(i)];
                if (ok)
                    continue;
                if ((n.op == Op::at && nodes_[n.left].op == Op::input) ||
                    (n.op == Op::scalar && scalar[n.left] &&
                     (!n.binary() || scalar[n.right]))) {
                    ok = true;
                    changed = true;
                }
                if (n.op == Op::map && find(i) == find(root) && scalar[n.left])
                    return true;
            }
        } while (changed);
        return false;
    }
};

// Assign one positional slot per leaf, even if references or types repeat.
// Pure sums keep their one-bit tags. Mixed trees use three bits per token
// throughout, including subtrees containing only additions.
template <class E, bool AddOnly, std::size_t N>
constexpr Id lower(Graph<N> &graph, std::uint64_t &key, Id &slot) {
    key <<= AddOnly ? 1 : 3;
    if constexpr (E::operations == 0) {
        return graph.intern({Op::input, slot++});
    } else {
        key |= static_cast<unsigned>(E::op);
        const auto x = lower<decltype(E::left), AddOnly>(graph, key, slot);
        Id y = 0;
        if constexpr (E::op != Operation::sin)
            y = lower<decltype(E::right), AddOnly>(graph, key, slot);
        return graph.intern({Op::apply, x, y, E::op});
    }
}

// Accept only canonical profile keys for complete, multi-operation trees.
// A leaf consumes one pending operand, a unary call replaces it and a
// binary call replaces it with two. No tokens may follow the final leaf.
constexpr bool valid_key(std::uint64_t key) {
    if (key < 32)
        return false;
    const bool mixed = key & 1;
    if (mixed)
        key >>= 1;
    const unsigned width = mixed ? 3 : 1;
    const unsigned mask = (1u << width) - 1;
    unsigned bits = static_cast<unsigned>(std::bit_width(key)) - 1;
    if (bits % width)
        return false;
    unsigned pending = 1, calls = 0;
    bool non_add = false;
    while (bits) {
        if (!pending)
            return false;
        bits -= width;
        const auto tag = (key >> bits) & mask;
        if (!tag) {
            --pending;
        } else {
            if (tag > static_cast<unsigned>(Operation::sin))
                return false;
            const auto fn = static_cast<Operation>(tag);
            ++calls;
            non_add |= fn != Operation::add;
            if (fn != Operation::sin)
                ++pending;
        }
    }
    return !pending && calls > 1 && non_add == mixed;
}

} // namespace detail::ir

template <class Expr>
    requires detail::expression<std::remove_cvref_t<Expr>>
[[nodiscard]] consteval ExpressionIR expression_ir() {
    using E = std::remove_cvref_t<Expr>;
    constexpr auto count = E::operations;
    // Every key starts with a sentinel. Pure sums end in a leaf (0).
    // A second sentinel (1) at the end identifies mixed trees uniquely.
    constexpr auto tokens = count + E::leaves;
    if constexpr (tokens > (E::add_only ? 63u : 20u)) {
        return {0, count};
    } else {
        // Each call adds at most two reads, a scalar body and a map.
        detail::ir::Graph<tokens + 4 * count> graph;
        std::uint64_t key = 1;
        std::size_t slot = 0;
        const auto root = detail::ir::lower<E, E::add_only>(graph, key, slot);
        if constexpr (!E::add_only)
            key = (key << 1) | 1;
        const bool done = graph.saturate();
        return {done ? key : 0, count,
                done,           done && count > 1 && graph.has_scalar_map(root),
                graph.size(),   graph.classes()};
    }
}

} // namespace mdtensor::lazy
