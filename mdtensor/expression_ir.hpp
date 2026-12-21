/**
 * @file
 * @brief Compile-time equality saturation for ordered vector additions.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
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

    [[nodiscard]] constexpr bool
    prefer_fused(std::uint64_t materialized_ps, std::uint64_t fused_ps) const {
        return fusable && fused_ps &&
               (!materialized_ps || fused_ps < materialized_ps);
    }
};

namespace detail::ir {

// Vector nodes are input(slot), add(x,y) and map(body). The scalar nodes
// at(vector) and plus(x,y) refer to the same implicit lane throughout.
enum class Op { input, add, map, at, plus };
using Id = std::size_t;

struct Node {
    Op op;
    Id left, right{};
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
        if (node.op == Op::add || node.op == Op::plus)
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
            ((node.op == Op::add || node.op == Op::plus) &&
             node.right >= size_)) {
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
            // Each vector addition matches this unconditional rule once.
            // add(x,y) = map(plus(at(x),at(y))). Keep operand order.
            for (Id i = pending; i < limit; ++i) {
                const auto n = nodes_[i];
                if (n.op == Op::add) {
                    const auto x = intern({Op::at, n.left});
                    const auto y = intern({Op::at, n.right});
                    const auto body = intern({Op::plus, x, y});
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
    // reads and scalar additions. A read of an intermediate is not a leaf.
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
                    (n.op == Op::plus && scalar[n.left] && scalar[n.right])) {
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
// The sentinel and ordered preorder tags uniquely encode the binary tree.
template <class E, std::size_t N>
constexpr Id lower(Graph<N> &graph, std::uint64_t &key, Id &slot) {
    key <<= 1;
    if constexpr (E::operations == 0) {
        return graph.intern({Op::input, slot++});
    } else {
        key |= 1;
        const auto x = lower<decltype(E::left)>(graph, key, slot);
        const auto y = lower<decltype(E::right)>(graph, key, slot);
        return graph.intern({Op::add, x, y});
    }
}

template <class E> inline constexpr bool supported = false;
template <class L, class R> inline constexpr bool supported<Sum<L, R>> = true;

} // namespace detail::ir

template <class Expr>
    requires detail::ir::supported<std::remove_cvref_t<Expr>>
[[nodiscard]] consteval ExpressionIR expression_ir() {
    using E = std::remove_cvref_t<Expr>;
    constexpr auto count = E::operations;
    if constexpr (count > 31) {
        return {0, count};
    } else {
        // A tree has 2n+1 syntax nodes and each add introduces at most four
        // nodes. 2n+2 bits including the sentinel must fit in a uint64_t.
        detail::ir::Graph<6 * count + 1> graph;
        std::uint64_t key = 1;
        std::size_t slot = 0;
        const auto root = detail::ir::lower<E>(graph, key, slot);
        const bool done = graph.saturate();
        return {done ? key : 0, count, done,
                done && count > 1 && graph.has_scalar_map(root),
                graph.size(), graph.classes()};
    }
}

} // namespace mdtensor::lazy
