/**
 * @file
 * @brief Audited whole-expression decisions for contiguous float vectors.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "expression_ir.hpp"
#include "tuning.hpp"

namespace mdtensor::tuning {

enum class ExpressionRoute { automatic, direct, prepared, fused };

struct ExpressionChoice {
    ExpressionRoute route = ExpressionRoute::automatic;
    Backend backend = Backend::AUTO;
    unsigned workers = 0;

    constexpr bool operator==(const ExpressionChoice &) const = default;

    [[nodiscard]] constexpr bool supported(unsigned cap) const noexcept {
        if (!cap || (route != ExpressionRoute::direct &&
                     route != ExpressionRoute::prepared &&
                     route != ExpressionRoute::fused))
            return false;
#ifdef MDTENSOR_USE_OPENMP
        if (backend == Backend::OPENMP)
            return workers >= 2 && workers <= cap;
#endif
        return (backend == Backend::SIMD || backend == Backend::NATIVE) &&
               workers == 1;
    }
};

// At most one validated choice per lowering. Scores include the measured
// uncertainty penalty. A missing lowering has zero cost and cannot compete.
struct ExpressionCosts {
    ExpressionChoice materialized{}, fused{};
    std::uint64_t materialized_ps{}, fused_ps{};
};

class ExpressionModel {
    static_assert(static_cast<unsigned>(Backend::NATIVE) == 1 &&
                  static_cast<unsigned>(Backend::SIMD) == 2);
#ifdef MDTENSOR_USE_OPENMP
    static_assert(static_cast<unsigned>(Backend::OPENMP) == 3);
#endif
    using Key = std::pair<std::uint64_t, std::uint64_t>;
    using Wire = detail::AddWire;
    static constexpr std::size_t stride = 48;
    static constexpr auto limit = Wire::overhead + Wire::limit * stride;
    Environment env_{};
    struct Row {
        Key key;
        ExpressionCosts costs;
        // Last interior length before the next measured anchor, or zero.
        std::uint32_t through;

        ExpressionChoice best() const noexcept {
            return costs.fused_ps && (!costs.materialized_ps ||
                                      costs.fused_ps < costs.materialized_ps)
                       ? costs.fused
                       : costs.materialized;
        }
    };
    std::vector<Row> rows_;

    // The ordered key was validated during decoding. Legacy trees contain
    // only additions. Mixed keys store a trailing marker and 3-bit opcodes.
    static bool crosses_auto(std::uint64_t key, std::uint64_t left,
                             std::uint64_t right, std::uint32_t workers) {
        const bool arithmetic =
            core::detail::arithmetic_threshold.crosses(left, right, workers);
        if (!(key & 1))
            return arithmetic;
        const bool sine =
            core::detail::sine_threshold.crosses(left, right, workers);
        for (key >>= 1; key > 1; key >>= 3) {
            const auto op = key & 7;
            if (op && (op == static_cast<unsigned>(lazy::detail::Operation::sin)
                           ? sine
                           : arithmetic))
                return true;
        }
        return false;
    }

    const Row *lookup(std::uint64_t shape, std::size_t n) const noexcept {
        const Key key{shape, n};
        const auto it = std::upper_bound(
            rows_.begin(), rows_.end(), key,
            [](const Key &k, const Row &row) { return k < row.key; });
        if (it == rows_.begin())
            return nullptr;
        const auto &row = *(it - 1);
        return row.key == key || (row.key.first == shape && n <= row.through)
                   ? &row
                   : nullptr;
    }

  public:
    [[nodiscard]] static ExpressionModel
    decode(std::span<const unsigned char> bytes, Environment env) {
        constexpr std::string_view magic = "MDTEXP0";
        if (!env.valid() || bytes.size() < Wire::overhead ||
            bytes.size() > limit ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()) ||
            (bytes[7] != '1' && bytes[7] != '2') ||
            Wire::u64(bytes.data() + 8) != env.fingerprint ||
            Wire::u32(bytes.data() + 16) != env.workers ||
            Wire::crc32(bytes.first(bytes.size() - 4)) !=
                Wire::u32(bytes.last(4).data()))
            return {};
        const auto count = Wire::u32(bytes.data() + 20);
        if (count > Wire::limit ||
            bytes.size() != Wire::overhead + count * stride)
            return {};
        ExpressionModel result;
        result.rows_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto *p = bytes.data() + 24 + i * stride;
            const Key k{Wire::u64(p), Wire::u64(p + 8)};
            const auto r = Wire::u32(p + 16);
            const auto b = Wire::u32(p + 20);
            const auto through = Wire::u32(p + 28);
            const auto score = Wire::u64(p + 32);
            const auto baseline = Wire::u64(p + 40);
            if (!lazy::detail::ir::valid_key(k.first) || !k.second ||
                k.second >
                    std::numeric_limits<std::size_t>::max() / sizeof(float) ||
                !r || r > 3 || !b || b > 3 || (bytes[7] == '1' && through) ||
                !score || score >= baseline)
                return {};
            const ExpressionChoice choice{static_cast<ExpressionRoute>(r),
                                          static_cast<Backend>(b),
                                          Wire::u32(p + 24)};
            if (!choice.supported(env.workers))
                return {};
            if (!i || result.rows_.back().key < k)
                result.rows_.push_back({k, {}, through});
            auto &[last, costs, bound] = result.rows_.back();
            if (last != k || costs.fused_ps || through != bound)
                return {};
            if (choice.route == ExpressionRoute::fused) {
                costs.fused = choice;
                costs.fused_ps = score;
            } else {
                if (costs.materialized_ps)
                    return {};
                costs.materialized = choice;
                costs.materialized_ps = score;
            }
        }
        // A gap always ends immediately before the next exact hit. Both
        // anchors must choose the same route, backend and worker count.
        for (std::size_t i = 0; i < result.rows_.size(); ++i) {
            const auto &a = result.rows_[i];
            if (!a.through)
                continue;
            if (i + 1 == result.rows_.size())
                return {};
            const auto &b = result.rows_[i + 1];
            const auto left = a.key.second, right = b.key.second;
            if (a.key.first != b.key.first || left < 1024 ||
                left >= a.through || right != std::uint64_t{a.through} + 1 ||
                right > 2 * left ||
                crosses_auto(a.key.first, left, right, env.workers) ||
                a.best() != b.best())
                return {};
        }
        result.env_ = env;
        if (!env.caller_fp)
            result.env_.caller_fp = detail::fp_mode();
        return result;
    }

    [[nodiscard]] static ExpressionModel load(const std::string &path,
                                              Environment env) {
        if (!env.valid())
            return {};
        return decode(detail::read_profile(path, limit), env);
    }

    [[nodiscard]] bool valid() const noexcept { return env_.valid(); }
    [[nodiscard]] Environment environment() const noexcept { return env_; }

    [[nodiscard]] ExpressionCosts costs(std::uint64_t shape_key,
                                        std::size_t n) const noexcept {
        const auto *row = lookup(shape_key, n);
        return row && row->key.second == n ? row->costs : ExpressionCosts{};
    }

    // A probed interval authorizes its common winner only. Do not expose
    // an anchor's timings as measured costs for an unmeasured length.
    [[nodiscard]] ExpressionChoice select(const lazy::ExpressionIR &ir,
                                          std::size_t n) const noexcept {
        const auto *row = lookup(ir.key, n);
        if (!row)
            return {};
        const auto &costs = row->costs;
        if (row->key.second != n) {
            const auto choice = row->best();
            if (choice.route == ExpressionRoute::fused && !ir.fusable)
                return {};
            return choice;
        }
        return ir.prefer_fused(costs.materialized_ps, costs.fused_ps)
                   ? costs.fused
                   : costs.materialized;
    }
};

} // namespace mdtensor::tuning
