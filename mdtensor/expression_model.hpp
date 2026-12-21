/**
 * @file
 * @brief Exact, warm, whole-expression costs for contiguous float vectors.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
    std::vector<std::pair<Key, ExpressionCosts>> rows_;

    // A leading sentinel followed by a preorder full binary tree. A leaf
    // consumes a slot, an ordered sum replaces one slot with two.
    static constexpr bool shape(std::uint64_t key) {
        if (key < 32)
            return false;
        unsigned pending = 1;
        for (auto bit = std::bit_floor(key) >> 1; bit; bit >>= 1) {
            if (!pending)
                return false;
            if (bit & key)
                ++pending;
            else
                --pending;
        }
        return !pending;
    }

  public:
    [[nodiscard]] static ExpressionModel
    decode(std::span<const unsigned char> bytes, Environment env) {
        constexpr std::string_view magic = "MDTEXP01";
        if (!env.valid() || bytes.size() < Wire::overhead ||
            bytes.size() > limit ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()) ||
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
            const auto score = Wire::u64(p + 32);
            const auto baseline = Wire::u64(p + 40);
            if (!shape(k.first) || !k.second ||
                k.second > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
                !r || r > 3 || !b || b > 3 || Wire::u32(p + 28) ||
                !score || score >= baseline)
                return {};
            const ExpressionChoice choice{static_cast<ExpressionRoute>(r),
                                          static_cast<Backend>(b),
                                          Wire::u32(p + 24)};
            if (!choice.supported(env.workers))
                return {};
            if (!i || result.rows_.back().first < k)
                result.rows_.emplace_back(k, ExpressionCosts{});
            auto &[last, costs] = result.rows_.back();
            if (last != k || costs.fused_ps)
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
        const Key key{shape_key, n};
        const auto it = std::lower_bound(
            rows_.begin(), rows_.end(), key,
            [](const auto &row, const Key &k) { return row.first < k; });
        return it != rows_.end() && it->first == key ? it->second
                                                     : ExpressionCosts{};
    }
};

} // namespace mdtensor::tuning
