/**
 * @file
 * @brief Exact costs for audited, unfused dynamic add workloads.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "add_schedule.hpp"

namespace mdtensor::tuning {

enum class AddRoute { automatic, direct, prepared };

// Zero means the scope was unavailable. A finite key describes the entire
// group, with one preparation. A steady key describes one warm invocation.
struct AddCosts {
    std::uint64_t direct_ps{}, prepared_ps{};

    [[nodiscard]] constexpr AddRoute route() const noexcept {
        if (prepared_ps && (!direct_ps || prepared_ps < direct_ps))
            return AddRoute::prepared;
        return direct_ps ? AddRoute::direct : AddRoute::automatic;
    }
};

// An immutable schedule can be shared by several independently bound plans.
class AddPlanner {
    using Key = std::pair<AddWorkload, std::size_t>;
    struct Data {
        AddSchedule schedule;
        std::vector<std::pair<Key, AddCosts>> costs;
    };
    std::shared_ptr<const Data> data_;
    static constexpr std::size_t max_bytes = 32 * 1024 * 1024;

  public:
    // MDTPLN01 embeds the exact schedule. Costs may choose a scope but
    // can neither supply a backend nor authorize an unapproved entry.
    [[nodiscard]] static AddPlanner
    decode(std::span<const unsigned char> bytes, Environment env) {
        using Wire = detail::AddWire;
        constexpr std::string_view magic = "MDTPLN01";
        if (!env.valid() || bytes.size() < 20 || bytes.size() > max_bytes ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()) ||
            Wire::u32(bytes.last(4).data()) !=
                Wire::crc32(bytes.first(bytes.size() - 4)))
            return {};
        const auto length = Wire::u32(bytes.data() + 8);
        const auto count = Wire::u32(bytes.data() + 12);
        if (length > bytes.size() - 20 ||
            bytes.size() - 20 - length != std::uint64_t{count} * 32)
            return {};
        auto data = std::make_shared<Data>();
        data->schedule = AddSchedule::decode(bytes.subspan(16, length), env);
        if (!data->schedule.valid())
            return {};
        data->costs.reserve(count);
        auto p = bytes.data() + 16 + length;
        for (std::uint32_t i = 0; i < count; ++i, p += 32) {
            const auto idle = Wire::u32(p), calls = Wire::u32(p + 4);
            const auto group = idle ? AddWorkload::after_idle(idle, calls)
                               : calls ? AddWorkload::first(calls)
                                       : AddWorkload::steady();
            const auto n = Wire::u64(p + 8);
            const AddCosts costs{Wire::u64(p + 16), Wire::u64(p + 24)};
            if (!group.valid() || !n || !std::in_range<std::size_t>(n) ||
                costs.route() == AddRoute::automatic)
                return {};
            const Key key{group, static_cast<std::size_t>(n)};
            const auto &profile = data->schedule.select(group).profile_;
            if ((i && key <= data->costs.back().first) ||
                (costs.direct_ps &&
                 !profile.lookup(key.second, Scope::api_out)) ||
                (costs.prepared_ps &&
                 !profile.lookup(key.second, Scope::prepared_execute)))
                return {};
            data->costs.emplace_back(key, costs);
        }
        AddPlanner result;
        result.data_ = std::move(data);
        return result;
    }

    [[nodiscard]] static AddPlanner load(const std::string &path,
                                         Environment env) {
        if (!env.valid())
            return {};
        return decode(detail::read_profile(path, max_bytes), env);
    }

    // Select the calibrated process configuration once, at initialization.
    // The embedded environment key is still checked even on a path match.
    [[nodiscard]] static AddPlanner load_for_team(const std::string &root,
                                                  Environment env) {
        if (!env.valid())
            return {};
        return load(root + "/threads-" + std::to_string(env.workers) +
                        "/bursts/plan.bin",
                    env);
    }

    [[nodiscard]] bool valid() const noexcept { return bool(data_); }

    [[nodiscard]] const AddSchedule &schedule() const & noexcept {
        static const AddSchedule empty;
        return data_ ? data_->schedule : empty;
    }
    const AddSchedule &schedule() const && = delete;

    [[nodiscard]] std::shared_ptr<const Context>
    bind(AddWorkload group) const noexcept {
        if (!data_)
            return {};
        return {data_, &data_->schedule.select(group)};
    }

    [[nodiscard]] AddCosts costs(AddWorkload group,
                                 std::size_t n) const noexcept {
        if (!data_)
            return {};
        const Key key{group, n};
        const auto &table = data_->costs;
        const auto it = std::lower_bound(
            table.begin(), table.end(), key,
            [](const auto &row, const Key &k) { return row.first < k; });
        return it != table.end() && it->first == key ? it->second : AddCosts{};
    }
};

} // namespace mdtensor::tuning
