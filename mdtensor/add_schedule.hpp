/**
 * @file
 * @brief Select a calibrated add context once per workload.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tuning.hpp"

namespace mdtensor::tuning {
namespace detail {
template <class T>
concept workload_integer = std::integral<T> && !core::bool_c<T>;
} // namespace detail

// The caller supplies the expected burst length and gap. Only steady() can
// use the sustained-throughput profile. Invalid hints never alias that key.
class AddWorkload {
    std::uint32_t idle_us_, calls_;

    constexpr AddWorkload(std::uint32_t us, std::uint32_t calls) noexcept
        : idle_us_(us), calls_(calls) {}

  public:
    [[nodiscard]] static constexpr AddWorkload steady() noexcept {
        return {0, 0};
    }

    template <detail::workload_integer Count = int>
    [[nodiscard]] static constexpr AddWorkload first(Count calls = 1) noexcept {
        if (calls <= 0 || calls > 1024)
            return {1, 0};
        return {0, static_cast<std::uint32_t>(calls)};
    }

    template <detail::workload_integer Gap,
              detail::workload_integer Count = int>
    [[nodiscard]] static constexpr AddWorkload
    after_idle(Gap idle_us, Count calls = 1) noexcept {
        const auto burst = first(calls);
        if (idle_us <= 0 || idle_us > 1'000'000 || !burst.valid())
            return {1, 0};
        return {static_cast<std::uint32_t>(idle_us), burst.calls_};
    }

    [[nodiscard]] constexpr bool valid() const noexcept {
        return calls_ != 0 || idle_us_ == 0;
    }

    // Convert the caller's expression count to unfused kernel invocations.
    // An invalid or overflowing key must never turn into steady().
    [[nodiscard]] constexpr AddWorkload
    kernels(std::size_t per_expression) const noexcept {
        if (!valid() || !per_expression ||
            (calls_ && per_expression > 1024 / calls_))
            return {1, 0};
        return {idle_us_, static_cast<std::uint32_t>(calls_ * per_expression)};
    }

    constexpr auto operator<=>(const AddWorkload &) const = default;
};

class AddSchedule {
    struct Entry {
        AddWorkload key;
        Context context;
    };

    static constexpr std::size_t max_bytes = 16 * 1024 * 1024;
    std::vector<Entry> entries_;
    Context fallback_{{}, {}};

    [[nodiscard]] const Context *find(AddWorkload key) const noexcept {
        const auto it = std::lower_bound(
            entries_.begin(), entries_.end(), key,
            [](const Entry &e, AddWorkload k) { return e.key < k; });
        return it != entries_.end() && it->key == key ? &it->context : nullptr;
    }

  public:
    // MDTSEQ01 wraps complete dynamic MDTADD02 tables. Check the outer key,
    // ordering and CRC as well as every inner table before exposing any hit.
    [[nodiscard]] static AddSchedule
    decode(std::span<const unsigned char> bytes, Environment env) {
        using Wire = detail::AddWire;
        constexpr std::string_view magic = "MDTSEQ01";
        if (!env.valid() || bytes.size() < 28 || bytes.size() > max_bytes ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()) ||
            Wire::u64(bytes.data() + 8) != env.fingerprint ||
            Wire::u32(bytes.data() + 16) != env.workers ||
            Wire::u32(bytes.last(4).data()) !=
                Wire::crc32(bytes.first(bytes.size() - 4)))
            return {};
        const auto count = Wire::u32(bytes.data() + 20);
        if (!count || count > 128)
            return {};
        auto remaining = bytes.subspan(24, bytes.size() - 28);
        AddSchedule schedule;
        schedule.entries_.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            if (remaining.size() < 12)
                return {};
            const auto calls = Wire::u32(remaining.data());
            const auto idle = Wire::u32(remaining.data() + 4);
            const auto length = Wire::u32(remaining.data() + 8);
            remaining = remaining.subspan(12);
            const auto key = idle ? AddWorkload::after_idle(idle, calls)
                             : calls ? AddWorkload::first(calls)
                                     : AddWorkload::steady();
            if (!key.valid() || (i && key <= schedule.entries_.back().key) ||
                length < Wire::overhead || length > remaining.size() ||
                remaining[7] != '2')
                return {};

            const Wire wire{remaining.first(length)};
            auto profile = Profile::from_wire(wire, env);
            if (!profile.valid() || wire.offsets[3] != wire.offsets[2])
                return {};
            if (calls) {
                for (std::size_t j = 0; j < wire.offsets[2]; ++j) {
                    const auto r = wire.record(j);
                    if (r.first != r.last)
                        return {};
                }
            }
            schedule.entries_.push_back({key, Context{std::move(profile), env}});
            remaining = remaining.subspan(length);
        }
        if (!remaining.empty())
            return {};
        return schedule;
    }

    [[nodiscard]] static AddSchedule load(const std::string &path,
                                          Environment env) {
        if (!env.valid())
            return {};
        return decode(detail::read_profile(path, max_bytes), env);
    }

    [[nodiscard]] bool valid() const noexcept { return !entries_.empty(); }
    [[nodiscard]] bool contains(AddWorkload key) const noexcept {
        return find(key) != nullptr;
    }

    // Select outside the loop. Unknown states retain default AUTO. Keep
    // the schedule alive for the lifetime of the borrowed context.
    [[nodiscard]] const Context &select(AddWorkload key) const & noexcept {
        if (const auto *selected = find(key))
            return *selected;
        return fallback_;
    }
    const Context &select(AddWorkload) const && = delete;
};

} // namespace mdtensor::tuning
