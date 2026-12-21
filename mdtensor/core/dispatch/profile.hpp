/**
 * @file
 * @brief Environment and validated float32 add measurements.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "../base/type/type.hpp"

#ifdef MDTENSOR_USE_OPENMP
#include <omp.h>
#endif

namespace mdtensor::tuning {

enum class Scope : std::uint32_t {
    api_out = 1,
    prepared_execute = 2,
    static_add = 3
};

struct Environment {
    std::uint64_t fingerprint{};
    std::uint32_t workers{};
    // Captured during the probe, before loading or constructing a context.
    // An explicitly supplied key can omit it and bind at initialization.
    std::optional<std::uint64_t> caller_fp{};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return fingerprint != 0 && workers != 0;
    }

    constexpr bool operator==(const Environment &) const = default;
};

namespace detail {

// Ignore volatile exception flags. A change to the control bits can select
// a different arithmetic loop, even with the same compiler and CPU.
#if defined(__SSE__) && (defined(__i386__) || defined(__x86_64__)) &&          \
    (defined(__GNUC__) || defined(__clang__))
inline constexpr bool has_fp_mode = true;
[[nodiscard]] inline std::uint64_t fp_mode() noexcept {
    return __builtin_ia32_stmxcsr() & 0xffc0u;
}
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
inline constexpr bool has_fp_mode = true;
[[nodiscard]] inline std::uint64_t fp_mode() noexcept {
    std::uint64_t mode;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(mode));
    return mode;
}
#else
inline constexpr bool has_fp_mode = false;
[[nodiscard]] inline std::uint64_t fp_mode() noexcept { return 0; }
#endif

// A compatibility key. Include field boundaries and skip volatile readings
// such as CPU frequency, load, current processor and FP exception flags.
struct Fingerprint {
    std::uint64_t value = 14695981039346656037ull;

    void add(std::string_view field) noexcept {
        for (unsigned char c : field)
            value = (value ^ c) * 1099511628211ull;
        value *= 1099511628211ull;
    }
};

#if defined(__linux__) && defined(__VERSION__)
// Keep the model, ISA and topology for every processor (including mixed
// cores). Other platforms can still use the default, untuned dispatch.
inline bool add_cpu(Fingerprint &key) {
    std::ifstream cpu("/proc/cpuinfo");
    bool model = false, features = false;
    for (std::string line; std::getline(cpu, line);) {
        const auto name =
            std::string_view(line).substr(0, line.find_first_of("\t:"));
        const auto id = name == "model name" || name == "CPU part";
        const auto isa = name == "flags" || name == "Features";
        model |= id;
        features |= isa;
        if (id || isa || name == "processor" || name == "microcode" ||
            name == "cache size" || name == "physical id" ||
            name == "core id" || name == "CPU implementer" ||
            name == "CPU revision")
            key.add(line);
    }
    std::ifstream release("/proc/sys/kernel/osrelease");
    std::string version;
    if (!cpu.eof() || cpu.bad() || !model || !features ||
        !std::getline(release, version) || version.empty())
        return false;
    key.add(version);
    return true;
}

inline std::uint64_t worker_key() noexcept {
    try {
        std::ifstream status("/proc/thread-self/status");
        for (std::string line; std::getline(status, line);) {
            if (!line.starts_with("Cpus_allowed_list:"))
                continue;
            Fingerprint key;
            key.add(line);
            key.add(std::to_string(fp_mode()));
            return key.value;
        }
    } catch (...) {
        // No exceptions may escape an OpenMP team.
    }
    return 0;
}
#endif

} // namespace detail

// Initialization only. Supply a common kernel revision and the *effective*
// build flags (e.g. -march and FP contraction) from the build system.
// This explicitly warms the team and records the binding of each worker.
[[nodiscard]] inline Environment probe_environment(std::string_view build_id) {
#if defined(__linux__) && defined(__VERSION__)
    if (!detail::has_fp_mode || build_id.empty() || build_id == "unknown" ||
        build_id.find_first_not_of(" \t\r\n") == std::string_view::npos)
        return {};
    detail::Fingerprint key;
    key.add("mdtensor/add/ps/v4");
    key.add(build_id);
    key.add(__VERSION__);
    key.add(std::to_string(__cplusplus));
#ifdef __FAST_MATH__
    key.add("fast-math");
#endif
#ifdef __ASSOCIATIVE_MATH__
    key.add("associative-math");
#endif
#ifdef __AVX512F__
    key.add("avx512f");
#elif defined(__AVX2__)
    key.add("avx2");
#elif defined(__AVX__)
    key.add("avx");
#elif defined(__SSE2__)
    key.add("sse2");
#elif defined(__ARM_NEON)
    key.add("neon");
#endif
#ifdef MDTENSOR_USE_OPENMP
    const auto count = omp_get_max_threads();
    if (omp_get_level() != 0 || omp_get_dynamic() || count < 1 ||
        count > omp_get_thread_limit())
        return {};
#endif
    if (!detail::add_cpu(key))
        return {};
#ifdef MDTENSOR_USE_OPENMP
    key.add(std::to_string(_OPENMP));
    key.add(std::to_string(omp_get_thread_limit()));
    key.add(std::to_string(omp_get_proc_bind()));
    for (const auto *name : {"OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES",
                             "OMP_WAIT_POLICY", "GOMP_SPINCOUNT",
                             "GOMP_CPU_AFFINITY", "KMP_BLOCKTIME",
                             "KMP_AFFINITY", "KMP_HW_SUBSET"}) {
        key.add(name);
        if (const auto *value = std::getenv(name))
            key.add(value);
    }
    std::vector<std::uint64_t> workers(count);
#pragma omp parallel shared(workers)
    {
        if (omp_get_num_threads() == count)
            workers[omp_get_thread_num()] = detail::worker_key();
    }
    for (const auto worker : workers) {
        if (!worker)
            return {};
        key.add(std::to_string(worker));
    }
    return {key.value, static_cast<std::uint32_t>(count), detail::fp_mode()};
#else
    const auto worker = detail::worker_key();
    if (!worker)
        return {};
    key.add(std::to_string(worker));
    return {key.value, 1, detail::fp_mode()};
#endif
#else
    (void)build_id;
    return {};
#endif
}

namespace detail {

// Both readers validate the complete little-endian table before exposing any
// choices. MDTADD01 records are singletons. MDTADD02 stores inclusive ranges
// and allows a third, exact-only scope for compile-time specializations.
class AddWire {
    std::span<const unsigned char> bytes_;
    std::size_t stride_{};

  public:
    static constexpr std::uint32_t u32(const unsigned char *p) noexcept {
        return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8) |
               (std::uint32_t{p[2]} << 16) | (std::uint32_t{p[3]} << 24);
    }

    static constexpr std::uint64_t u64(const unsigned char *p) noexcept {
        return u32(p) | (std::uint64_t{u32(p + 4)} << 32);
    }

    static constexpr auto crc_table = [] {
        std::array<std::uint32_t, 256> table{};
        for (std::uint32_t i = 0; i < table.size(); ++i) {
            auto c = i;
            for (int bit = 0; bit < 8; ++bit)
                c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
            table[i] = c;
        }
        return table;
    }();

    static constexpr std::uint32_t
    crc32(std::span<const unsigned char> data) noexcept {
        std::uint32_t crc = 0xffffffffu;
        for (const auto byte : data)
            crc = (crc >> 8) ^ crc_table[(crc ^ byte) & 255u];
        return ~crc;
    }

  private:
    // Wire IDs are independent of the backend enum and build options.
    static constexpr core::Backend backend(std::uint32_t id) noexcept {
        switch (id) {
        case 1:
            return core::Backend::NATIVE;
        case 2:
            return core::Backend::SIMD;
#ifdef MDTENSOR_USE_OPENMP
        case 3:
            return core::Backend::OPENMP;
#endif
        default:
            return core::Backend::AUTO;
        }
    }

  public:
    static constexpr std::size_t limit = 65536;
    static constexpr std::size_t overhead = 24 + 4;
    static constexpr std::size_t max_bytes = overhead + limit * 24;
    struct Record {
        std::uint64_t first, last;
        std::uint32_t scope;
        core::Backend backend;
    };

    Environment env{};
    // Prefix sums. Scope s occupies records [offsets[s-1], offsets[s]).
    std::array<std::size_t, 4> offsets{};

    [[nodiscard]] constexpr Record record(std::size_t index) const noexcept {
        const auto *p = bytes_.data() + 24 + index * stride_;
        const auto first = u64(p);
        return {first, stride_ == 16 ? first : u64(p + 8),
                u32(p + stride_ - 8), backend(u32(p + stride_ - 4))};
    }

    explicit constexpr AddWire(std::span<const unsigned char> bytes) noexcept
        : bytes_(bytes) {
        constexpr std::string_view magic = "MDTADD0";
        if (bytes.size() < overhead || bytes.size() > max_bytes ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()) ||
            (bytes[7] != '1' && bytes[7] != '2'))
            return;
        const bool legacy = bytes[7] == '1';
        stride_ = legacy ? 16 : 24;
        const Environment machine{u64(bytes.data() + 8),
                                  u32(bytes.data() + 16)};
        const auto count = u32(bytes.data() + 20);
        if (!machine.valid() || count > limit ||
            bytes.size() != overhead + count * stride_ ||
            u32(bytes.data() + bytes.size() - 4) !=
                crc32(bytes.first(bytes.size() - 4)))
            return;

        constexpr auto max_length =
            std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
        // Keep ranges within one AUTO regime of the contiguous add kernel.
        const auto parallel = std::max<std::uint64_t>(
            131072, std::uint64_t{machine.workers} * 32768);
        Record prev{};
        for (std::size_t i = 0; i < count; ++i) {
            const auto r = record(i);
            if (!r.first || r.first > r.last || r.last > max_length ||
                !r.scope || r.scope > (legacy ? 2u : 3u) ||
                r.scope < prev.scope ||
                (r.scope == prev.scope && r.first <= prev.last) ||
                r.backend == core::Backend::AUTO)
                return;
            if (r.scope == 3 && r.first != r.last)
                return;
            if ((r.first < 32 && r.last >= 32) ||
                (machine.workers > 1 && r.first < parallel &&
                 r.last >= parallel))
                return;
#ifdef MDTENSOR_USE_OPENMP
            if (r.backend == core::Backend::OPENMP &&
                (machine.workers <= 1 || r.first < machine.workers))
                return;
#endif
            ++offsets[r.scope];
            prev = r;
        }
        for (std::size_t i = 1; i < offsets.size(); ++i)
            offsets[i] += offsets[i - 1];
        env = machine;
    }
};

[[nodiscard]] inline std::vector<unsigned char>
read_profile(const std::string &path, std::size_t max_bytes) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length < std::streamoff(AddWire::overhead) ||
        length > std::streamoff(max_bytes))
        return {};
    std::vector<unsigned char> data(static_cast<std::size_t>(length));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(data.data()), length) ||
        file.peek() != std::char_traits<char>::eof() || file.bad())
        return {};
    return data;
}

// Validate once per embedded byte array, independently of the queried size.
template <auto &Bytes> inline constexpr AddWire embedded_profile{Bytes};

} // namespace detail

template <auto &Bytes>
[[nodiscard]] consteval Environment profile_environment() noexcept {
    return detail::embedded_profile<Bytes>.env;
}

template <auto &Bytes, std::size_t N>
[[nodiscard]] consteval core::Backend static_backend() noexcept {
    constexpr const auto &wire = detail::embedded_profile<Bytes>;
    if (!wire.env.valid())
        return core::Backend::AUTO;
    auto lo = wire.offsets[2];
    auto hi = wire.offsets[3];
    while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        const auto r = wire.record(mid);
        if (r.first == N)
            return r.backend;
        if (r.first < N)
            lo = mid + 1;
        else
            hi = mid;
    }
    return core::Backend::AUTO;
}

class Profile {
    struct Entry {
        std::size_t first, last;
        core::Backend backend;
    };

    Environment env_{};
    std::array<std::vector<Entry>, 3> entries_{};

    friend class AddSchedule;

    [[nodiscard]] static Profile from_wire(const detail::AddWire &wire,
                                           Environment env) {
        if (!env.valid() || wire.env.fingerprint != env.fingerprint ||
            wire.env.workers != env.workers)
            return {};
        Profile result;
        result.env_ = env;
        for (std::size_t i = 0; i < result.entries_.size(); ++i) {
            auto &table = result.entries_[i];
            const auto begin = wire.offsets[i], end = wire.offsets[i + 1];
            table.reserve(end - begin);
            for (auto j = begin; j < end; ++j) {
                const auto r = wire.record(j);
                table.push_back({static_cast<std::size_t>(r.first),
                                 static_cast<std::size_t>(r.last), r.backend});
            }
        }
        return result;
    }

  public:
    [[nodiscard]] static Profile decode(std::span<const unsigned char> bytes,
                                        Environment env) {
        if (!env.valid())
            return {};
        return from_wire(detail::AddWire{bytes}, env);
    }

    [[nodiscard]] static Profile load(const std::string &path,
                                      Environment env) {
        if (!env.valid())
            return {};
        return decode(detail::read_profile(path, detail::AddWire::max_bytes),
                      env);
    }

    [[nodiscard]] bool valid() const noexcept { return env_.valid(); }
    [[nodiscard]] Environment environment() const noexcept { return env_; }

    [[nodiscard]] std::optional<core::Backend>
    lookup(std::size_t n, Scope scope) const noexcept {
        const auto index = static_cast<std::uint32_t>(scope) - 1u;
        if (index >= entries_.size())
            return std::nullopt;
        const auto &table = entries_[index];
        if (table.empty() || n < table.front().first || n > table.back().last)
            return std::nullopt;
        if (n <= table.front().last)
            return table.front().backend;
        if (n >= table.back().first)
            return table.back().backend;
        const auto it = std::lower_bound(
            table.begin() + 1, table.end() - 1, n,
            [](const Entry &entry, std::size_t k) { return entry.last < k; });
        // The last entry is a sentinel when n falls into a gap.
        if (it->first > n)
            return std::nullopt;
        return it->backend;
    }
};

} // namespace mdtensor::tuning
