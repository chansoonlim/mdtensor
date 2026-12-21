/**
 * @file
 * @brief Environment and validated, exact-size float32 add measurements.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../base/type/type.hpp"

#ifdef MDTENSOR_USE_OPENMP
#include <omp.h>
#endif

namespace mdtensor::tuning {

enum class Scope : std::uint32_t { api_out = 1, prepared_execute = 2 };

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
    key.add("mdtensor/add/ps/v1");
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

// MDTADD01 fixes the operation, dtype, accuracy, layout and alias contract.
// The wire format is little endian. Kernel IDs are independent of enum
// ordinals and of which optional backends the reader was compiled with.
class Profile {
    using Key = std::pair<Scope, std::size_t>;
    struct Entry {
        Key key;
        core::Backend backend;
    };
    static constexpr std::size_t limit = 65536;
    static constexpr std::size_t overhead = 24 + 4;
    static constexpr std::size_t stride = 16;

    Environment env_{};
    std::vector<Entry> entries_;

    static std::uint32_t crc32(std::span<const unsigned char> data) noexcept {
        std::uint32_t crc = 0xffffffffu;
        for (const auto byte : data) {
            crc ^= byte;
            for (int bit = 0; bit < 8; ++bit)
                crc = (crc >> 1) ^ ((crc & 1) ? 0xedb88320u : 0u);
        }
        return ~crc;
    }

  public:
    [[nodiscard]] static Profile decode(std::span<const unsigned char> bytes,
                                        Environment env) {
        constexpr std::string_view magic = "MDTADD01";
        if (!env.valid() || bytes.size() < overhead ||
            bytes.size() > overhead + limit * stride ||
            !std::equal(magic.begin(), magic.end(), bytes.begin()))
            return {};

        const auto read = [&](std::size_t pos, unsigned width = 4) {
            std::uint64_t value = 0;
            for (unsigned i = 0; i < width; ++i)
                value |= std::uint64_t{bytes[pos + i]} << (8 * i);
            return value;
        };
        const auto count = read(20);
        if (read(8, 8) != env.fingerprint || read(16) != env.workers ||
            count > limit || bytes.size() != overhead + count * stride ||
            read(bytes.size() - 4) != crc32(bytes.first(bytes.size() - 4)))
            return {};

        Profile result;
        result.env_ = env;
        result.entries_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto pos = 24 + i * stride;
            const auto n = read(pos, 8);
            const auto scope = static_cast<Scope>(read(pos + 8));
            constexpr auto max_length =
                std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
            if (!n || n > max_length ||
                (scope != Scope::api_out && scope != Scope::prepared_execute))
                return {};
            const Key key{scope, static_cast<std::size_t>(n)};
            if (i && key <= result.entries_.back().key)
                return {};

            core::Backend backend;
            switch (read(pos + 12)) {
            case 1:
                backend = core::Backend::NATIVE;
                break;
            case 2:
                backend = core::Backend::SIMD;
                break;
#ifdef MDTENSOR_USE_OPENMP
            case 3:
                if (env.workers <= 1 || n < env.workers)
                    return {};
                backend = core::Backend::OPENMP;
                break;
#endif
            default:
                return {};
            }
            result.entries_.push_back({key, backend});
        }
        return result;
    }

    [[nodiscard]] static Profile load(const std::string &path,
                                      Environment env) {
        if (!env.valid())
            return {};
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto length = file.tellg();
        if (length < std::streamoff(overhead) ||
            length > std::streamoff(overhead + limit * stride))
            return {};
        std::vector<unsigned char> data(static_cast<std::size_t>(length));
        file.seekg(0);
        if (!file.read(reinterpret_cast<char *>(data.data()), length) ||
            file.peek() != std::char_traits<char>::eof() || file.bad())
            return {};
        return decode(data, env);
    }

    [[nodiscard]] bool valid() const noexcept { return env_.valid(); }
    [[nodiscard]] Environment environment() const noexcept { return env_; }

    [[nodiscard]] std::optional<core::Backend>
    lookup(std::size_t n, Scope scope) const noexcept {
        const Key key{scope, n};
        const auto it = std::lower_bound(
            entries_.begin(), entries_.end(), key,
            [](const Entry &entry, const Key &k) { return entry.key < k; });
        if (it == entries_.end() || it->key != key)
            return std::nullopt;
        return it->backend;
    }
};

} // namespace mdtensor::tuning
