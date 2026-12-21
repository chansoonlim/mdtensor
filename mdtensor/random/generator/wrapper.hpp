/**
 * @file
 * @brief Random number generator engine wrapper for mdtensor.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>

namespace mdtensor::random::generator {

template <typename EngineType = std::mt19937_64> class EngineWrapper {
  public:
    using engine_t = std::remove_cvref_t<EngineType>;
    using base_t = typename engine_t::result_type;

  public:
    constexpr explicit EngineWrapper() : engine_(engine_t{}) {}
    constexpr explicit EngineWrapper(const base_t seed)
        : engine_(engine_t{seed}) {}

  public:
    [[nodiscard]] constexpr auto operator()() { return engine_(); }

  private:
    static constexpr base_t lower = [] {
        if constexpr (std::uniform_random_bit_generator<engine_t>) {
            return engine_t::min();
        } else {
            return base_t{0};
        }
    }();

    static constexpr base_t span = [] {
        if constexpr (std::uniform_random_bit_generator<engine_t>) {
            return static_cast<base_t>(engine_t::max() - lower);
        } else {
            return std::numeric_limits<base_t>::max();
        }
    }();

  public:
    static constexpr std::size_t bits_per_draw = []() -> std::size_t {
        if constexpr (span == std::numeric_limits<base_t>::max()) {
            return std::numeric_limits<base_t>::digits;
        } else {
            return std::bit_width(static_cast<base_t>(span + 1)) - 1;
        }
    }();

    // Reject the tail above the largest complete power-of-two range.
    [[nodiscard]] constexpr base_t draw_bits() {
        constexpr auto limit =
            std::numeric_limits<base_t>::max() >>
            (std::numeric_limits<base_t>::digits - bits_per_draw);

        auto value = static_cast<base_t>((*this)() - lower);

        if constexpr (span > limit) {
            while (value > limit) {
                value = static_cast<base_t>((*this)() - lower);
            }
        }

        return value;
    }

    template <std::integral value_t> [[nodiscard]] constexpr value_t get() {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::same_as<int_t, bool>) {
            return (draw_bits() >> (bits_per_draw - 1)) != 0;

        } else {
            using uint_t = std::make_unsigned_t<int_t>;
            constexpr std::size_t width = std::numeric_limits<uint_t>::digits;

            if constexpr (bits_per_draw >= width) {
                const auto bits = draw_bits() >> (bits_per_draw - width);
                return from_ordered_unsigned<int_t>(static_cast<uint_t>(bits));

            } else {
                uint_t bits = 0;
                for (std::size_t shift = 0; shift < width;
                     shift += bits_per_draw) {
                    bits |= static_cast<uint_t>(draw_bits()) << shift;
                }
                return from_ordered_unsigned<int_t>(bits);
            }
        }
    }

    template <std::unsigned_integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t bound) {
        using uint_t = std::remove_cvref_t<value_t>;

        if (bound == 0) {
            throw std::invalid_argument("Bound must be positive");

        } else if constexpr (std::same_as<uint_t, bool>) {
            return false; // [0, true) contains only false.

        } else {
            const uint_t thold = static_cast<uint_t>(uint_t{0} - bound) % bound;

            while (true) {
                const uint_t value = get<uint_t>();

                if (value >= thold) {
                    return value % bound;
                }
            }
        }
    }

    template <std::integral value_t>
    [[nodiscard]] constexpr value_t get_bounded(const value_t low,
                                                const value_t high) {
        if (low >= high) {
            throw std::invalid_argument("get_bounded requires low < high");
        }
        return get_closed(low, static_cast<value_t>(high - 1));
    }

    // A closed interval also represents [low, max()+1) without narrowing
    // the exclusive upper bound or needing an integer wider than uint64_t.
    template <std::integral T>
    [[nodiscard]] constexpr T get_closed(T low, T high) {
        if (low > high) {
            throw std::invalid_argument("get_closed requires low <= high");
        }
        if constexpr (std::same_as<T, bool>) {
            return low == high ? low : get<bool>();
        } else {
            using U = std::make_unsigned_t<T>;
            const U first = to_ordered_unsigned(low);
            const U last = to_ordered_unsigned(high);
            const U count = static_cast<U>(last - first + U{1});
            if (count == 0) {
                return get<T>(); // Width is exactly 2^digits.
            }
            return from_ordered_unsigned<T>(
                static_cast<U>(first + get_bounded<U>(count)));
        }
    }

  private:
    template <std::integral value_t>
    [[nodiscard]] static constexpr std::make_unsigned_t<value_t>
    to_ordered_unsigned(const value_t value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < sint_t{0}) {
                return static_cast<uint_t>(
                    value - std::numeric_limits<sint_t>::lowest());
            }

            return static_cast<uint_t>(begin + static_cast<uint_t>(value));
        }
    }

    template <std::integral value_t>
    [[nodiscard]] static constexpr auto
    from_ordered_unsigned(const std::make_unsigned_t<value_t> value) {
        using int_t = std::remove_cvref_t<value_t>;

        if constexpr (std::is_unsigned_v<int_t>) {
            return value;

        } else {
            using sint_t = int_t;
            using uint_t = std::make_unsigned_t<sint_t>;

            constexpr uint_t begin =
                static_cast<uint_t>(std::numeric_limits<sint_t>::max()) +
                uint_t{1};

            if (value < begin) {
                return static_cast<sint_t>(
                    std::numeric_limits<sint_t>::lowest() +
                    static_cast<sint_t>(value));

            } else {
                return static_cast<sint_t>(value - begin);
            }
        }
    }

  private:
    engine_t engine_;
};

} // namespace mdtensor::random::generator
