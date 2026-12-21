/**
 * @file
 * @brief Exact fallback for coupled binary32 and binary64 equations after the LU rank check.
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace mdtensor::linalg::detail {

// Powers of two turn each floating row [A | b] into integers. Reconstruct
// det(A) and det(A)*x together by modular elimination, with enough primes
// to determine the signed integers uniquely. This preserves differences
// smaller than any working floating type, including FLT_MAX + 1/8.
struct exact_float_block {
    using word = std::uint32_t;
    using wide = std::uint64_t;
    using size_type = std::size_t;

    // Small retries use inline storage. Larger blocks size the buffer from
    // their actual exponent spread, independently of the other blocks.
    template <size_type N, class T = word> struct buffer {
        T local[N]{};
        std::vector<T> extra;
        constexpr T *get(size_type count) {
            if (count <= N)
                return local;
            if (count > extra.size())
                extra.resize(count);
            return extra.data();
        }
    };

    struct workspace {
        buffer<16> scales;
        buffer<768> work;
    };

    // Decode the original storage, independent of DAZ. Exponents are in
    // units of the least subnormal, 2^-149 for float and 2^-1074 for double.
    template <class Bits> struct format {
        static constexpr int fraction = sizeof(Bits) == 4 ? 23 : 52;
        static constexpr int bias = sizeof(Bits) == 4 ? 127 : 1023;
        static constexpr Bits sign = Bits{1} << (sizeof(Bits) * 8 - 1);
        static constexpr Bits hidden = Bits{1} << fraction;
        static constexpr word field(Bits v) {
            return static_cast<word>((v & ~sign) >> fraction);
        }
        static constexpr word exponent(Bits v) {
            return field(v) ? field(v) - 1 : 0;
        }
        static constexpr Bits significand(Bits v) {
            return (v & (hidden - 1)) | (field(v) ? hidden : Bits{0});
        }
    };

    // Choose the binary scale of each row from A alone. A single common
    // shift of B then makes every RHS integral in those units. A tiny
    // RHS no longer widens the determinant by its exponent gap per row.
    template <class Bits>
    static constexpr size_type bound(const Bits *a, size_type n,
                                     size_type width, word *low,
                                     word &rhs_shift) {
        using F = format<Bits>;
        constexpr word span = F::bias * 2 + F::fraction;
        size_type bits = 1 + (n * std::bit_width(n - 1) + 1) / 2;
        int excess = -int(span);
        rhs_shift = 0;
        for (size_type i = 0; i < n; ++i) {
            word top = 0;
            low[i] = span;
            for (size_type j = 0; j < width; ++j) {
                const Bits v = *a++, m = F::significand(v);
                if (!m)
                    continue;
                const word first = F::exponent(v) + std::countr_zero(m);
                const word end = F::exponent(v) + std::bit_width(m);
                if (j < n) {
                    low[i] = std::min(low[i], first);
                    top = std::max(top, end);
                } else {
                    if (first < low[i])
                        rhs_shift = std::max(rhs_shift, low[i] - first);
                    excess = std::max(excess, int(end) - int(top));
                }
            }
            if (top == 0)
                return 0;
            bits += top - low[i];
        }
        // Each Cramer determinant has one RHS column. After accounting
        // for the row scales, Hadamard's bound needs n^(n/2) (above)
        // and the largest shifted RHS excess just once.
        return bits + size_type(std::max(0, excess + int(rhs_shift)));
    }

    template <class Bits>
    static constexpr word residue(Bits v, word low, word p, word lift) {
        using F = format<Bits>;
        auto m = F::significand(v);
        if (!m)
            return 0;
        const word e = F::exponent(v) + lift;
        if (e < low)
            m >>= low - e;
        // A binary64 significand can exceed p. Reduce before shifting,
        // even when the row scale required a right shift.
        if constexpr (sizeof(Bits) > sizeof(word))
            m %= p;
        if (e > low) {
            auto shift = e - low;
            while (shift >= 32) {
                m = (wide(m) << 32) % p;
                shift -= 32;
            }
            m = (wide(m) << shift) % p;
        }
        return static_cast<word>((v & F::sign) && m ? p - m : m);
    }

    static constexpr word inverse(word x, word p) {
        // Nonzero residues modulo a prime are invertible. Stop as soon
        // as the current remainder is one (common for sparse systems).
        word r = p;
        std::int64_t a = 0, b = 1;
        while (x != 1) {
            const word q = r / x;
            const word rem = r - q * x;
            r = x;
            x = rem;
            const auto next = a - q * b;
            a = b;
            b = next;
        }
        return static_cast<word>(b < 0 ? b + p : b);
    }

    // A zero pivot column modulo p only rules out this prime. Keep the
    // determinant (including row swaps), and solve the augmented system.
    static constexpr word eliminate(word *a, size_type n, size_type stride,
                                    word p) {
#ifdef MDTENSOR_TEST_SOLVE_COUNT
        MDTENSOR_TEST_SOLVE_COUNT(primes);
#endif
        word det = 1;
        for (size_type i = 0; i < n; ++i) {
            auto *row = a + i * stride;
            if (!row[i]) {
                auto k = i + 1;
                while (k < n && !a[k * stride + i])
                    ++k;
                if (k == n)
                    return 0;
                std::swap_ranges(row + i, row + stride, a + k * stride + i);
                det = p - det;
            }
            det = wide(det) * row[i] % p;
            const wide inv = inverse(row[i], p);
            for (auto j = i + 1; j < stride; ++j)
                row[j] = row[j] * inv % p;
            for (auto k = i + 1; k < n; ++k) {
                auto *r = a + k * stride;
                if (!r[i])
                    continue;
                const wide factor = p - r[i];
                for (auto j = i + 1; j < stride; ++j)
                    r[j] = (r[j] + factor * row[j]) % p;
            }
        }
        for (auto i = n; i-- > 0;) {
            auto *row = a + i * stride;
            for (auto j = i + 1; j < n; ++j) {
                if (!row[j])
                    continue;
                const wide factor = p - row[j];
                const auto *solved = a + j * stride;
                for (auto k = n; k < stride; ++k)
                    row[k] = (row[k] + factor * solved[k]) % p;
            }
        }
        return det;
    }

    // Little-endian base 2^32. The modulus and every representative
    // grow by at most one word per prime.
    static constexpr word mod(const word *x, size_type len, word p) {
        wide r = 0;
        while (len)
            r = ((r << 32) + x[--len]) % p;
        return static_cast<word>(r);
    }
    static constexpr void add_multiple(word *x, const word *m, size_type len,
                                       word k) {
        wide carry = 0;
        for (size_type j = 0; j < len; ++j) {
            carry += x[j] + wide(m[j]) * k;
            x[j] = static_cast<word>(carry);
            carry >>= 32;
        }
        x[len] = static_cast<word>(carry);
    }

    // Return the sign and replace x with its absolute value. The product
    // of primes m is odd. A borrow from 2*x - m selects the lower half.
    static constexpr bool absolute(word *x, const word *m, size_type len) {
        std::int64_t carry = 0;
        for (size_type i = 0; i < len; ++i)
            carry = (carry + 2LL * x[i] - m[i]) >> 32;
        if (carry < 0)
            return false;
        carry = 0;
        for (size_type i = 0; i < len; ++i) {
            carry += std::int64_t(m[i]) - x[i];
            x[i] = static_cast<word>(carry);
            carry >>= 32;
        }
        return true;
    }

    static constexpr size_type width(const word *x, size_type len) {
        while (len && !x[len - 1])
            --len;
        return len ? 32 * (len - 1) + std::bit_width(x[len - 1]) : 0;
    }
    static constexpr void shift(word *x, size_type len, size_type bits) {
        const auto whole = bits / 32;
        const auto part = bits % 32;
        while (len) {
            const auto i = --len;
            word v = i >= whole ? x[i - whole] << part : 0;
            if (part && i > whole)
                v |= x[i - whole - 1] >> (32 - part);
            x[i] = v;
        }
    }
    static constexpr int compare(const word *x, const word *y, size_type len) {
        while (len) {
            --len;
            if (x[len] != y[len])
                return x[len] < y[len] ? -1 : 1;
        }
        return 0;
    }

    // Normalize the ratio, extract only the required significand bits,
    // then compare twice the remainder for ties-to-even. One extra word
    // suffices because the normalized operands differ by less than 2x.
    template <class Bits>
    static constexpr bool quotient(word *x, word *d, size_type len,
                                   bool negative, word rhs_shift,
                                   Bits &result) {
        using F = format<Bits>;
        constexpr int digits = F::fraction + 1;
        constexpr int edge = F::bias + F::fraction;
        const auto a = width(x, len), b = width(d, len);
        result = a && negative ? F::sign : 0;
        // Undo the common RHS shift in the exponent, without rounding
        // the scaled ratio or materializing a larger denominator.
        if (!a || b + rhs_shift > a + edge)
            return true;
        if (a > b + rhs_shift + F::bias + 1)
            return false;
        if (a > b)
            shift(d, len, a - b);
        else
            shift(x, len, b - a);
        int e = a > b ? int(a - b) : -int(b - a);
        e -= int(rhs_shift);
        if (compare(x, d, len) < 0) {
            shift(x, len, 1);
            --e;
        }
        if (e > F::bias)
            return false;
        if (e < -edge)
            return true;
        Bits q = 0;
        for (int k = std::min(digits, e + edge); k > 0; --k) {
            const bool take = compare(x, d, len) >= 0;
            q = 2 * q + take;
            std::int64_t carry = 0;
            for (size_type j = 0; j < len; ++j) {
                carry += 2 * (std::int64_t(x[j]) - (take ? d[j] : 0));
                x[j] = static_cast<word>(carry);
                carry >>= 32;
            }
        }
        // The largest finite value is an inclusive bound on the unrounded solution.
        if (e == F::bias && q == 2 * F::hidden - 1 && width(x, len))
            return false;
        const auto cmp = compare(x, d, len);
        if (cmp > 0 || (cmp == 0 && (q & 1)))
            ++q;
        if (e >= 1 - F::bias)
            q += Bits(e + F::bias - 1) << F::fraction;
        result |= q;
        return true;
    }

    // Cache the first primes below 2^31 so ordinary retries, including
    // constant evaluation, need no trial divisions. Continue if necessary.
    static constexpr word next_prime(size_type i, word previous) {
        constexpr word primes[]{
            2147483647u, 2147483629u, 2147483587u, 2147483579u, 2147483563u,
            2147483549u, 2147483543u, 2147483497u, 2147483489u, 2147483477u,
            2147483423u, 2147483399u, 2147483353u, 2147483323u, 2147483269u,
            2147483249u, 2147483237u, 2147483179u, 2147483171u, 2147483137u,
            2147483123u, 2147483077u, 2147483069u, 2147483059u, 2147483053u,
            2147483033u, 2147483029u, 2147482951u, 2147482949u, 2147482943u,
            2147482937u, 2147482921u,
        };
        if (i < sizeof(primes) / sizeof(word))
            return primes[i];
        for (word p = previous - 2; p > (1u << 30); p -= 2) {
            word d = 3;
            while (d * d <= p && p % d)
                d += 2;
            if (d * d > p)
                return p;
        }
        return 0;
    }

    // Row-major float or double bits [A | B]. On success the first n * cols
    // words hold the rounded solution, also in row-major order.
    template <class Bits>
    static constexpr bool solve(Bits *input, size_type n, size_type cols,
                                workspace &scratch) {
        constexpr auto max = std::numeric_limits<size_type>::max();
        if (!n || !cols || cols > max - n || n > max / (n + cols))
            return false;
        const auto pitch = n + cols;
        const auto area = n * pitch;
        const auto count = n * cols;
        auto *low = scratch.scales.get(n);
        word rhs_shift;
        const auto bits = bound(input, n, pitch, low, rhs_shift);
        if (!bits)
            return false;
        const auto stride = (bits + 31) / 32 + 2;
        if (count > max - 3 || stride > (max - area) / (count + 3))
            return false;
        auto *a = scratch.work.get(area + (count + 3) * stride);
        auto *m = a + area;
        auto *den = m + stride;
        auto *num = den + stride;
        // Start each representative at zero. Each append writes its
        // carry word, so the remaining limbs need no initialization.
        m[0] = 1;
        for (size_type i = 0; i <= count; ++i)
            den[i * stride] = 0;
        size_type len = 1, skipped = 0;
        word p = 0;
        for (size_type step = 0; width(m, len) <= bits; ++step) {
            p = next_prime(step, p);
            if (!p)
                return false;
            for (size_type i = 0; i < n; ++i) {
                const auto row = i * pitch;
                for (auto j = row; j < row + n; ++j)
                    a[j] = residue(input[j], low[i], p, 0);
                for (auto j = row + n; j < row + pitch; ++j)
                    a[j] = residue(input[j], low[i], p, rhs_shift);
            }
            const word det = eliminate(a, n, pitch, p);
            if (!det) {
                // All skipped primes divide det(A). Once their product
                // exceeds the determinant bound the system is singular.
                if (30 * ++skipped >= bits)
                    return false;
                continue;
            }
            // Combine x mod m and r mod p as x + m*((r-x)/m mod p).
            const wide inv = inverse(mod(m, len, p), p);
            const auto append = [&](word *x, word r) {
                const word k = ((p + r - mod(x, len, p)) * inv) % p;
                add_multiple(x, m, len, k);
            };
            append(den, det);
            auto *next = num;
            for (size_type i = 0; i < n; ++i) {
                for (auto j = n; j < pitch; ++j) {
                    append(next, wide(det) * a[i * pitch + j] % p);
                    next += stride;
                }
            }
            add_multiple(m, m, len, p - 1);
            if (m[len])
                ++len;
        }
        const bool sign = absolute(den, m, len);
        auto *copy = num + count * stride;
        for (size_type i = 0; i < count; ++i) {
            auto *v = num + i * stride;
            const bool negative = absolute(v, m, len) != sign;
            // quotient() uses one extra word for normalization.
            v[len] = copy[len] = 0;
            std::copy_n(den, len, copy);
            if (!quotient(v, copy, len + 1, negative, rhs_shift, input[i]))
                return false;
        }
        return true;
    }

    static constexpr bool solve(word *input, size_type n) {
        workspace scratch;
        return solve(input, n, 1, scratch);
    }
};

} // namespace mdtensor::linalg::detail
