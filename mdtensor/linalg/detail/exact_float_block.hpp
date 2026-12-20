/**
 * @file
 * @brief Exact fallback for coupled binary32 equations after the LU rank check.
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

// Powers of two turn each binary32 row [A | b] into integers. Reconstruct
// det(A) and det(A)*x together by modular elimination, with enough primes
// to determine the signed integers uniquely. This preserves differences
// smaller than any working floating type, including FLT_MAX + 1/8.
struct exact_float_block {
    using word = std::uint32_t;
    using wide = std::uint64_t;
    using size_type = std::size_t;

    // Small retries use inline storage. Larger blocks size the buffer from
    // their actual exponent spread, independently of the other blocks.
    template <size_type N> struct buffer {
        word local[N]{};
        std::vector<word> extra;
        constexpr word *get(size_type count) {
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

    // v = (-1)^sign * significand(v) * 2^(exponent(v) - 149).
    static constexpr word exponent(word v) {
        const auto e = (v >> 23) & 255u;
        return e ? e - 1 : 0;
    }
    static constexpr word significand(word v) {
        return (v & 0x7fffffu) | ((v & 0x7f800000u) ? 0x800000u : 0u);
    }

    // Scale each row across A and all RHS columns. Each Cramer
    // determinant uses just one RHS entry per product, so the largest
    // excess width over all columns need only be charged once.
    // Hadamard bounds the remaining factor by n^(n/2).
    static constexpr size_type bound(const word *a, size_type n,
                                     size_type width, word *low) {
        size_type bits = 1 + (n * std::bit_width(n - 1) + 1) / 2;
        word excess = 0;
        for (size_type i = 0; i < n; ++i) {
            word top = 0;
            low[i] = 277;
            for (size_type j = 0; j < width; ++j) {
                const word v = *a++, m = significand(v);
                if (!m)
                    continue;
                low[i] = std::min(low[i], exponent(v) + std::countr_zero(m));
                const word end = exponent(v) + std::bit_width(m);
                if (j < n)
                    top = std::max(top, end);
                else if (end > top)
                    excess = std::max(excess, end - top);
            }
            if (top == 0)
                return 0;
            bits += top - low[i];
        }
        return bits + excess;
    }

    static constexpr word residue(word v, word low, word p) {
        word m = significand(v);
        if (!m)
            return 0;
        const word e = exponent(v);
        if (e < low)
            m >>= low - e;
        else {
            auto shift = e - low;
            while (shift >= 32) {
                m = (wide(m) << 32) % p;
                shift -= 32;
            }
            m = (wide(m) << shift) % p;
        }
        return (v >> 31) && m ? p - m : m;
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
    static constexpr bool quotient(word *x, word *d, size_type len,
                                   bool negative, word &result) {
        const auto a = width(x, len), b = width(d, len);
        result = a && negative ? 0x80000000u : 0;
        if (!a || b > a + 150)
            return true;
        if (a > b + 128)
            return false;
        if (a > b)
            shift(d, len, a - b);
        else
            shift(x, len, b - a);
        int e = a > b ? int(a - b) : -int(b - a);
        if (compare(x, d, len) < 0) {
            shift(x, len, 1);
            --e;
        }
        if (e > 127)
            return false;
        if (e < -150)
            return true;
        word q = 0;
        for (int k = std::min(24, e + 150); k > 0; --k) {
            const bool take = compare(x, d, len) >= 0;
            q = 2 * q + take;
            std::int64_t carry = 0;
            for (size_type j = 0; j < len; ++j) {
                carry += 2 * (std::int64_t(x[j]) - (take ? d[j] : 0));
                x[j] = static_cast<word>(carry);
                carry >>= 32;
            }
        }
        // FLT_MAX is an inclusive bound on the unrounded solution.
        if (e == 127 && q == 0xffffffu && width(x, len))
            return false;
        const auto cmp = compare(x, d, len);
        if (cmp > 0 || (cmp == 0 && (q & 1)))
            ++q;
        if (e >= -126)
            q += word(e + 126) << 23;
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

    // Row-major binary32 bits [A | B]. On success the first n * cols
    // words hold the rounded solution, also in row-major order.
    static constexpr bool solve(word *input, size_type n, size_type cols,
                                workspace &scratch) {
        constexpr auto max = std::numeric_limits<size_type>::max();
        if (!n || !cols || cols > max - n || n > max / (n + cols))
            return false;
        const auto pitch = n + cols;
        const auto area = n * pitch;
        const auto count = n * cols;
        auto *low = scratch.scales.get(n);
        const auto bits = bound(input, n, pitch, low);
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
                for (auto j = i * pitch; j < (i + 1) * pitch; ++j)
                    a[j] = residue(input[j], low[i], p);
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
            if (!quotient(v, copy, len + 1, negative, input[i]))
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
