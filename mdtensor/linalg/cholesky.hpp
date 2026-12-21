/**
 * @file
 * @brief Cholesky decomposition utilities for mdtensor (linalg).
 *
 * @copyright
 * SPDX-License-Identifier: Apache-2.0
 * See README and LICENSE files for full attribution details.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>

#include "../math/sqrt.hpp"

#include "detail/factorization.hpp"

namespace mdtensor::linalg {
namespace detail {

// Round to the requested calculation dtype before widening to the LDL
// workspace or to a supplied output. Either conversion can involve a
// representable subnormal, even when the original input is normal.
template <class Calc, class To> constexpr To cholesky_value(auto x) {
    return core::detail::fp_cast<To>(core::detail::fp_cast<Calc>(x));
}

template <class T> constexpr bool usable_diagonal(T x) {
    if constexpr (core::detail::binary_float<T>) {
        return !core::detail::fp_negative(x) && core::detail::truth(x) &&
               core::is_finite_value(x);
    } else {
        return x > 0 && core::is_finite_value(x);
    }
}

// A small leading minor can corrupt every later column. Recompute the
// selected triangle in two-component arithmetic, including on platforms
// where long double is binary64. Rounding barriers preserve the residuals
// of TwoSum and Dekker's product under contraction and reassociation.
template <class T> struct cholesky_pair {
    T hi = 0, lo = 0;
    // A zero low part alone cannot certify an earlier rounded operation.
    // Keep the proof local to the operands so disjoint blocks stay independent.
    bool exact = true;
    // Value = (hi + lo) * 2^(256 * blocks). Store the scale alongside
    // each entry, including intermediate factors smaller than denorm_min.
    int blocks = 0;

    static constexpr T rounded(T x) {
        if (std::is_constant_evaluated()) {
            return x;
        }
        const volatile T y = x;
        return y;
    }

    // Keep products, quotients and the split used by Dekker in range.
    // Work precision is at least binary64. The usual scale needs no shifts.
    constexpr cholesky_pair normalized() const {
        auto x = *this;
        // Lift a stored subnormal before the first comparison, which
        // otherwise treats it as zero when DAZ is active.
        if constexpr (core::detail::binary_float<T>) {
            if (!std::is_constant_evaluated() && core::detail::subnormal(hi)) {
                x.hi = core::detail::scale_up_64(hi) * T{0x1p192};
                x.lo = core::detail::scale_up_64(lo) * T{0x1p192};
                --x.blocks;
            }
        }
        if (x.hi == 0 || !core::is_finite_value(x.hi)) {
            return x;
        }
        while (magnitude(x.hi) < 0x1p-128) {
            x.hi *= 0x1p256;
            x.lo *= 0x1p256;
            --x.blocks;
        }
        while (magnitude(x.hi) >= 0x1p128) {
            x.hi *= 0x1p-256;
            x.lo *= 0x1p-256;
            ++x.blocks;
        }
        return x;
    }

    constexpr cholesky_pair scaled(T scale) const {
        return cholesky_pair{rounded(hi / scale), rounded(lo / scale), exact,
                             blocks}
            .normalized();
    }

    // A square root consumes half the exponent of its diagonal pivot.
    static constexpr T restore(T value, int halves) {
        for (; halves > 0; --halves)
            value = rounded(value * 0x1p128);
        for (; halves < 0; ++halves)
            value = rounded(core::detail::fp_product(value, T{0x1p-128}));
        return value;
    }

    static constexpr cholesky_pair sum(T a, T b) {
        const T s = rounded(a + b), v = rounded(s - a);
        const T e = rounded(rounded(a - rounded(s - v)) + rounded(b - v));
        return {s, e, e == 0};
    }

    static constexpr cholesky_pair difference(cholesky_pair a,
                                              cholesky_pair b) {
        const auto d = sum(a.hi, -b.hi);
        auto result = sum(d.hi, d.lo + (a.lo - b.lo));
        result.exact = a.exact && b.exact && d.exact;
        return result;
    }

    friend constexpr cholesky_pair operator-(cholesky_pair a, cholesky_pair b) {
        if (b.hi == 0) {
            a.exact &= b.exact;
            return a;
        }
        if (a.hi == 0) {
            return {-b.hi, -b.lo, a.exact && b.exact, b.blocks};
        }
        const auto align = [](cholesky_pair &x, int target) {
            while (x.blocks < target) {
                x.hi = rounded(x.hi * 0x1p-256);
                x.lo = rounded(x.lo * 0x1p-256);
                ++x.blocks;
            }
            x.exact &= magnitude(x.hi) >= std::numeric_limits<T>::min();
        };
        if (a.blocks < b.blocks) {
            align(a, b.blocks);
        } else if (b.blocks < a.blocks) {
            align(b, a.blocks);
        }
        auto result = difference(a, b);
        result.blocks = a.blocks;
        return result.normalized();
    }

    // Operate on the significands only. The quotient below combines scales.
    static constexpr cholesky_pair product(cholesky_pair a, cholesky_pair b) {
        const auto high = [](T x) {
            constexpr int bits = (std::numeric_limits<T>::digits + 1) / 2;
            constexpr T splitter = (std::uint64_t{1} << bits) + 1;
            const T c = rounded(splitter * x);
            return rounded(c - rounded(c - x));
        };
        const T ah = high(a.hi), al = rounded(a.hi - ah);
        const T bh = high(b.hi), bl = rounded(b.hi - bh);
        const T p = rounded(a.hi * b.hi);
        T e = rounded(rounded(ah * bh) - p);
        e = rounded(e + rounded(ah * bl));
        e = rounded(e + rounded(al * bh));
        e = rounded(e + rounded(al * bl));
        auto result = sum(p, e + (a.hi * b.lo + a.lo * b.hi));
        result.exact = a.exact && b.exact && e == 0;
        return result;
    }

    static constexpr cholesky_pair update(cholesky_pair x, cholesky_pair y,
                                          cholesky_pair d) {
        if ((x.exact && x.hi == 0) || (y.exact && y.hi == 0)) {
            return {};
        }
        const auto p = product(x, y);
        // Avoid a shared rounded reciprocal in fast-math builds.
        const T q = rounded(p.hi / rounded(d.hi));
        const auto back = product(d, cholesky_pair{q});
        const auto rem = difference(p, back);
        auto result = sum(q, rem.hi / d.hi);
        // x*y can need two components even when its quotient fits one.
        // For exact operands both products have exact Dekker expansions.
        result.exact =
            x.exact && y.exact && d.exact && p.hi == back.hi && p.lo == back.lo;
        result.blocks = x.blocks + y.blocks - d.blocks;
        return result.normalized();
    }

    // Grow a nonoverlapping expansion by at most one component.
    struct part {
        T value;
        int blocks;
    };
    static constexpr void add(const auto &at, std::size_t &used, T value,
                              int blocks) {
        using pair = cholesky_pair;
        if (value == 0)
            return;
        auto x = pair{value, 0, true, blocks}.normalized();
        std::size_t out = 0;
        for (std::size_t k = 0; k < used; ++k) {
            const auto y = at(k);
            if (x.hi == 0) {
                x = pair{y.value, 0, true, y.blocks};
                continue;
            }
            // Distant normalized blocks cannot overlap. Shifting them
            // to a common exponent would risk flushing the smaller one.
            if (x.blocks + 1 < y.blocks) {
                at(out++) = {x.hi, x.blocks};
                x = pair{y.value, 0, true, y.blocks};
            } else if (y.blocks + 1 < x.blocks) {
                at(out++) = y;
            } else {
                const int b = std::max(x.blocks, y.blocks);
                const auto p =
                    pair::sum(x.blocks == b ? x.hi : x.hi * 0x1p-256,
                              y.blocks == b ? y.value : y.value * 0x1p-256);
                if (p.lo != 0) {
                    const auto lo = pair{p.lo, 0, true, b}.normalized();
                    at(out++) = {lo.hi, lo.blocks};
                }
                x = pair{p.hi, 0, true, b}.normalized();
            }
        }
        if (x.hi != 0)
            at(out++) = {x.hi, x.blocks};
        used = out;
    }

    // Dividing each Schur term separately leaves a residual even in
    // 1/3 + 2/3 - 1. For exact operands, collect the numerator over a
    // common denominator first. Use a small local expansion, deferring
    // to the general factorization if a product needs more space.
    struct expansion {
        static constexpr std::size_t capacity = 8;
        part terms[capacity]{};
        std::size_t used = 0;

        constexpr bool append(T v, int blocks) {
            if (v == 0)
                return true;
            const auto at = [&](std::size_t k) -> part & { return terms[k]; };
            if (used == capacity) {
                // A cancellation can leave several short residuals.
                // Reinsert largest first to merge adjacent parts before
                // abandoning the exact correction. Keep the same budget.
                const auto old = *this;
                used = 0;
                for (std::size_t k = capacity; k > 0; --k) {
                    const auto x = old.terms[k - 1];
                    add(at, used, x.value, x.blocks);
                }
                if (used == capacity)
                    return false;
            }
            add(at, used, v, blocks);
            return true;
        }

        constexpr bool accumulate(const expansion &x, T factor, int blocks) {
            if (factor == 0)
                return true;
            for (std::size_t k = 0; k < x.used; ++k) {
                const auto [v, shift] = x.terms[k];
                const auto p = product({v}, {factor});
                if (!append(p.hi, shift + blocks) ||
                    !append(p.lo, shift + blocks))
                    return false;
            }
            return true;
        }

        constexpr cholesky_pair value() const {
            cholesky_pair r{};
            for (std::size_t k = used; k > 0; --k) {
                auto [v, shift] = terms[k - 1];
                r = r - cholesky_pair{-v, 0, true, shift};
            }
            return r;
        }
    };

    struct fraction {
        expansion num{}, den{};

        constexpr explicit fraction(cholesky_pair a) {
            num.append(a.hi, a.blocks);
            den.append(1, 0);
        }

        constexpr bool subtract(cholesky_pair x, cholesky_pair y,
                                cholesky_pair d) {
            if ((x.exact && x.hi == 0) || (y.exact && y.hi == 0))
                return true;
            if (!x.exact || !y.exact || !d.exact)
                return false;
            const auto p = product(x, y);
            // (num / den) - (x*y / d) = (num*d - den*x*y) / (den*d).
            expansion next{};
            if (!next.accumulate(num, d.hi, d.blocks) ||
                !next.accumulate(den, -p.hi, x.blocks + y.blocks) ||
                !next.accumulate(den, -p.lo, x.blocks + y.blocks))
                return false;
            num = next;
            next.used = 0;
            if (!next.accumulate(den, d.hi, d.blocks))
                return false;
            den = next;
            return true;
        }

        constexpr cholesky_pair value() const {
            return update(num.value(), {1}, den.value());
        }
    };

    // For the leading block B and cross columns x = A[:j,i],
    // y = A[:j,j], B*x = lambda*x and y^T*x = 0 imply
    // y^T*inv(B)*x = 0. If Aij is also zero, (x,0) remains an
    // eigenvector of the next leading block. Reuse that proof across
    // this row. Any inexact operation falls back to the general minor.
    template <class Index, bool float_inputs> struct eigen_prefix {
        Index row{}, order{};

        constexpr bool orthogonal(Index i, Index j, const auto &element) {
            const auto dot = [&](Index r) {
                cholesky_pair result{};
                for (Index k = 0; k < j && result.exact; ++k) {
                    if constexpr (float_inputs) {
                        // Every float32 product fits exactly in double.
                        const T x = element(i, k), y = element(r, k);
                        result = sum(result.hi, -x * y);
                    } else {
                        const auto x =
                            cholesky_pair{element(i, k)}.normalized();
                        const auto y =
                            cholesky_pair{element(r, k)}.normalized();
                        auto p = product(x, y);
                        p.blocks = x.blocks + y.blocks;
                        result = result - p;
                    }
                }
                return result.normalized();
            };
            const auto cross = dot(j);
            if (!cross.exact || cross.hi != 0)
                return false;
            if (row != i || order != j) {
                cholesky_pair eigenvalue{};
                for (Index r = 0; r < j; ++r) {
                    const auto x = cholesky_pair{element(i, r)}.normalized();
                    const auto d = dot(r);
                    if (!d.exact)
                        return false;
                    if (x.hi == 0) {
                        if (d.hi != 0)
                            return false;
                        continue;
                    }
                    const auto q = update(d, {-1}, x);
                    if (!q.exact || q.hi == 0)
                        return false;
                    if (eigenvalue.hi != 0 && (q.hi != eigenvalue.hi ||
                                               q.blocks != eigenvalue.blocks))
                        return false;
                    eigenvalue = q;
                }
            }
            return true;
        }
    };

    // Try x = B[:,r] a + B[:,s] b before the bordered minor. Even
    // a small minor can exhaust its expansion budget on scaled input.
    // Project away r before proposing s. The scores are only a heuristic.
    // Check the identity on every remaining row before using it, in
    // linear time and with the same bounded expansions as the minor.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    two_column_update(Index x, Index y, Index order, Index r, const auto &at) {
        const auto d = at(r, r), u = at(x, r);
        Index s = r;
        cholesky_pair best{};
        for (Index k = 0; k < order; ++k) {
            if (k == r)
                continue;
            const auto h = at(r, k);
            const auto v = at(x, k) - update(u, h, d);
            if (v.hi == 0)
                continue;
            const auto diag = at(k, k) - update(h, h, d);
            if (!(diag.hi > 0))
                continue;
            const auto score = update(v, v, diag);
            if (best.hi == 0 || score.blocks > best.blocks ||
                (score.blocks == best.blocks && score.hi > best.hi)) {
                s = k;
                best = score;
            }
        }
        if (s == r)
            return {};

        // Cramer's rule gives a = nr / den, b = ns / den. Each 2x2
        // determinant has at most four parts. Defer division until
        // after cancellation, including for the final Schur entry.
        const auto det = [](cholesky_pair a, cholesky_pair b, cholesky_pair c,
                            cholesky_pair d) {
            static_assert(expansion::capacity >= 4);
            expansion result{};
            const auto p = product(a, b), q = product(c, d);
            result.append(p.hi, a.blocks + b.blocks);
            result.append(p.lo, a.blocks + b.blocks);
            result.append(-q.hi, c.blocks + d.blocks);
            result.append(-q.lo, c.blocks + d.blocks);
            return result;
        };
        const auto h = at(r, s), g = at(s, s), v = at(x, s);
        const auto den = det(d, g, h, h);
        const auto nr = det(u, g, v, h);
        const auto ns = det(d, v, h, u);
        const auto divisor = den.value();
        if (!(divisor.hi > 0))
            return {};
        const auto residual = [&](Index k, expansion &sum) {
            const auto t = at(x, k), a = at(r, k), b = at(s, k);
            return sum.accumulate(den, t.hi, t.blocks) &&
                   sum.accumulate(nr, -a.hi, a.blocks) &&
                   sum.accumulate(ns, -b.hi, b.blocks);
        };
        for (Index k = 0; k < order; ++k) {
            if (k == r || k == s)
                continue;
            expansion check{};
            if (!residual(k, check) || check.used != 0)
                return {};
        }
        expansion num{};
        if (!residual(y, num))
            return {};
        return update(num.value(), {1}, divisor);
    }

    // If x = c B[:,r] for the positive definite leading block B, then
    // y^T inv(B) x = c y_r. Cauchy-Schwarz puts the maximum of x_k^2/B_kk
    // at r. A rounded score only proposes a column. Verify each quotient
    // exactly before using the identity, even beyond the minor budget.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    column_update(Index x, Index y, Index order, const auto &element) {
        const auto at = [&](Index i, Index j) {
            return cholesky_pair{element(i, j)}.normalized();
        };
        Index r = 0;
        cholesky_pair best{};
        for (Index k = 0; k < order; ++k) {
            const auto v = at(x, k);
            if (v.hi == 0)
                continue;
            const auto score = update(v, v, at(k, k));
            if (best.hi == 0 || score.blocks > best.blocks ||
                (score.blocks == best.blocks && score.hi > best.hi)) {
                r = k;
                best = score;
            }
        }
        if (best.hi == 0)
            return at(x, y);
        const auto u = at(x, r), d = at(r, r);
        for (Index k = 0; k < order; ++k) {
            if (k == r)
                continue;
            const auto q = update(u, at(r, k), d);
            const auto v = at(x, k);
            if (!q.exact || q.hi != v.hi || q.blocks != v.blocks) {
                return two_column_update(x, y, order, r, at);
            }
        }
        fraction result(at(x, y));
        if (!result.subtract(u, at(y, r), d))
            return {};
        return result.value();
    }

    // A common divisor of the coefficients need not occur on B's
    // diagonal. Use continued fractions on each significand to propose
    // an odd denominator. Powers of two are already representable.
    // Stop at the square root of the precision range, where adjacent
    // fractions can be indistinguishable. No approximation is trusted
    // until the full matrix identity below has been verified.
    static constexpr std::uint64_t odd_denominator(T x) {
        if (x == 0)
            return 1;
        if (!core::is_finite_value(x))
            return 0;
        x = magnitude(x);
        while (x >= 1)
            x *= T{0.5};
        while (x < T{0.5})
            x *= 2;
        constexpr auto bound = std::uint64_t{1}
                               << (std::numeric_limits<T>::digits / 2);
        T a = 1;
        std::uint64_t prev = 0, q = 1;
        for (;;) {
            const T div = rounded(a / x);
            if (!(div >= 1 && div <= bound))
                return 0;
            const auto n = static_cast<std::uint64_t>(div);
            if (n > (bound - prev) / q)
                return 0;
            const auto next = prev + n * q;
            const T r = rounded(a - rounded(T(n) * x));
            if (magnitude(r) <= 8 * std::numeric_limits<T>::epsilon() * next) {
                auto den = next;
                while (den % 2 == 0)
                    den /= 2;
                return den;
            }
            a = x;
            x = r;
            prev = q;
            q = next;
        }
    }

    // A coupling x can be a combination of many columns of the leading
    // block B. For B = S L D L^T S the stored row is (S L)^-1 x, so one
    // back substitution proposes c = B^-1 x. Reuse the expansion scratch
    // after the Schur sum is consumed. Only the exact check below can
    // authorize replacing that sum by y^T c.
    template <class Index>
    static constexpr std::optional<cholesky_pair>
    combination(Index x, Index y, Index order, const auto &ld,
                const auto &scale, const auto &element, const auto &at) {
        Index pivot = 0;
        cholesky_pair peak{};
        for (Index k = 0; k < order; ++k) {
            const auto v = ld(x, k);
            if (v.hi != 0 &&
                (peak.hi == 0 || v.blocks > peak.blocks ||
                 (v.blocks == peak.blocks &&
                  magnitude(v.hi) > magnitude(peak.hi)))) {
                peak = v;
                pivot = k;
            }
        }
        const auto project = [&](cholesky_pair d)
            -> std::optional<cholesky_pair> {
            const auto rhs = [&](Index k) {
                const auto b = ld(x, k);
                return d.hi == 1 && d.blocks == 0 ? b : update(b, d, {1});
            };
            const auto largest = rhs(pivot);
            const auto coefficient = [&](Index k) {
                const auto p = at(k);
                return cholesky_pair{p.value, 0, true, p.blocks};
            };
            for (Index end = order; end > 0; --end) {
                const Index k = end - 1;
                auto v = rhs(k);
                for (Index h = end; h < order; ++h) {
                    if (at(h).value != 0)
                        v = v - update(ld(h, k), coefficient(h), {1});
                }
                // Suppress roundoff in a candidate zero, never in the
                // verification. Keep coefficients in their own exponent blocks.
                const auto gap = largest.blocks - v.blocks;
                if (v.hi == 0 || gap > 1 ||
                    (gap >= 0 && magnitude(v.hi) * (gap ? T{0x1p-256} : T{1}) <
                                     std::numeric_limits<T>::epsilon() *
                                         magnitude(largest.hi))) {
                    at(k) = {};
                } else {
                    const auto q = update(v, {1}, ld(k, k)).scaled(scale(k));
                    at(k) = {q.hi, q.blocks};
                }
            }
            // The rounded coefficients must reproduce every original
            // entry of d*x exactly. A nonzero residual or an exhausted
            // expansion leaves the prior LDL estimate untouched.
            for (Index r = 0; r <= order; ++r) {
                const Index row = r == order ? y : r;
                const auto a = cholesky_pair{element(x, row)}.normalized();
                expansion rem{};
                const auto target = product(a, d);
                rem.append(target.hi, a.blocks + d.blocks);
                rem.append(target.lo, a.blocks + d.blocks);
                for (Index k = 0; k < order; ++k) {
                    if (at(k).value == 0)
                        continue;
                    const auto b = cholesky_pair{element(row, k)}.normalized();
                    const auto p = product(b, coefficient(k));
                    const int blocks = b.blocks + at(k).blocks;
                    if (!rem.append(-p.hi, blocks) || !rem.append(-p.lo, blocks))
                        return {};
                }
                if (r == order)
                    return update(rem.value(), {1}, d);
                if (rem.used)
                    return {};
            }
            return {};
        };
        if (auto v = project({1}))
            return v;
        // Recover a common denominator even if it appears only after
        // solving the system. Bound the LCM to an exact integer in T.
        constexpr auto bits = std::min(63, std::numeric_limits<T>::digits);
        constexpr auto bound = std::uint64_t{1} << bits;
        std::uint64_t den = 1;
        for (Index k = 0; k < order; ++k) {
            const auto q = odd_denominator(at(k).value);
            const auto factor = q / std::gcd(q, den);
            if (factor == 0 || factor > bound / den) {
                den = 0;
                break;
            }
            den *= factor;
        }
        if (den > 1) {
            if (auto v = project({T(den)}))
                return v;
        }
        // The combination can be rational. Factor out a common scale
        // from the leading block by solving B*c = Bpp*x instead, with
        // the strongest coupling as pivot. Prove this relation on the
        // original matrix and divide only after cancellation.
        const auto d = cholesky_pair{element(pivot, pivot)}.normalized();
        return project(d);
    }

    // Coupled columns can contain rounded divisions already. A bordered
    // minor divided by its leading minor gives the original Schur entry
    // without intermediate division. Limit the order of this O(m^4)
    // correction to 17 (16 predecessors) and the expansions to eight
    // parts. If either budget runs out, the scaled LDL retry can still
    // certify a combination before relying on its numerical estimate.
    template <class Index, bool float_inputs>
    static constexpr std::optional<cholesky_pair>
    bordered(Index i, Index j, const auto &ld, const auto &element,
             eigen_prefix<Index, float_inputs> &prefix) {
        if (i != j && prefix.orthogonal(i, j, element)) {
            const T a = element(i, j);
            if (!core::detail::truth(a)) {
                prefix.row = i;
                prefix.order = j + 1;
            }
            return cholesky_pair{a}.normalized();
        }
        if (i != j) {
            if (auto r = column_update(i, j, j, element))
                return r;
            if (auto r = column_update(j, i, j, element))
                return r;
        }
        constexpr unsigned limit = 17;
        Index active[limit - 1]{};
        unsigned count = 0;
        // Take the closure of both rows under earlier LDL dependencies.
        // Unrelated columns must not count toward the budget.
        for (Index end = j; end > 0; --end) {
            const Index k = end - 1;
            const auto depends = [&](Index row) {
                const auto &x = ld(row, k);
                return !x.exact || x.hi != 0;
            };
            bool needed = depends(i) || depends(j);
            for (unsigned h = 0; !needed && h < count; ++h) {
                needed = depends(active[h]);
            }
            if (needed) {
                if (count == limit - 1)
                    return {};
                active[count++] = k;
            }
        }
        // Border the characteristic polynomial by one row and column
        // at a time (Samuelson-Berkowitz). Its constant term is the
        // signed determinant. For a border (x, y^T, a), update
        // c'_h = c_h - a*c_(h-1) - y^T*v_(h-2) with v_(-1) = 0.
        // Two alternating buffers suffice for the Krylov vectors.
        expansion coeff[limit + 1]{}, buffer[2][limit]{};
        auto *v = buffer[0];
        auto *next = buffer[1];
        coeff[0].append(1, 0);
        const auto add_product = [](expansion &out, const expansion &x, T a) {
            if (!core::detail::truth(a))
                return true;
            const auto f = cholesky_pair{a}.normalized();
            return out.accumulate(x, f.hi, f.blocks);
        };
        cholesky_pair den{};
        for (unsigned m = 0; m <= count; ++m) {
            if (m == count)
                den = coeff[m].value();
            const Index row = m == count ? i : active[m];
            const Index col = m == count ? j : active[m];
            const T a = element(row, col);
            expansion prior = coeff[0];
            for (unsigned h = 1; h <= m + 1; ++h) {
                const auto old = coeff[h];
                if (!add_product(coeff[h], prior, -a))
                    return {};
                for (unsigned k = 0; k < m; ++k) {
                    if (h > 1 && !add_product(coeff[h], v[k],
                                              -element(row, active[k]))) {
                        return {};
                    }
                    if (h > m)
                        continue;
                    // v_l = A v_(l-1) + c_l x, with v_0 = x.
                    next[k].used = 0;
                    if (!add_product(next[k], prior, element(active[k], col)))
                        return {};
                    for (unsigned l = 0; h > 1 && l < m; ++l) {
                        if (!add_product(next[k], v[l],
                                         element(active[k], active[l]))) {
                            return {};
                        }
                    }
                }
                std::swap(v, next);
                prior = old;
            }
        }
        // The signs of two successive constant terms are opposite
        // relative to the determinants they represent.
        if (den.hi == 0)
            return {};
        return update(coeff[count + 1].value(), {-1}, den);
    }
};

constexpr std::size_t cholesky_offset(std::size_t i) {
    return i % 2 ? i * (i / 2 + 1) : (i / 2) * (i + 1);
}

// A float32 factor can still be live when a retry needs the second
// packed triangle, row scales and two expansion parts per row. Bound
// their combined static storage without changing the public shape.
template <class T, class Matrix>
constexpr auto cholesky_rows(const Matrix &src) {
    using pair = cholesky_pair<T>;
    constexpr auto n =
        std::min(Matrix::static_extent(0), Matrix::static_extent(1));
    constexpr auto row = sizeof(T) + 2 * sizeof(typename pair::part);
    constexpr auto packed = sizeof(pair) + sizeof(T);
    constexpr bool small =
        n <= factorization_stack_bytes / row &&
        cholesky_offset(n) * packed + n * row <= factorization_stack_bytes;
    return core::extents < std::size_t, small ? n : core::dyn > {src.extent(0)};
}

template <class T, class Rows>
constexpr auto cholesky_storage(const Rows &rows) {
    constexpr auto dim = Rows::static_extent(0);
    constexpr auto count = dim == core::dyn ? core::dyn : cholesky_offset(dim);
    return core::make_tensor<T>(
        core::extents<std::size_t, count>{cholesky_offset(rows.extent(0))});
}

template <class calc_t, class T, class Matrix>
constexpr bool cholesky_retry(const Matrix &src, const auto &dst,
                              const auto &entry) {
    using pair = cholesky_pair<T>;
    using index_t = typename Matrix::index_type;
    const auto n = src.extent(0);
    const auto rows = cholesky_rows<T>(src);
    auto tmp = cholesky_storage<pair>(rows);
    auto scale = core::make_tensor<T>(rows);
    // A partial sum of the off-diagonal updates can dwarf both Aij
    // and the final answer. Keep a nonoverlapping expansion until all
    // terms have been added. Each update contributes at most two parts.
    // Reuse the same storage for the diagonal's triangular solve.
    using part = typename pair::part;
    struct slot {
        part terms[2];
    };
    auto scratch = core::make_tensor<slot>(rows);
    const auto at = [&](std::size_t k) -> part & {
        return scratch(k / 2).terms[k % 2];
    };
    const auto z = [&](index_t k) -> T & { return scratch(k).terms[0].value; };
    const auto ld = [&](index_t i, index_t j) -> pair & {
        return tmp(cholesky_offset(i) + j);
    };

    typename pair::template eigen_prefix<index_t, std::same_as<calc_t, float>>
        prefix{};
    const auto read = [&](index_t i, index_t j) {
        return cholesky_value<calc_t, T>(entry(src, i, j));
    };
    // Equilibrate by exact powers of two before splitting products.
    // Normalized diagonals are in [1,4), even for very different scales.
    for (index_t i = 0; i < n; ++i) {
        T d = read(i, i);
        if (!usable_diagonal(d))
            return false;
        scale(i) = 1;
        if constexpr (core::detail::binary_float<T>) {
            if (core::detail::subnormal(d)) {
                d = core::detail::scale_up_64(d);
                scale(i) = T{0x1p-32};
            }
        }
        while (d >= 4) {
            d *= T{0.25};
            scale(i) *= 2;
        }
        while (d < 1) {
            d *= 4;
            scale(i) *= T{0.5};
        }
        // For A = S L D L^T S retain D and the strict lower part of S L D.
        // Delaying division by D keeps exact quotients such as 3072^2 / 9
        // exact even when 3072 / 9 is inexact. Keeping row i in its own
        // units avoids losing small, representable off-diagonal factors.
        for (index_t j = 0; j <= i; ++j) {
            const T a = i == j ? d : read(i, j);
            if (!core::is_finite_value(a))
                return false;
            const pair initial =
                i == j ? pair{d} : pair{a}.normalized().scaled(scale(j));
            pair r = initial;
            std::size_t used = 0;
            // An off-diagonal entry with two predecessors requires
            // at least four rows. Exclude shorter fixed shapes here.
            constexpr auto extent = Matrix::static_extent(0);
            const bool expand =
                (extent == core::dyn || extent >= 4) && i != j && j > 1;
            auto peak = r;
            for (index_t k = 0; k < j; ++k) {
                const auto b = ld(j, k).scaled(scale(j));
                const auto c = i == j ? b : ld(i, k);
                const auto term = pair::update(c, b, ld(k, k));
                if (expand) {
                    if (term.hi != 0 &&
                        (peak.hi == 0 || term.blocks > peak.blocks ||
                         (term.blocks == peak.blocks &&
                          magnitude(term.hi) > magnitude(peak.hi)))) {
                        peak = term;
                    }
                    pair::add(at, used, term.hi, term.blocks);
                    pair::add(at, used, term.lo, term.blocks);
                    r.exact &= term.exact;
                } else {
                    r = r - term;
                }
            }
            // Subtract largest first so leading cancellations expose
            // the smaller parts before rounding to a pair.
            while (used != 0) {
                const auto p = at(--used);
                r = r - pair{p.value, 0, true, p.blocks};
            }
            // Crossing a normalization boundary can change blocks by
            // one even for almost equal magnitudes. Compare them on
            // the same scale before running the bordered correction.
            const auto gap = peak.blocks - r.blocks;
            constexpr T rel = sqrt(std::numeric_limits<T>::epsilon());
            bool proven = r.exact;
            if (!proven &&
                (r.hi == 0 || gap > 1 ||
                 (gap >= 0 && magnitude(r.hi) * (gap ? T{0x1p-256} : T{1}) <
                                  rel * magnitude(peak.hi)))) {
                // The exact numerator also certifies a tiny diagonal's
                // sign. Its quotient may still be rounded, so do not
                // mark the resulting LDL entry exact for later columns.
                typename pair::fraction exact(initial);
                bool possible = true;
                for (index_t k = 0; k < j && possible; ++k) {
                    auto x = ld(i, k);
                    if (i == j)
                        x = x.scaled(scale(i));
                    possible =
                        exact.subtract(x, ld(j, k).scaled(scale(j)), ld(k, k));
                }
                if (possible) {
                    r = exact.value();
                    proven = true;
                } else {
                    const auto element = [&](index_t row, index_t col) {
                        return read(std::max(row, col), std::min(row, col));
                    };
                    auto rem = pair::bordered(i, j, ld, element, prefix);
                    if (!rem && i != j) {
                        rem = pair::combination(i, j, j, ld, scale, element,
                                                at);
                        if (!rem)
                            rem = pair::combination(j, i, j, ld, scale, element,
                                                    at);
                    }
                    if (rem) {
                        r = rem->scaled(scale(j));
                        if (i == j) {
                            // A ratio of consecutive principal minors gives
                            // the pivot in original units. Apply S^-1 on
                            // both sides separately to avoid squaring S.
                            r = r.scaled(scale(i));
                            proven = true;
                        }
                    }
                }
            }
            if (i != j) {
                ld(i, j) = r;
                continue;
            }
            if (!(r.hi > 0 && core::is_finite_value(r.hi))) {
                return false;
            }
            if (proven) {
                ld(i, i) = r;
                continue;
            }
            // Only columns in the triangular solve L^T z = e_i
            // contribute to the propagated second-order rounding error.
            constexpr T eps = std::numeric_limits<T>::epsilon();
            z(i) = 1;
            T bound = 1;
            std::size_t connected = 1;
            for (index_t end = i; end > 0; --end) {
                const index_t k = end - 1;
                T v = 0;
                for (index_t row = k + 1; row <= i; ++row) {
                    const auto x = ld(row, k).scaled(scale(row));
                    const auto &p = ld(k, k);
                    const T l =
                        pair::restore(x.hi / p.hi, 2 * (x.blocks - p.blocks));
                    v -= z(row) * l;
                }
                z(k) = v;
                bound += v * v;
                connected += v != 0;
            }
            if (!(pair::restore(r.hi, 2 * r.blocks) >
                  64 * eps * eps * connected * bound)) {
                return false;
            }
            ld(i, i) = r;
        }
    }
    for (index_t j = 0; j < n; ++j) {
        const T root = sqrt(ld(j, j).hi);
        const int shift = ld(j, j).blocks;
        // An exact positive pivot can still yield a zero diagonal in
        // the requested calculation dtype, even with a wider output.
        using output_t =
            typename std::remove_cvref_t<decltype(dst)>::value_type;
        const auto diagonal = cholesky_value<calc_t, output_t>(
            pair::restore(root * scale(j), shift));
        if (!usable_diagonal(diagonal))
            return false;
        entry(dst, j, j) = diagonal;
        for (index_t i = j + 1; i < n; ++i) {
            const auto &x = ld(i, j);
            const T value = pair::restore(x.hi / root, 2 * x.blocks - shift);
            entry(dst, i, j) = cholesky_value<calc_t, output_t>(value);
            entry(dst, j, i) = 0;
        }
    }
    return true;
}

// Direct row Cholesky for ordinary binary32/64 input. FAST uses the
// requested calculation type. BALANCED widens binary32 before factoring
// and can restart from the stable source if a check is inconclusive.
// Only the unselected triangle of the destination holds temporary bounds.
template <class Calc, class Work, bool Balanced, class Out, class I>
[[nodiscard]] constexpr bool
direct_cholesky(I n, const Out &dst, const auto &entry, const auto &read,
                const auto &work) {
#if defined(__clang__) && __clang_major__ >= 12
#pragma float_control(precise, on)
#endif
    using core::detail::fp_magnitude;
    using mdtensor::ufunc::detail::scalar_sqrt;
    constexpr Work eps = std::numeric_limits<Work>::epsilon();
    constexpr Work limit = sizeof(Calc) == 4 ? 0x1p32 : 0x1p256;
    // Retain room for products even on indefinite inputs. A factor
    // larger than sqrt(Aii) cannot belong to a positive definite row.
    constexpr Work cap = scalar_sqrt(limit);
    constexpr Work rel = 32 * scalar_sqrt(eps);
    const Work tolerance = Balanced ? scalar_sqrt(2 * n * eps) : 4 * n * eps;
    Work peak = 0;
    for (I i = 0; i < n; ++i) {
        const Work aii = read(i, i);
        if (!(aii >= 1 / limit && aii <= limit))
            return false;
        peak = std::max(peak, aii);
        Work squares = 0;
        Work influence = 0;
        I first = 0;
        for (I j = 0; j < i; ++j) {
            const Work aij = read(i, j);
            const auto bits = fp_magnitude(aij);
            if (!bits) {
                // Long zero prefixes cost quadratic work per row. Avoid
                // the extra branch on small fixed-size control matrices.
                if (n > 8 && first == j) {
                    work(i, j) = 0;
                    ++first;
                    continue;
                }
            } else if (bits > fp_magnitude(limit) ||
                       bits < fp_magnitude(1 / limit)) {
                return false;
            }
            Work sum = 0;
            for (I k = first; k < j; ++k) {
                const Work product = static_cast<Work>(work(i, k)) *
                                     static_cast<Work>(work(j, k));
#if defined(REAL_GCC) && REAL_GCC >= 12
                // Preserve the same rounding on both triangle layouts.
                sum += __builtin_assoc_barrier(product);
#if defined(__ASSOCIATIVE_MATH__)
                sum = __builtin_assoc_barrier(sum);
#endif
#else
                sum += product;
#endif
            }
            Work divisor = static_cast<Work>(work(j, j));
            if constexpr (Balanced) {
                // Cauchy-Schwarz bounds the absolute update by the largest
                // diagonal. Distinguish structural zeros from cancellation.
                if (first < j && magnitude(aij - sum) <= rel * peak) {
                    if (aij != 0)
                        return false;
                    for (I k = first; k < j; ++k)
                        if (work(i, k) != 0 && work(j, k) != 0)
                            return false;
                }
            } else {
                // A zero input can acquire a subnormal update that becomes
                // normal after division by a small pivot. Re-evaluate that
                // dot and scale its divisor by the same power of two. The
                // bounds on earlier rows leave room for these shifts.
                constexpr Work floor = std::numeric_limits<Work>::min() / eps;
                if (!bits && first < j && magnitude(sum) <= floor) {
                    constexpr Work scale = sizeof(Work) == 4 ? 0x1p64 : 0x1p256;
                    sum = 0;
                    for (I k = first; k < j; ++k) {
                        const Work u = work(i, k), v = work(j, k);
                        if (u == 0 || v == 0)
                            continue;
                        // Reassociation must not move scaling past u*v.
                        using pair = cholesky_pair<Work>;
                        const Work scaled = pair::rounded(u * scale);
                        const Work term = pair::rounded(scaled * v);
                        // Keep at least a normal ulp even on cancellation.
                        if (magnitude(term) < floor)
                            return false;
                        sum += term;
                    }
                    divisor *= scale;
                }
            }
            const Work delta = aij - sum;
            const Work x = delta / divisor;
            if (magnitude(x) > cap)
                return false;
            if constexpr (!Balanced) {
                // A vanished factor can corrupt subsequent columns.
                if (delta != 0 &&
                    magnitude(x) < std::numeric_limits<Work>::min())
                    return false;
            }
            work(i, j) = x;
            squares += x * x;
            influence += magnitude(x) * static_cast<Work>(entry(dst, j, n - 1));
        }
        const Work pivot = aii - squares;
        if (!(pivot > tolerance * aii))
            return false;
        const Work root = scalar_sqrt(pivot);
        work(i, i) = root;
        // A chain of individually plausible pivots may amplify early
        // rounding enough to hide a singular last row.
        const Work growth = 1 + influence / root;
        if (growth * growth * tolerance >= 1)
            return false;
        if (i + 1 < n)
            entry(dst, i, n - 1) = growth;
    }

    for (I i = 0; i < n; ++i) {
        if constexpr (!std::same_as<Calc, Work>) {
            for (I j = 0; j <= i; ++j)
                entry(dst, i, j) =
                    cholesky_value<Calc, typename Out::value_type>(work(i, j));
        }
        for (I j = 0; j < i; ++j)
            entry(dst, j, i) = 0;
    }
    return true;
}

template <class calc_t, core::Accuracy accuracy, class Src, class Dst>
[[nodiscard]] constexpr bool adaptive_cholesky(const Src &src, const Dst &dst,
                                               const auto &entry) {
    // Early rounding of a factor can reverse the sign of a later pivot,
    // even when that pivot is well outside its local rounding tolerance.
    constexpr bool widen = std::same_as<calc_t, float>;
    using work_t = std::conditional_t<widen, double, calc_t>;
    using output_t = typename Dst::value_type;
    using index_t = typename Src::index_type;
    const index_t n = src.extent(0);

    const auto read = [&](index_t i, index_t j) {
        return detail::cholesky_value<calc_t, work_t>(entry(src, i, j));
    };

    const auto factor = [&](const auto &work) {
#if defined(__clang__) && __clang_major__ >= 12
    // Keep reductions and divisions consistent for either triangle.
#pragma float_control(precise, on)
#endif
        work_t first_diagonal = 0, last_diagonal = 0;
        const auto diagonal = [&](index_t k) -> work_t {
            if (k == 0)
                return first_diagonal;
            if (k + 1 == n - 1)
                return last_diagonal;
            return core::detail::fp_cast<work_t>(entry(dst, k, k + 1));
        };
        // A common column with no prior dependencies contributes
        // Aik*Ajk/Akk. Recompute just this entry from those columns
        // without refactoring an unrelated trailing block.
        using pair = detail::cholesky_pair<work_t>;
        const auto independent = [&](index_t i, index_t j,
                                     work_t aij) -> std::optional<pair> {
            // Check dependencies before building any exact fractions.
            for (index_t k = 1; k < j; ++k) {
                if (work(i, k) == 0 || work(j, k) == 0)
                    continue;
                for (index_t h = 0; h < k; ++h) {
                    if (work(k, h) != 0)
                        return {};
                }
            }
            typename pair::fraction exact(pair{aij}.normalized());
            for (index_t k = 0; k < j; ++k) {
                if (work(i, k) == 0 || work(j, k) == 0)
                    continue;
                const work_t d = diagonal(k);
                const auto original = [&](index_t row) {
                    const work_t x =
                        !widen && d == 1 ? work(row, k) : read(row, k);
                    return pair{x}.normalized();
                };
                if (!exact.subtract(original(i), original(j),
                                    pair{d}.normalized()))
                    return {};
            }
            return exact.value();
        };
        typename pair::template eigen_prefix<index_t, widen> prefix{};
        const auto corrected = [&](index_t i, index_t j,
                                   work_t aij) -> std::optional<work_t> {
            auto rem = independent(i, j, aij);
            if (!rem) {
                rem = pair::bordered(
                    i, j,
                    [&](index_t row, index_t k) {
                        return pair{static_cast<work_t>(work(row, k))};
                    },
                    [&](index_t row, index_t k) {
                        return read(std::max(row, k), std::min(row, k));
                    },
                    prefix);
                if (!rem)
                    return {};
            }
            const work_t value = pair::restore(rem->hi, 2 * rem->blocks);
            if (rem->hi != 0 &&
                detail::magnitude(value) < std::numeric_limits<work_t>::min()) {
                return {};
            }
            return value;
        };
        for (index_t i = 0; i < n; ++i) {
            const work_t aii = read(i, i);
            if (!detail::usable_diagonal(aii))
                return false;
            // A tiny diagonal may lose an entire sum of squares before
            // the pivot or its local tolerance can be evaluated.
            if (aii < std::numeric_limits<work_t>::min()) {
                return detail::cholesky_retry<calc_t, work_t>(src, dst, entry);
            }
            // Keep original diagonals for independent pivots and local
            // error bounds. Row zero and the last column hold growth.
            if (i == 0)
                first_diagonal = aii;
            else if (i + 1 == n - 1)
                last_diagonal = aii;
            else if (i + 1 < n - 1)
                entry(dst, i, i + 1) = core::detail::fp_cast<output_t>(aii);
            index_t first = 0;
            work_t pivot = aii;
            if constexpr (widen) {
                // Store the unscaled columns L(:,k)*D(k) below D. In a
                // Schur update, subtract the products before dividing by
                // the pivot. In particular both products in every leading
                // 2x2 minor of float32 data are exact in double. Rounding
                // L(i,k) first can flip the sign of a later pivot.
                for (index_t j = 0; j < i; ++j) {
                    work(i, j) = read(i, j);
                }
                work(i, i) = aii;
                // A small off-diagonal can be lost when two large
                // updates oppose one another, even in double. Screen
                // using Cauchy-Schwarz on the original diagonals.
                constexpr auto e = std::numeric_limits<work_t>::epsilon();
                const work_t rel =
                    2 * n * e / std::numeric_limits<calc_t>::epsilon();
                const work_t check = aii * rel * rel;
                while (first < i && work(i, first) == 0)
                    ++first;
                for (index_t k = first; k < i; ++k) {
                    work_t x = work(i, k);
                    if (first < k && k > 1 && x * x <= check * diagonal(k)) {
                        work_t weight = 0;
                        for (index_t h = first; h < k; ++h) {
                            weight +=
                                detail::magnitude(work(i, h) * work(k, h)) /
                                work(h, h);
                        }
                        if (weight > 0 &&
                            detail::magnitude(x) <= rel * weight) {
                            const auto rem = corrected(i, k, read(i, k));
                            if (!rem) {
                                return detail::cholesky_retry<calc_t, work_t>(
                                    src, dst, entry);
                            }
                            work(i, k) = x = *rem;
                        }
                    }
                    if (x == 0) {
                        continue;
                    }
                    const work_t d = work(k, k);
                    const work_t inv = 1 / d;
                    for (index_t j = k + 1; j <= i; ++j) {
                        const work_t minor =
                            d * static_cast<work_t>(work(i, j)) -
                            x * static_cast<work_t>(work(j, k));
                        work(i, j) = minor * inv;
                    }
                }
                pivot = work(i, i);
            } else {
                using limits = std::numeric_limits<work_t>;
                constexpr work_t low = sqrt(limits::min());
                constexpr work_t high = sqrt(limits::max());
                const work_t bound = high / static_cast<work_t>(n);
                // Below this scale a flushed product can cost more than
                // one rounding unit in the update.
                constexpr work_t floor = limits::min() / limits::epsilon();
                const work_t tiny = floor * n;
                // Cauchy-Schwarz bounds the absolute sum by sqrt(Aii*Ajj).
                // Every earlier pivot j > 0 passed the test below, hence
                // sqrt(Ajj) <= Ljj / sqrt(min_tol). This cheap prefilter
                // depends only on the two rows, even for disjoint scales.
                constexpr work_t min_tol = sqrt(2 * limits::epsilon());
                const work_t rel = std::max(4 * limits::epsilon() * n,
                                            32 * sqrt(limits::epsilon()));
                const work_t screen = sqrt(aii) * rel;
                const work_t check = screen / sqrt(min_tol);
                for (index_t j = 0; j <= i; ++j) {
                    work_t sum = 0;
                    // An all-zero prefix needs no dot product. Otherwise
                    // start at column zero to keep a fixed loop origin.
                    if (first < j) {
                        for (index_t k = 0; k < j; ++k) {
                            // GCC can contract only the strided triangle
                            // when the contiguous dot product vectorizes.
                            // Keep the same rounding for L and transposed U.
                            const work_t product =
                                static_cast<work_t>(work(i, k)) *
                                static_cast<work_t>(work(j, k));
#if defined(REAL_GCC) && REAL_GCC >= 12
                            sum += __builtin_assoc_barrier(product);
#if defined(__ASSOCIATIVE_MATH__)
                            sum = __builtin_assoc_barrier(sum);
#endif
#else
                            sum += product;
#endif
                        }
                    }
                    if (i != j) {
                        const work_t aij = read(i, j);
                        if (core::detail::subnormal(aij)) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        const work_t root = work(j, j);
                        // Keep the subtraction in range for constant
                        // evaluation.
                        if (!(detail::magnitude(aij) <= limits::max() / 2)) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        work_t delta = aij - sum;
                        const work_t size = detail::magnitude(delta);
                        // max(Aii, Ajj) bounds their geometric mean without
                        // an extra square root per off-diagonal entry.
                        if (first < j &&
                            (size <= tiny ||
                             (size <= check * root &&
                              size <= rel * std::max(aii, diagonal(j))))) {
                            work_t weight = 0;
                            for (index_t k = first; k < j; ++k) {
                                const work_t u = work(i, k), v = work(j, k);
                                if (u == 0 || v == 0)
                                    continue;
                                const work_t term = detail::magnitude(u * v);
                                // Even a product rounded to zero can matter
                                // after division by a small diagonal.
                                if (size <= tiny && term < floor) {
                                    return detail::cholesky_retry<calc_t,
                                                                  work_t>(
                                        src, dst, entry);
                                }
                                weight += term;
                            }
                            if (weight > 0 && size <= rel * weight) {
                                const auto rem = corrected(i, j, aij);
                                if (!rem) {
                                    return detail::cholesky_retry<calc_t,
                                                                  work_t>(
                                        src, dst, entry);
                                }
                                delta = *rem;
                            }
                        }
                        // Keep squares and sums of up to n products in range.
                        if (detail::magnitude(delta) > bound * root) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        const work_t x = delta / root;
                        // A small, normal factor is harmless if its square
                        // is negligible relative to this diagonal.
                        if (delta != 0 && detail::magnitude(x) < low &&
                            (aii <= tiny ||
                             detail::magnitude(x) < limits::min())) {
                            return detail::cholesky_retry<calc_t, work_t>(
                                src, dst, entry);
                        }
                        work(i, j) = x;
                        if (first == j && x == 0)
                            ++first;
                    } else {
                        pivot -= sum;
                    }
                }
            }

            // The fast estimate only decides whether to retry. Never
            // patch a diagonal while retaining inaccurate off-diagonals.
            constexpr auto eps = std::numeric_limits<work_t>::epsilon();
            if (!core::is_finite_value(pivot)) {
                return false;
            }
            const work_t tol = sqrt(2 * (i + 1) * eps);
            if (i != 0 && pivot <= tol * aii) {
                return detail::cholesky_retry<calc_t, work_t>(src, dst, entry);
            }

            // Bound the absolute influence of all earlier columns.
            // Contributions along different paths can reinforce each
            // other, so sum their magnitudes before squaring the bound.
            const work_t root = sqrt(pivot);
            const work_t inv_root = 1 / root;
            work_t growth = 1;
            for (index_t k = first; k < i; ++k) {
                const work_t x = work(i, k);
                growth += detail::magnitude(x) * inv_root *
                          static_cast<work_t>(entry(dst, k, n - 1));
            }
            if (growth * growth * tol >= 1) {
                // Opposite paths can cancel on well-conditioned dense
                // inputs. Refine this bound with row i of F^-1 diag(F)
                // for the current triangular factor F. Row zero of the
                // unused triangle is free once its estimate has been read.
                work_t coeff = inv_root;
                growth = 1;
                for (index_t j = i; j > 0; --j) {
                    for (index_t k = 0; k < j; ++k) {
                        auto &z = entry(dst, 0, k + 1);
                        const work_t prior = j == i ? 0 : z;
                        z = static_cast<output_t>(prior - coeff * work(j, k));
                    }
                    const index_t k = j - 1;
                    work_t term = entry(dst, 0, k + 1);
                    work_t diag = work(k, k);
                    if constexpr (widen) {
                        diag = sqrt(diag);
                        term /= diag;
                    }
                    growth += detail::magnitude(term);
                    if (growth * growth * tol >= 1) {
                        return detail::cholesky_retry<calc_t, work_t>(src, dst,
                                                                      entry);
                    }
                    coeff = term / diag;
                }
            }
            if (i + 1 < n) {
                // Reuse the unselected triangle. The widened path stores
                // L_ik * sqrt(D_k), so absorb 1 / sqrt(D_k) here.
                entry(dst, i, n - 1) =
                    static_cast<calc_t>(widen ? growth * inv_root : growth);
            }
            if constexpr (!widen) {
                work(i, i) = root;
            }
        }

        // Round only the final factor, even for a wider supplied output.
        for (index_t j = 0; j < n; ++j) {
            if constexpr (widen) {
                const auto scale = sqrt(static_cast<work_t>(work(j, j)));
                const auto diagonal =
                    detail::cholesky_value<calc_t, output_t>(scale);
                if (!detail::usable_diagonal(diagonal))
                    return false;
                entry(dst, j, j) = diagonal;
                for (index_t i = j + 1; i < n; ++i) {
                    const work_t value =
                        static_cast<work_t>(work(i, j)) / scale;
                    entry(dst, i, j) =
                        detail::cholesky_value<calc_t, output_t>(value);
                }
            }
            for (index_t i = j + 1; i < n; ++i) {
                entry(dst, j, i) = 0;
            }
        }
        return true;
    };

    const auto run = [&](const auto &work) {
        if constexpr (accuracy == core::Accuracy::BALANCED &&
                      core::detail::binary_float<calc_t>) {
            if (direct_cholesky<calc_t, work_t, true>(n, dst, entry, read,
                                                      work))
                return true;
        }
        return factor(work);
    };

    if constexpr (widen && std::same_as<output_t, float>) {
        // Only a narrow destination needs separate storage. Pack one
        // triangle and retain static storage for small known dimensions.
        auto tmp = detail::cholesky_storage<work_t>(
            detail::cholesky_rows<work_t>(src));
        return run([&](index_t i, index_t j) -> work_t & {
            return tmp(detail::cholesky_offset(i) + j);
        });
    } else {
        return run([&](index_t i, index_t j) -> output_t & {
            return entry(dst, i, j);
        });
    }
}

} // namespace detail

namespace ufunc {

template <bool upper, core::floating_c calc_t,
          core::Accuracy accuracy = core::Policy<>::accuracy>
[[nodiscard]] constexpr bool cholesky_ufunc(auto &&in, auto &&out) {
    const auto src = core::to_const_mdspan(std::forward<decltype(in)>(in));
    const auto dst = core::to_output_mdspan(std::forward<decltype(out)>(out));

    using index_t = typename decltype(src)::index_type;
    // Traverse either triangle as a lower factor.
    const auto entry = [](const auto &matrix, index_t i,
                          index_t j) -> decltype(auto) {
        return upper ? matrix(j, i) : matrix(i, j);
    };

    if constexpr (accuracy == core::Accuracy::FAST &&
                  core::detail::binary_float<calc_t>) {
        // Do not instantiate the extended precision arithmetic for FAST.
        return detail::direct_cholesky<calc_t, calc_t, false>(
            src.extent(0), dst, entry,
            [&](index_t i, index_t j) {
                return core::detail::fp_cast<calc_t>(entry(src, i, j));
            },
            [&](index_t i, index_t j) -> decltype(auto) {
                return entry(dst, i, j);
            });
    } else {
        return detail::adaptive_cholesky<calc_t, accuracy>(src, dst, entry);
    }
}

} // namespace ufunc

template <typename dtype = void, core::policy_c P,
          typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(P, auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    const auto in_mds = core::to_const_mdspan(std::forward<decltype(in)>(in));
    detail::check_square(in_mds);

    using calc_t = detail::factorization_type_t<dtype, decltype(in_mds)>;

    auto out_md = core::resolve_output_like<calc_t>(
        core::forward_output<out_t>(out), in_mds);
    auto valid = core::make_broadcasted_tensor<bool>(
        std::index_sequence<2>{}, core::extents<std::uint8_t>{}, in_mds);

    const auto run_batch = [&]<bool upper_v>() {
        using In = decltype(in_mds);
        using T = typename In::value_type;
        constexpr auto policy = core::alias_mode_v<out_t>;
        const auto factor = [&](const auto &matrix) {
            core::batch<P::backend, core::AliasMode::NO_ALIAS>(
                [](auto &&src, auto &&dst, auto &&ok) {
                    ok = ufunc::cholesky_ufunc<upper_v, calc_t, P::accuracy>(
                        src, dst);
                },
                std::index_sequence<2, 2, 0>{},
                std::integer_sequence<bool, true, false, false>{}, matrix,
                out_md, core::detail::scratch_output{valid});
        };

        // A factorization retry must see the same triangle. Copy all
        // batches before the first write, including for shifted overlap.
        // The other triangle may be uninitialized or inaccessible.
        if constexpr (core::detail::direct_view<In> &&
                      policy != core::AliasMode::ALWAYS_COPY) {
            if constexpr (policy == core::AliasMode::NO_ALIAS) {
                return factor(in_mds);
            } else if (!core::detail::may_alias<false>(
                           in_mds, core::to_mdspan(out_md))) {
                return factor(in_mds);
            }
        }
        if (in_mds.empty())
            return factor(in_mds);

        core::detail::with_snapshot_storage<T, true>(
            in_mds.extents(), [&](T *data) {
                const core::mdspan<T, typename In::extents_type> tmp(
                    data, in_mds.extents());
                core::detail::batch_impl_native<In::rank() - 2, false>(
                    [](const auto &src, const auto &dst) {
                        using index_t = typename In::index_type;
                        for (index_t i = 0; i < src.extent(0); ++i) {
                            for (index_t j = 0; j <= i; ++j) {
                                if constexpr (upper_v)
                                    core::detail::snapshot_element(src(j, i),
                                                                   dst(j, i));
                                else
                                    core::detail::snapshot_element(src(i, j),
                                                                   dst(i, j));
                            }
                        }
                    },
                    in_mds, tmp);
                factor(core::to_const_mdspan(tmp));
            });
    };

    if (upper) {
        run_batch.template operator()<true>();

    } else {
        run_batch.template operator()<false>();
    }

    return std::pair{std::move(out_md), std::move(valid)};
}

template <typename dtype = void, typename out_t = std::nullopt_t>
[[nodiscard]] constexpr auto cholesky(auto &&in, const bool upper = false,
                                      out_t &&out = out_t{std::nullopt})
    requires detail::square_call_c<dtype, decltype(in), out_t>
{
    return mdtensor::linalg::cholesky<dtype>(exec::default_policy,
                                             std::forward<decltype(in)>(in),
                                             upper, std::forward<out_t>(out));
}

} // namespace mdtensor::linalg
