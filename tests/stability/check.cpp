// SPDX-License-Identifier: Apache-2.0
// Compile and link this driver with strict arithmetic and LTO disabled.
#include "kernel.hpp"
#include "reference.hpp"

#include <charconv>
#include <cstdio>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string_view>

namespace {

struct System {
    Mat3 a{};
    Vec3 x{}, b{};
};

// All products and sums are exact dyadic rationals. Diagonal dominance
// gives ||inv(A)||_inf <= 1 and ||A||_inf <= 6. Keep RHS and solution
// entries normal even at k = -1022.
System generate(std::mt19937 &rng) {
    const auto sign = [&] { return rng() % 2 ? 1. : -1.; };
    for (;;) {
        System s;
        for (auto &v : s.x) {
            const double direction = sign();
            v = direction * (8 + rng() % 19) / 8.;
        }
        bool keep = true;
        for (unsigned i = 0; i < 3; ++i) {
            double off = 0;
            for (unsigned j = 0; j < 3; ++j) {
                if (i == j)
                    continue;
                const double direction = sign();
                s.a[i][j] = direction * (1 + rng() % 8) / 8.;
                off += std::abs(s.a[i][j]);
            }
            s.a[i][i] = 1. + off + (rng() % 9) / 8.;
            for (unsigned j = 0; j < 3; ++j)
                s.b[i] += s.a[i][j] * s.x[j];
            keep &= std::abs(s.b[i]) >= 1;
        }
        if (keep)
            return s;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
constexpr unsigned modes[]{0, 0x40, 0x8000, 0x8040};
struct Environment {
    unsigned saved = __builtin_ia32_stmxcsr();
    unsigned clean = saved & ~0x8040u;
    Environment() { __builtin_ia32_ldmxcsr(clean); }
    ~Environment() { __builtin_ia32_ldmxcsr(saved); }

    bool call(unsigned mode, auto kernel) const {
        __builtin_ia32_ldmxcsr(clean | mode);
        const bool ok = kernel();
        const unsigned observed = __builtin_ia32_stmxcsr();
        __builtin_ia32_ldmxcsr(clean);
        if ((observed & 0x8040u) != mode)
            throw std::runtime_error("kernel changed FTZ or DAZ");
        return ok;
    }
};
#else
constexpr unsigned modes[]{0};
struct Environment {
    bool call(unsigned, auto kernel) const { return kernel(); }
};
#endif

// Negative controls guard against accidentally passing NaNs, a vanished
// component, or a zero inverse through the error estimator.
void check_reference() {
    const Mat3 eye{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    const Vec3 x{1, 2, 3};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Vec3 other{1, 1, 3};
    const auto fe = reference::solve(eye, x, other, x, 0);
    const auto be = reference::solve(eye, other, x, x, 0);
    if (fe.forward != 1 || fe.backward != 0 || be.forward != 0 ||
        be.backward < .33L || be.backward > .34L ||
        !reference::solve(eye, x, x, x, 0).within(0) ||
        reference::solve(eye, x, x, Vec3{1, 0, 3}, 0).within(1e-9L) ||
        reference::solve(eye, x, x, Vec3{nan, 2, 3}, 0).within(1e-9L) ||
        reference::inverse(eye, eye, 0) != 0 ||
        reference::inverse(eye, Mat3{}, 0) != 1)
        throw std::runtime_error("invalid reference calculation");
}

// The last equations are independent or consume the small solution.
// The opposite coupling also checks cancellation of two large terms.
void check_mixed(const Environment &env) {
    constexpr double t = 0x1p-1022;
    using V = std::array<double, 4>;
    for (double h : {2., 0x1p900, 0x1p1022}) {
        for (int direction : {-1, 0, 1}) {
            const double p = direction < 0 ? .125 : 0.;
            const double q = direction > 0 ? .125 : 0.;
            const std::array<V, 4> a{{{1, -.75, p, -p}, {-.5, 1, 0, 0},
                                      {q, q, 1, 0}, {0, 0, 0, 1}}};
            const V b{1.75 * t, -1.5 * t, h, h};
            for (auto mode : modes) {
                V x{};
                const bool ok =
                    env.call(mode, [&] { return solve_system(a, b, x); });
                const auto err = reference::solve(a, b, V{t, -t, h, h}, x, 0);
                if (!ok || !(err.forward <= 1e-10L)) {
                    std::fprintf(stderr, "mixed h=%a direction=%d mode=%04x\n",
                                 h, direction, mode);
                    throw std::runtime_error("mixed-scale solve failed");
                }
            }
        }
    }
}

unsigned number(std::string_view arg) {
    unsigned result{};
    const auto end = arg.data() + arg.size();
    const auto parsed = std::from_chars(arg.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("expected an unsigned integer");
    return result;
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    const auto count = number(argv[1]);
    const auto seed = number(argv[2]);
    if (count == 0)
        return 2;
    const Environment env{};
    check_reference();
    check_mixed(env);
    std::mt19937 rng(seed);
    std::size_t wrong = 0, rejected = 0;
    const auto fail = [&](const char *op, int k, unsigned mode, unsigned id,
                          bool accepted) {
        if (wrong + rejected < 8)
            std::fprintf(stderr, "%s seed=%u case=%u k=%d mode=%04x %s\n",
                         op, seed, id, k, mode, accepted ? "wrong" : "rejected");
        if (accepted)
            ++wrong;
        else
            ++rejected;
    };
    for (unsigned id = 0; id < count; ++id) {
        const System s = generate(rng);
        for (int k : {0, -1010, -1020, -1021, -1022}) {
            Vec3 b{};
            for (unsigned i = 0; i < 3; ++i)
                b[i] = std::ldexp(s.b[i], k);
            for (auto mode : modes) {
                const auto check = [&](const char *name, auto solve) {
                    Vec3 out{};
                    const bool ok = env.call(mode, [&] {
                        return solve(s.a, b, out);
                    });
                    if (!ok || !reference::solve(s.a, s.b, s.x, out, k)
                                    .within(1e-9L))
                        fail(name, k, mode, id, ok);
                };
                check("solve", solve_system<3>);
                // The ordinary entry point and explicit BALANCED must both
                // recover valid solutions outside the FAST working range.
                check("solve/balanced", solve_system<3, Variant::balanced>);
                check("solve/accurate", solve_system<3, Variant::accurate>);
                if (k == 0)
                    check("solve/fast", solve_system<3, Variant::fast>);
            }
        }
        // max |Aij| <= 4, so all scaled coefficients remain finite.
        for (int k : {0, 1021}) {
            Mat3 a = s.a;
            for (auto &row : a)
                for (double &v : row)
                    v = std::ldexp(v, k);
            for (auto mode : modes) {
                const auto check = [&](const char *name, auto inv) {
                    Mat3 out{};
                    const bool ok = env.call(mode, [&] { return inv(a, out); });
                    if (!ok || !(reference::inverse(s.a, out, k) <= 1e-12L))
                        fail(name, k, mode, id, ok);
                };
                check("inv", inverse3<>);
                check("inv/balanced", inverse3<Variant::balanced>);
                check("inv/accurate", inverse3<Variant::accurate>);
                if (k == 0)
                    check("inv/fast", inverse3<Variant::fast>);
            }
        }
    }
    std::printf("seed=%u systems=%u modes=%zu wrong=%zu rejected=%zu\n",
                seed, count, std::size(modes), wrong, rejected);
    return wrong || rejected;
}
