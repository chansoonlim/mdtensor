#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure NumPy discrepancies, valid-input rejections and latency independently.

Run policy_comparison.sh from the repository root. Each JSONL row describes a
single dtype, order, operation, input family and policy. Timings describe
different interfaces (C++ with preallocated output and NumPy from Python).
They are diagnostics. Numerical checks run outside the timed loops.
"""

import argparse
import ctypes as ct
import json
import os
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

OPERATIONS = dict(solve=np.linalg.solve, inv=np.linalg.inv,
                  cholesky=np.linalg.cholesky, matmul=np.matmul,
                  matvec=np.matmul, vecmat=np.matmul,
                  dot=np.dot, norm=np.linalg.norm, sum=np.sum)
MODES = ("fast", "balanced", "accurate")


def cases(rng, dtype, n, count):
    """Every solve has an exactly representable dyadic solution."""
    low = np.tril(rng.integers(-4, 5, (count, n, n)).astype(dtype) / 32, -1)
    i = np.arange(n)
    low[:, i, i] = 1 + rng.integers(0, 17, (count, n)).astype(dtype) / 16
    a = low @ low.transpose(0, 2, 1)
    x = (rng.integers(1, 17, (count, n)) * rng.choice([-1, 1], (count, n)))
    x = x.astype(dtype) / 8
    # Zeros in a known dyadic factor may require cancellation recovery.
    # Report them separately from dense, ordinary inputs.
    yield "cholesky", "known_factor", (a,), low
    # Perturb the diagonal before forming the other fixtures. Otherwise
    # dyadic Cholesky factors can make *all* substitutions exact.
    a = a + np.eye(n, dtype=dtype) / 8
    b = (a @ x[..., None])[..., 0]
    for label, step in (("ordinary", 1), ("pivoted", -1)):
        # Reverse equations, preserving the known solution and condition.
        lhs = np.ascontiguousarray(a[:, ::step])
        rhs = np.ascontiguousarray(b[:, ::step])
        yield "solve", label, (lhs, rhs), x
        yield "inv", label, (lhs,), None

    # Well-conditioned range controls. Losing the first component of x
    # must fail even though its contribution to the vector norm is tiny.
    power = 300 if dtype == np.float64 else 50
    eye = np.repeat(np.eye(n, dtype=dtype)[None, ...], count, axis=0)
    rhs = x.copy()
    rhs[:, 0] = np.ldexp(1., -power)
    yield "solve", "range", (eye, rhs), rhs
    yield "inv", "range", (np.ldexp(eye, power),), np.ldexp(eye, -power)

    def random(*shape):
        return rng.uniform(-1, 1, (count, *shape)).astype(dtype)

    left, right = random(n, n), random(n, n)
    u, v = random(n), random(n)
    # Symmetric and strictly diagonally dominant, with positive diagonal.
    dense = np.eye(n, dtype=dtype) + (left + left.transpose(0, 2, 1)) / (4 * n)
    yield "cholesky", "ordinary", (dense,), None
    yield "matmul", "ordinary", (left, right), None
    yield "matvec", "ordinary", (left, v), None
    yield "vecmat", "ordinary", (u, right), None
    yield "dot", "ordinary", (u, v), None
    yield "norm", "ordinary", (random(n),), None
    if n == 6:  # One fixed long row, independent of the system order.
        yield "sum", "ordinary", (random(1025),), None


def check(operation, inputs, expected, result, exact):
    """Check accepted cases, with references independent of mdtensor."""
    if not np.isfinite(result).all():
        raise AssertionError("nonfinite success")
    n = inputs[0].shape[-1]
    eps = np.finfo(expected.dtype).eps
    y = result.astype(np.float64)
    ref = expected.astype(np.float64)
    err = np.abs(y - ref)
    # Keep absolute error when the reference is zero. For reductions with
    # cancellation also use a bound based on the absolute products.
    scale = np.abs(ref)
    a = inputs[0].astype(np.float64)
    if operation in ("matmul", "matvec", "vecmat"):
        b = np.abs(inputs[1].astype(np.float64))
        if operation == "matvec":
            scale = (np.abs(a) @ b[..., None])[..., 0]
        elif operation == "vecmat":
            scale = (np.abs(a[:, None, :]) @ b)[:, 0, :]
        else:
            scale = np.abs(a) @ b
    elif operation == "dot":
        scale = np.abs(a * inputs[1]).sum(axis=1)
    elif operation == "sum":
        scale = np.abs(a).sum(axis=1)
    else:
        scale = scale.max(axis=tuple(range(1, y.ndim)), keepdims=True)
    factor = 64 if operation == "sum" else 32 * n
    if np.any(err > (factor * eps) * scale):
        raise AssertionError(f"NumPy discrepancy, max abs = {err.max()}")
    # Normalize by max |NumPy| per case, guarding cancellation near zero.
    def peak(z):
        return z.reshape(len(z), -1).max(axis=1)

    denom = np.maximum(peak(np.abs(ref)), eps * peak(scale))
    relative = peak(err) / np.where(denom == 0, 1., denom)
    metrics = dict(max_absolute_error=float(err.max()),
                   max_relative_error=float(relative.max()))
    if exact is not None:
        delta = np.abs(y - exact)
        # Guard zero entries in a lower factor against harmless roundoff
        # while checking each nonzero component, including 2^-300.
        units = np.where(exact == 0, 1., np.abs(exact))
        if np.any(delta > factor * eps * units):
            raise AssertionError(f"known solution mismatch, max abs = {delta.max()}")
        metrics["max_known_relative_error"] = float((delta / units).max())
    if operation == "cholesky":
        residual = np.abs(y @ y.transpose(0, 2, 1) - a).max()
        if np.triu(y, 1).any() or not residual <= factor * eps * np.abs(a).max():
            raise AssertionError(f"Cholesky factor mismatch {residual}")
        metrics["max_reconstruction_error"] = float(residual)
    if operation == "solve":
        rhs = inputs[1].astype(np.float64)
        residual = np.abs((a @ y[..., None])[..., 0] - rhs)
        units = (np.abs(a) @ np.abs(y[..., None]))[..., 0] + np.abs(rhs)
        if np.any(residual > factor * eps * units):
            raise AssertionError("solve backward error")
        metrics["max_backward_error"] = float(
            (residual / np.where(units == 0, 1., units)).max())
    if operation == "inv":
        identity = np.eye(n)
        residual = max(np.abs(a @ y - identity).max(),
                       np.abs(y @ a - identity).max())
        if not residual <= factor * eps:
            raise AssertionError(f"inverse residual {residual}")
        metrics["max_identity_error"] = float(residual)
    return metrics


def compare(run, operation, family, args, exact, n, repeat):
    dtype = args[0].dtype
    count = len(args[0])
    # Preconstruct the same individual views for every NumPy repetition.
    data = list(zip(*args))
    fn = OPERATIONS[operation]
    expected = np.asarray([fn(*sample) for sample in data])
    if expected.dtype != dtype or any(a.dtype != dtype or not a.flags.c_contiguous
                                      for a in args):
        raise AssertionError("incompatible driver buffers")
    check(operation, args, expected, expected, exact)
    numpy_times = []
    for _ in range(repeat):
        start = perf_counter_ns()
        for sample in data:
            fn(*sample)
        numpy_times.append((perf_counter_ns() - start) / count)

    buffers = [a.ctypes.data for a in args]
    if len(args) == 1:
        buffers.append(None)
    for policy in MODES:
        def evaluate():
            out = np.full_like(expected, np.nan, order="C")
            flags = np.full(count, 255, dtype=np.uint8)
            elapsed = run(dtype.itemsize * 8, n, policy.encode(),
                          operation.encode(), count, *buffers,
                          out.ctypes.data, flags.ctypes.data)
            if not np.isfinite(elapsed) or elapsed < 0 or (flags > 1).any():
                raise AssertionError("invalid C++ driver result")
            return out, flags.astype(bool), elapsed

        # Count rejections before measuring. Never time just the survivors.
        out, accepted, _ = evaluate()
        rejected = int(count - accepted.sum())
        if rejected and (family != "range" or policy != "fast"):
            raise AssertionError(f"{policy} rejected {rejected} valid inputs")
        metrics = dict(max_absolute_error=None, max_relative_error=None)
        if accepted.any():
            metrics = check(operation, tuple(a[accepted] for a in args),
                            expected[accepted], out[accepted],
                            None if exact is None else exact[accepted])
        timings = []
        if rejected == 0:
            for _ in range(repeat):
                out, accepted, elapsed = evaluate()
                if not accepted.all():
                    raise AssertionError("rejection during timing")
                check(operation, args, expected, out, exact)
                timings.append(elapsed)
        yield dict(operation=operation, case=family, policy=policy,
                   dtype=dtype.name, order=args[0].shape[-1],
                   valid_inputs=count, rejected=rejected,
                   rejection_rate=rejected / count, **metrics,
                   cpp_ns_per_call=median(timings) if timings else None,
                   numpy_ns_per_call=median(numpy_times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=317)
    opts = parser.parse_args()
    if min(opts.trials, opts.repetitions) < 1 or opts.seed < 0:
        parser.error("positive trials and repetitions, nonnegative seed required")
    run = ct.CDLL(str(opts.library.resolve())).run_policy
    run.argtypes = ([ct.c_int, ct.c_int, ct.c_char_p, ct.c_char_p, ct.c_size_t]
                    + [ct.c_void_p] * 4)
    run.restype = ct.c_double
    meta = dict(seed=opts.seed, numpy=np.__version__, machine=platform.machine(),
                compiler=os.getenv("MDTENSOR_COMPILER"),
                flags=os.getenv("MDTENSOR_BENCHMARK_FLAGS"),
                repetitions=opts.repetitions)
    rng = np.random.default_rng(opts.seed)
    for dtype in (np.float32, np.float64):
        for n in (6, 7):
            for op, case, args, exact in cases(rng, dtype, n, opts.trials):
                try:
                    for row in compare(run, op, case, args, exact, n, opts.repetitions):
                        print(json.dumps({**meta, **row}, allow_nan=False))
                except Exception as error:
                    raise RuntimeError(
                        f"seed={opts.seed} {dtype.__name__} {n=} {op=} {case=}"
                    ) from error


if __name__ == "__main__":
    main()
