#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare the compiled C++ kernels with an independent NumPy installation."""

import argparse
import ctypes as ct
from pathlib import Path

import numpy as np


def check_sums(lib, trials, seed):
    rng = np.random.default_rng(seed)
    fn = lib.sums
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
    fn.restype = None
    shapes = [(1, 1, 3, 3), (1, 2, 2, 3), (1, 3, 3, 3), (2, 2, 3, 4),
              (2, 2, 2, 12), (3, 4, 3, 13), (2, 3, 23, 131), (2, 2, 2, 2049)]
    values = np.array([0, 0, 1, 1, 2**24, -(2**24)], dtype=np.float32)

    def layout(shape, dtype):
        strides = [0] * 4
        span = 1
        for i in rng.permutation(4):
            strides[i] = span
            span = span * shape[i] + int(rng.random() < 0.25)
        buf = np.empty(span, dtype=dtype)
        array = np.ndarray(shape, dtype, buf, strides=tuple(s * buf.itemsize for s in strides))
        return array, [*shape, *strides]

    checked = 0
    for mode, axes in enumerate([None, (1, 2, 3), (0, 2, 3)]):
        for shape in shapes:
            for case in range(trials):
                mask_shape = tuple(np.where(rng.random(4) < 0.3, 1, shape))
                x, xlayout = layout(shape, np.float32)
                w, wlayout = layout(mask_shape, np.bool_)
                x[...] = rng.choice(values, size=shape)
                w[...] = rng.random(mask_shape) > 0.1
                spec = np.array(xlayout + wlayout, dtype=np.intc)
                expected = np.atleast_1d(np.sum(x, axis=axes, where=w))
                out = np.full(expected.shape, np.nan, dtype=x.dtype)
                fn(x.ctypes.data, w.ctypes.data, spec.ctypes.data, mode, out.ctypes.data)
                if not np.array_equal(expected, out):
                    raise AssertionError(f"{seed=} {case=} {axes=} {spec=} {expected=} {out=}")
                checked += out.size
    print(f"Masked sum outputs checked: {checked}", flush=True)


def check_divide(dtype, fn):
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]
    fn.restype = None
    limits = np.finfo(dtype)
    d = np.arange(1, 4097, dtype=dtype) / dtype(4096)
    d = np.append(d, dtype(limits.tiny / dtype(4)))
    x = np.empty((d.size, 513), dtype=dtype)
    x[:, ::2] = (limits.max * d)[:, None]
    x[:, 1::2] = -x[:, ::2][:, :-1]
    x[-1] = np.resize(np.array([limits.tiny, -limits.tiny, 0], dtype=dtype), x.shape[1])
    expected = x / d[:, None]
    out = np.full_like(x, np.nan)
    fn(x.ctypes.data, d.ctypes.data, *x.shape, out.ctypes.data)
    np.testing.assert_array_equal(np.isfinite(out), np.isfinite(expected))
    np.testing.assert_allclose(out, expected, rtol=2 * limits.eps, atol=0)
    print(f"{x.dtype} broadcast quotients checked: {x.size}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--trials", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=317)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    print(f"NumPy {np.__version__}, seed {args.seed}, trials {args.trials}", flush=True)
    library = ct.CDLL(str(args.library.resolve()))
    check_divide(np.float32, library.ratios32)
    check_divide(np.float64, library.ratios64)
    check_sums(library, args.trials, args.seed)
