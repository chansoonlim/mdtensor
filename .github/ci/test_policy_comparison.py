# SPDX-License-Identifier: Apache-2.0
"""Negative controls for the policy comparison driver."""
import ctypes as ct
import unittest

import numpy as np

from policy_comparison import OPERATIONS, cases, check, compare


class PolicyComparison(unittest.TestCase):
    def test_lost_component_and_nonfinite_success(self):
        a = np.eye(2)[None, ...]
        b = np.array([[2.**-300, 1.]])
        for bad in (0., np.nan, np.inf):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                check("solve", (a, b), b, np.array([[bad, 1.]]), b)

    def test_zero_reference_uses_product_scale(self):
        a, b = np.array([[1., 1.]]), np.array([[1., -1.]])
        zero = np.zeros(1)
        observed = np.array([np.finfo(float).eps])
        metrics = check("dot", (a, b), zero, observed, None)
        self.assertEqual(metrics["max_relative_error"], .5)

    def test_ordinary_workloads_and_known_factors(self):
        rng = np.random.default_rng(41)
        for dtype in (np.float32, np.float64):
            workloads = list(cases(rng, dtype, 6, 3))
            ordinary = {op for op, family, *_ in workloads if family == "ordinary"}
            self.assertEqual(ordinary, set(OPERATIONS))
            families = {family for op, family, *_ in workloads if op == "cholesky"}
            self.assertEqual(families, {"ordinary", "known_factor"})
            for op, family, args, exact in workloads:
                with self.subTest(op=op, family=family, dtype=dtype):
                    ref = np.asarray([OPERATIONS[op](*data) for data in zip(*args)])
                    self.assertEqual(ref.dtype, dtype)
                    check(op, args, ref, ref, exact)

    def test_rejection_is_never_a_timing_sample(self):
        def reject(bits, order, mode, op, count, a, b, out, flags):
            ct.memset(flags, 0, count)
            return 0.01

        a = np.eye(6)[None, ...]
        rows = compare(reject, "inv", "range", (a,), a, 6, 1)
        fast = next(rows)
        self.assertEqual(fast["rejection_rate"], 1.)
        self.assertIsNone(fast["cpp_ns_per_call"])
        self.assertIsNone(fast["max_relative_error"])
        with self.assertRaisesRegex(AssertionError, "balanced rejected"):
            next(rows)
        with self.assertRaisesRegex(AssertionError, "fast rejected"):
            next(compare(reject, "inv", "ordinary", (a,), a, 6, 1))
