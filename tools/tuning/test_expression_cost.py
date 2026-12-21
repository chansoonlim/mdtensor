# SPDX-License-Identifier: Apache-2.0
"""Paired expression ranking, independent validation and bad inputs."""

import json
import unittest

from expression_cost import AUTO, select_candidate, validate_candidate


DIRECT = ("direct", "openmp", 4)
PREPARED = ("prepared", "openmp", 4)
FUSED = ("fused", "simd", 1)


class ExpressionCosts(unittest.TestCase):
    def test_reject_invalid_costs_and_mismatched_seeds(self):
        for bad in ([], [1, 2], [1, 2, 3, 4], [1, 2, True], [1, 2, "3"],
                    [1, 2, 0], [1, 2, -1], [1, 2, float("inf")],
                    [1, 2, float("nan")], None, {1, 2, 3}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_candidate([3] * 3, bad)
            with self.assertRaises(ValueError):
                select_candidate({AUTO: [3] * 3, DIRECT: bad})
        for plain, chosen in ((1e-280, 1e280), (1e280, 1e-280), (1e-308, 1.5)):
            with self.assertRaises(ValueError):
                validate_candidate([plain] * 4, [chosen] * 4)

    def test_check_keys_and_gain(self):
        for bad in ("direct", ("direct", "simd"), ("other", "simd", 1),
                    ("fused", "simd", True), ("prepared", "openmp", 1),
                    ("auto", "auto", False), ("direct", "native", 0),
                    ("fused", "unknown", 1), ("fused", "simd", 4)):
            with self.subTest(key=bad), self.assertRaises(ValueError):
                select_candidate({bad: [1] * 3, AUTO: [2] * 3})
        with self.assertRaises(ValueError):
            select_candidate({DIRECT: [1] * 3})
        for gain in (True, -0.1, 1.1, float("nan"), None):
            with self.assertRaises(ValueError):
                select_candidate({AUTO: [2] * 3}, min_gain=gain)
            with self.assertRaises(ValueError):
                validate_candidate([2] * 3, [1] * 3, min_gain=gain)

    def test_no_competitive_candidate(self):
        for sample in ({AUTO: [100] * 3},
                       {AUTO: [100] * 3, DIRECT: [98] * 3, PREPARED: [99] * 3}):
            winner, report = select_candidate(sample)
            self.assertIsNone(winner)
            self.assertEqual(report["chosen_ns"], 100)
            self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))

    def test_rank_within_seed_before_aggregating(self):
        # The lower unpaired median belongs to Prepared, which actually
        # loses four of the five same-seed comparisons.
        a = [100, 101, 102, 103, 104]
        b = [100.5, 101.5, 102.5, 99, 104.5]
        winner, report = select_candidate({AUTO: [150] * 5, DIRECT: a, PREPARED: b},
                                          min_gain=0)
        self.assertEqual(winner, DIRECT)
        row = report["candidates"][-1]
        self.assertEqual(row["reason"], "direct")
        self.assertEqual(row["vs_direct"]["wins"], 1)
        self.assertGreater(row["vs_direct"]["median_ratio"], 1)
        self.assertLess(row["vs_direct"]["chosen_ns"], row["vs_direct"]["plain_ns"])

    def test_simplicity_ties_and_team_choice(self):
        samples = {AUTO: [100] * 5, PREPARED: [49.4] * 5, FUSED: [50] * 5,
                   DIRECT: [49] * 5, ("fused", "openmp", 8): [49] * 5}
        first = select_candidate(samples)
        self.assertEqual(first[0], FUSED)
        self.assertEqual(select_candidate(dict(reversed(list(samples.items())))), first)
        self.assertEqual(first[1], json.loads(json.dumps(first[1], allow_nan=False)))
        samples[PREPARED] = [40] * 5
        self.assertEqual(select_candidate(samples)[0], PREPARED)
        samples[("fused", "openmp", 8)] = [30] * 5
        self.assertEqual(select_candidate(samples)[0], ("fused", "openmp", 8))

    def test_paired_noise_and_minimum_margin(self):
        # Variation shared by both paths cancels in same-seed ratios.
        plain = [82, 94, 100, 106, 118]
        ok, row = validate_candidate(plain, [0.9 * p for p in plain])
        self.assertTrue(ok)
        self.assertAlmostEqual(row["penalty"], 0)
        ok, row = validate_candidate(plain, [90] * 5)
        self.assertFalse(ok)
        self.assertEqual(row["reason"], "dispersion")
        self.assertGreater(row["penalty"], 0)
        self.assertLess(row["median_ratio"], 0.97)
        self.assertGreater(row["upper_ratio"], 0.97)
        self.assertTrue(validate_candidate([100] * 5, [97] * 5)[0])
        self.assertFalse(validate_candidate([100] * 5, [97] * 5, min_gain=0.04)[0])

    def test_holdout_can_veto_proposed_winner(self):
        self.assertEqual(select_candidate({AUTO: [100] * 3, DIRECT: [70] * 3})[0], DIRECT)
        self.assertTrue(validate_candidate([100] * 5, [70] * 4 + [110])[0])
        for values, reason in (([70] * 4 + [111], "regression"),
                               ([70] * 3 + [101] * 2, "wins"),
                               ([99] * 5, "gain")):
            ok, audit = validate_candidate([100] * 5, values)
            self.assertFalse(ok)
            self.assertEqual(reason, audit["reason"])


if __name__ == "__main__":
    unittest.main()
