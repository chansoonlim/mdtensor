# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -B -m unittest discover -s benchmarks."""

import unittest

from compare import compare, medians


class CompareTests(unittest.TestCase):
    row = dict(run_name="less/ps/auto/tiny/32/real_time", run_type="aggregate",
               aggregate_name="median", repetitions=7, real_time=1, cpu_time=2,
               time_unit="us", label="selected=simd")

    def test_units_and_backend_change(self):
        before = medians([self.row, dict(self.row, aggregate_name="mean"),
                          dict(self.row, run_type="iteration")])
        after = medians([dict(self.row, label="selected=native", time_unit="ns",
                              real_time=500, cpu_time=4000)])
        self.assertEqual(list(compare(before, after)), [
            (self.row["run_name"], "selected=simd", "selected=native",
             1000, 500, 0.5, 2000, 4000, 2.0)])

    def test_invalid_or_incomplete_measurements(self):
        for rows in ([], [self.row, self.row], [dict(self.row, cpu_time=0)],
                     [dict(self.row, real_time=float("nan"))],
                     [dict(self.row, label="")], [dict(self.row, error_occurred=True)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                medians(rows)
        with self.assertRaises(ValueError):
            medians([self.row, dict(self.row, run_type="iteration", run_name="other")])
        with self.assertRaises(ValueError):
            list(compare(medians([self.row]), medians([dict(self.row, run_name="other")])))
