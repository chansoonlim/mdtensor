# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -B -m unittest discover -s benchmarks."""

import contextlib
import io
import unittest

from compare import CONTEXT, OPENMP, check_conditions, compare, medians, statistics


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

    def test_aggregate_only_requires_one_median_per_size(self):
        for kind in ("mean", "stddev", "cv"):
            other = dict(self.row, run_name="other", aggregate_name=kind)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "other"):
                medians([self.row, other])
        fits = [dict(run_type="aggregate", aggregate_name=kind)
                for kind in ("BigO", "RMS")]
        self.assertEqual(medians([self.row, *fits]), medians([self.row]))
        self.assertEqual(statistics([self.row, *fits]), statistics([self.row]))
        with self.assertRaises(ValueError):
            medians(fits)

    def test_repetitions_and_spread(self):
        name = self.row["run_name"]
        deviation = dict(self.row, aggregate_name="stddev", real_time=0.025, cpu_time=0)
        self.assertEqual(statistics([self.row, deviation]), {name: (7, 25, 0)})
        self.assertEqual(statistics([self.row]), {name: (7, "unknown", "unknown")})
        with self.assertRaises(ValueError):
            statistics([self.row, deviation, deviation])

    def test_truncated_or_duplicated_repetitions(self):
        runs = [dict(self.row, run_type="iteration", repetition_index=i)
                for i in range(7)]
        self.assertEqual(statistics([self.row, *runs]), statistics([self.row]))
        for invalid in (runs[:-1], [*runs[:-1], runs[0]]):
            with self.assertRaisesRegex(ValueError, "repetition"):
                statistics([self.row, *invalid])

    def test_condition_mismatch_is_explicit(self):
        # The benchmark thread count and selected label can stay identical
        # while the OpenMP runtime limits change.
        row = dict(self.row, label="selected=openmp", threads=1)
        context = dict.fromkeys(CONTEXT + OPENMP, "1")
        before = dict(context=context, benchmarks=[row])
        for key in ("mdtensor.omp_num_threads", "mdtensor.omp_max_threads",
                    "mdtensor.omp_thread_limit", "mdtensor.omp_dynamic",
                    "mdtensor.omp_probe_team", "mdtensor.affinity",
                    "mdtensor.compiler", "mdtensor.flags", "mdtensor.shape",
                    "mdtensor.layout", "mdtensor.cpu",
                    "mdtensor.accuracy"):
            after = dict(before, context={**context, key: "4"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_conditions(before, after)
            with contextlib.redirect_stderr(io.StringIO()) as warnings:
                self.assertEqual(check_conditions(before, after, True), "mismatch")
            self.assertIn(key, warnings.getvalue())
        for key in ("threads", "repetitions"):
            after = dict(before, benchmarks=[{**row, key: 4}])
            with self.assertRaisesRegex(ValueError, key):
                check_conditions(before, after)
        cold = dict(before, context={**context, "mdtensor.omp_probe_team": "unmeasured"})
        with self.assertRaisesRegex(ValueError, "mdtensor.omp_probe_team"):
            check_conditions(before, cold)
        self.assertEqual(check_conditions(before, before), "matched")

    def test_unrecorded_conditions(self):
        for context in ({}, {"mdtensor.omp_probe_team": "unmeasured"}):
            report = dict(context=context, benchmarks=[self.row])
            with contextlib.redirect_stderr(io.StringIO()) as warnings:
                self.assertEqual(check_conditions(report, report), "unknown")
            self.assertIn("mdtensor.omp_probe_team", warnings.getvalue())
        # Without OpenMP there are no worker settings to measure.
        context = dict.fromkeys(CONTEXT, "x")
        context["mdtensor.openmp"] = "disabled"
        serial = dict(context=context, benchmarks=[dict(self.row, threads=1)])
        self.assertEqual(check_conditions(serial, serial), "matched")

    def test_worker_placement_is_ordered_and_includes_duplicates(self):
        row = dict(self.row, label="selected=openmp", threads=1)
        context = dict.fromkeys(CONTEXT + OPENMP, "1")
        context.update({"mdtensor.affinity": "0", "mdtensor.omp_probe_team": "3",
                        "mdtensor.omp_probe_affinity": "0|0|3-5,7"})
        report = dict(context=context, benchmarks=[row])
        self.assertEqual(check_conditions(report, report, strict=True), "matched")
        for masks in ("0|3|3-5,7", "0|3-5,7|0"):
            candidate = dict(report, context={**context, "mdtensor.omp_probe_affinity": masks})
            with self.subTest(masks=masks), self.assertRaisesRegex(ValueError, "omp_probe_affinity"):
                check_conditions(report, candidate)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(check_conditions(report, candidate, True), "mismatch")
        for key in ("mdtensor.gomp_cpu_affinity", "mdtensor.kmp_affinity",
                    "mdtensor.kmp_hw_subset", "mdtensor.omp_places"):
            candidate = dict(report, context={**context, key: "unset"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_conditions(report, candidate)

    def test_wait_controls_are_required_even_for_identical_teams(self):
        context = dict.fromkeys(CONTEXT + OPENMP, "1")
        row = dict(self.row, label="selected=openmp", threads=1)
        report = dict(context=context, benchmarks=[row])
        for key in ("mdtensor.gomp_spincount", "mdtensor.kmp_blocktime"):
            other = dict(report, context={**context, key: "0"})
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_conditions(report, other, strict=True)
            del other["context"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_conditions(other, other, strict=True)

    def test_norm_checks_subnormal_protection(self):
        context = dict.fromkeys(CONTEXT + OPENMP, "1")
        row = dict(self.row, run_name="norm/ps/auto/tiny/32/real_time", threads=1)
        key = "mdtensor.protect_subnormals"
        report = dict(context={**context, key: "true"}, benchmarks=[row])
        self.assertEqual(check_conditions(report, report, strict=True), "matched")
        for other in (context, {**context, key: "false"}):
            with self.assertRaisesRegex(ValueError, key):
                check_conditions(report, dict(report, context=other), strict=True)

    def test_unknown_placement_never_matches(self):
        context = dict.fromkeys(CONTEXT + OPENMP, "1")
        context["mdtensor.omp_probe_team"] = "2"
        for masks in (None, "unknown", "unmeasured", "0", "0|", "0|unknown",
                      "0|1|2", "0|3-1", "0|1-3,2"):
            candidate = {**context, "mdtensor.omp_probe_affinity": masks}
            if masks is None:
                del candidate["mdtensor.omp_probe_affinity"]
            report = dict(context=candidate, benchmarks=[dict(self.row, threads=1)])
            with self.subTest(masks=masks), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(check_conditions(report, report), "unknown")
                with self.assertRaisesRegex(ValueError, "omp_probe_affinity"):
                    check_conditions(report, report, strict=True)
