# SPDX-License-Identifier: Apache-2.0
"""Exercise actual direct and prepared scopes independently of wall-clock speed."""

import argparse
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_executor as executor
from test_tune_add import fixture
import tune_add


@patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS="-O3")
class Executor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = argparse.Namespace(executable=Path(__file__), profile_dir=root,
                                       output=root / "executor", smoke=True)
        self.ctx = fixture()["context"]
        self.write("manifest.json", dict(context=self.ctx, format=tune_add.FORMAT,
                                         static=False, objective="steady"))
        self.write("progress.json", dict(status="complete"))
        self.table([[7, 12, "api_out", "simd"], [12, 16, "prepared_execute", "simd"]])

    def write(self, name, data):
        (self.args.profile_dir / name).write_text(json.dumps(data))

    def table(self, records):
        rows = []
        for n in [1, 7, 12, 16, 24]:
            for scope in tune_add.DYNAMIC:
                hit = any(lo <= n <= hi and s == scope for lo, hi, s, _ in records)
                rows.append(dict(n=n, scope=scope, baseline="native",
                                 selected="simd" if hit else "native", hit=hit,
                                 passed=hit, status="accepted" if hit else "miss"))
        audit = dict(intervals=records, rows=rows)
        self.doc = dict(fingerprint=123, workers=1, format=tune_add.FORMAT, objective="steady",
                        intervals=records, audits=[audit])
        self.write("profile.json", self.doc)
        self.binary = self.args.profile_dir / "profile.bin"
        self.binary.write_bytes(tune_add.encode(123, 1, records))

    def report(self, n):
        rows = []
        for path in executor.PATHS:
            hit = bool(self.doc["intervals"]) and (
                (path == "direct" and n in (7, 12)) or
                (path in ("prepared", "executor") and n in (12, 16)))
            for row in fixture(n=n, selected="simd" if hit else "native")["benchmarks"]:
                row.update(run_name=f"add_profile/ps/auto/{path}/{n}/real_time",
                           profile_hit=float(hit))
                rows.append(row)
        return dict(context={**self.ctx, "mdtensor.tuning_loaded": "yes"}, benchmarks=rows)

    def run_case(self, command, *, env, **kwargs):
        self.assertIn("--probe-team", command)
        self.assertEqual(self.binary.read_bytes(), Path(env["MDTENSOR_TUNING_PROFILE"]).read_bytes())
        args = dict(v.split("=", 1) for v in command if "=" in v)
        n = int(args["--range_start"])
        Path(args["--benchmark_out"]).write_text(json.dumps(self.report(n)))
        return subprocess.CompletedProcess(command, 0)

    def run_summary(self):
        with patch.object(executor.subprocess, "run", self.run_case):
            executor.benchmark(self.args)
        summary = json.loads((self.args.output / "summary.json").read_text())
        raw = json.loads((self.args.output / "raw.json").read_text())
        self.assertEqual(len(raw), len(summary["rows"]))
        return summary

    def test_scope_split_and_overlap(self):
        out = self.run_summary()
        self.assertEqual((out["prepared_hits"], out["prepared_misses"]), (2, 2))
        rows = {row["n"]: row for row in out["rows"]}
        self.assertEqual(set(rows), {1, 7, 12, 16})
        self.assertEqual(rows[7]["selected"]["executor"], "native")
        self.assertEqual(rows[16]["selected"]["executor"], "simd")
        self.assertEqual(rows[12]["median_ns"]["executor"], 100)
        self.assertEqual(rows[12]["executor_over_prepared"], 1)
        self.assertEqual(set(executor.select(self.doc, False)), {1, 7, 12, 16, 24})

    def test_empty_profile_reports_only_fallback(self):
        self.table([])
        out = self.run_summary()
        self.assertEqual((out["profile_records"], out["prepared_hits"], out["prepared_misses"]),
                         (0, 0, 1))

    def test_bad_or_incomplete_profile(self):
        self.binary.write_bytes(tune_add.encode(123, 1, []))
        with self.assertRaises(ValueError):
            executor.load(self.args.profile_dir)
        self.table([])
        self.write("progress.json", {"status": "incomplete"})
        with self.assertRaises(ValueError):
            executor.load(self.args.profile_dir)
        bad = self.doc["audits"][-1]["rows"][0]
        for field, value in (("hit", True), ("status", "rejected"), ("selected", "simd")):
            with patch.dict(bad, {field: value}), self.assertRaises(ValueError):
                executor.select(self.doc, True)

    def test_mismatched_execution_and_repetitions(self):
        expected = executor.select(self.doc, True)[16]
        report = self.report(16)
        ctx, rows = report["context"], report["benchmarks"]
        for key, value in (("tuning_loaded", "no"), ("tuning_fingerprint", "456"),
                           ("flags", "other")):
            with patch.dict(ctx, {"mdtensor." + key: value}), self.assertRaises(ValueError):
                executor.summarize(report, self.ctx, 16, expected)
        for key, value in (("label", "selected=native"), ("profile_hit", 0),
                           ("iterations", 0), ("repetition_index", 0), ("real_time", 0)):
            with patch.dict(rows[-2], {key: value}), self.assertRaises(ValueError):
                executor.summarize(report, self.ctx, 16, expected)
        rows[-1]["real_time"] = 0.5
        with self.assertRaises(ValueError):
            executor.summarize(report, self.ctx, 16, expected)
