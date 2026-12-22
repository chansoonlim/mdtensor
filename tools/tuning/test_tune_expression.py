# SPDX-License-Identifier: Apache-2.0
"""Whole-tree calibration, selection, serialization and pruning."""

from argparse import Namespace
import contextlib
import csv
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

from tune_expression import (AUTO, DEPLOYED, MISS, best, discovery, encode, holdout,
                             main, paths, shortlist, tune)

DIRECT = ("direct", "simd", 1)
PREPARED = ("prepared", "simd", 1)
FUSED = ("fused", "openmp", 2)


def samples(**costs):
    return {k: [v] * 5 for k, v in [(AUTO, 100), (DIRECT, costs.get("direct", 65)),
                                     (PREPARED, costs.get("prepared", 90)),
                                     (FUSED, costs.get("fused", 30))]}


class Simulated:
    fingerprint = 420
    replayed = 0

    def __init__(self, wrong=False):
        self.seeds = set()
        self.wrong = wrong
        self.observed = {}

    def measure(self, stage, seed, cases, model):
        # A single batch covers the test grid. No reuse across stages.
        assert seed not in self.seeds
        self.seeds.add(seed)
        if model:
            data = model.read_bytes()
            assert zlib.crc32(data[:-4]) == int.from_bytes(data[-4:], "little")
            rows = list(struct.iter_unpack("<QQIIIIQQ", data[24:-4]))
            self.observed = {
                c: FUSED if not self.wrong and any(
                    r[0] == c[0] and (r[1] == c[1] or r[1] < c[1] <= r[5]) and
                    r[2] == 3 for r in rows) else AUTO
                for c in cases}

        def cost(case, path):
            if path == MISS:
                return 30 if case[1] == 128 else 90
            if path == DEPLOYED:
                if self.observed[case] == AUTO:
                    return 103 if stage.startswith("audit1-") else 102
                return 130 if case == (56, 40960) else 32
            if path == AUTO:
                return 100
            if case[1] == 7:
                return 110
            if stage.startswith("holdout") and case[0] == 52:
                return 101
            return {DIRECT: 60, FUSED: 30}.get(path, 120)

        return {c: {k: cost(c, k) for k in keys} for c, keys in cases.items()}


class Calibration(unittest.TestCase):
    def arguments(self, *options, flags=""):
        argv = ["tune_expression", "full", "--output", "unused", *options]
        with patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS=flags), patch("sys.argv", argv):
            with patch("tune_expression.subprocess.check_output", return_value="abc"), \
                    patch("tune_expression.calibrate") as run, contextlib.redirect_stdout(io.StringIO()):
                main()
                return run.call_args.args[0]

    def test_full_grid_samples_each_transition(self):
        for workers, thresholds in ((4, (4096, 49152)), (8, (8192, 65536))):
            args = self.arguments("--threads", "1", str(workers))
            self.assertEqual(args.sizes, sorted(set(args.sizes)))
            for n in thresholds:
                self.assertTrue({n - 1, n, n + 1}.issubset(args.sizes))
        self.assertEqual(self.arguments("--sizes", "32").sizes, [32])

    def test_build_identity_and_stale_overrides(self):
        self.assertIn("expr-v8", self.arguments().flags.split())
        for flags in ("custom -O3", "rev=abc expr-v8 -O3"):
            self.assertEqual(self.arguments("--resume", flags=flags).flags, flags)
        for stale in ("expr-v6", "rev=abc expr-v7 -O3"):
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(self.arguments(flags=stale).flags, stale)
            self.assertIn("MDTENSOR_BENCHMARK_FLAGS", error.getvalue())

    def test_joint_grid(self):
        options = paths([1, 2, 4, 8])
        self.assertEqual(len(set(options)), 16)
        self.assertIn(("prepared", "openmp", 4), options)
        self.assertNotIn(("direct", "simd", 2), options)
        self.assertNotIn(DEPLOYED, options)

    def test_paired_guard_across_lowerings(self):
        for cost, winner in [(59.99, DIRECT), (25, FUSED)]:
            values = samples(direct=60, fused=cost)
            trials = discovery(values, .03)
            entries, rows = holdout(trials, values, .03)
            self.assertEqual(best(entries), winner)
            self.assertEqual(rows[1]["vs_incumbent"]["passed"], winner == FUSED)
        # Fewer workers should also prevail when fusion is the smaller team.
        a, b = ("fused", "simd", 1), ("direct", "openmp", 2)
        v = {AUTO: [100]*5, a: [60]*5, b: [59]*5}
        self.assertEqual(best(holdout(discovery(v, .03), v, .03)[0]), a)

    def test_prepared_must_repeat_gain_over_direct(self):
        trials = discovery(samples(prepared=40, fused=111), .03)
        self.assertEqual(shortlist(trials), [AUTO, PREPARED, DIRECT])
        good, _ = holdout(trials, samples(prepared=42), .03)
        self.assertEqual(best(good), PREPARED)
        rejected, rows = holdout(trials, samples(prepared=64), .03)
        self.assertFalse(rejected)
        self.assertFalse(rows[0]["vs_direct"]["passed"])

    def test_invalid_records(self):
        entry = (FUSED, 1, 2)
        for records in ({(56, 0): [entry]}, {(55, 1): [entry]},
                        {(56, 1): [(DIRECT, 2, 2)]}, {(56, 1): [entry, entry]},
                        {(56, 1): [entry, (DIRECT, 1, 2)]}):
            with self.assertRaises(ValueError):
                encode(1, 2, records)
        with self.assertRaises(ValueError):
            encode(1, 1, {(56, 1): [entry]})

    def test_mixed_keys_round_trip_alongside_add(self):
        keys = [56, 13441, 76801, 631169, 6359041]
        data = encode(1, 2, {(k, 31): [(FUSED, 10, 20)] for k in keys})
        rows = struct.iter_unpack("<QQIIIIQQ", data[24:-4])
        self.assertEqual([r[0] for r in rows], keys)

    def run_grid(self, wrong=False):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args = Namespace(mode="smoke", threads=[1, 2], sizes=[7, 40960],
                             keys=[52, 56, 228], seeds=3, flags="test",
                             min_time=0.002, min_gain=0.03)
            work = Path(temp)
            runner = Simulated(wrong)
            result = tune(runner, args, work)
            with (work / "selection.csv").open() as f:
                data = list(csv.DictReader(f))
            return result, data, json.loads((work / "profile.json").read_text())

    def test_fresh_holdout_pruning_reaudit_and_miss(self):
        result, rows, stored = self.run_grid()
        self.assertEqual(len(result["audits"]), 2)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(stored["records"], 2)
        self.assertEqual(stored["audits"][0]["rejected"], [[56, 40960]])
        self.assertEqual(stored["audits"][-1]["sha256"], stored["sha256"])
        for audit in stored["audits"]:
            self.assertEqual(len(audit["rows"]), len(rows))
        self.assertEqual([r["decision"] for r in rows],
                         ["discovery", "holdout", "discovery", "audit", "discovery", "accepted"])
        for row in rows[:-1]:
            self.assertEqual(float(row["audit_path_ns"]), 103)
        self.assertEqual(rows[5]["route"], "fused")
        self.assertEqual(rows[5]["workers"], "2")

    def test_gap_probes_and_serialized_rejection_do_not_remove_anchors(self):
        for sizes, kept in [([1024, 1032], True), ([40958, 40962], False)]:
            with self.subTest(sizes=sizes), tempfile.TemporaryDirectory() as temp:
                args = Namespace(mode="smoke", threads=[1, 2], sizes=sizes,
                                 keys=[56], seeds=3, flags="test", min_time=.002,
                                 min_gain=.03, probe_gaps=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    report = tune(Simulated(), args, Path(temp))
                self.assertEqual(report["accepted"], 2)
                self.assertEqual(bool(report["intervals"]), kept)
                self.assertEqual(report["format"], "MDTEXP02" if kept else "MDTEXP01")
                self.assertEqual(len(report["audits"]), 1 if kept else 2)
                checks = report["audits"][-1]["rows"]
                self.assertEqual(len(checks), 2 + len(report["interior"]))
                for row in checks:
                    self.assertEqual(row["choice"], FUSED if kept or row["n"] in sizes else AUTO)

    def test_short_hit_must_beat_both_public_auto_and_the_miss(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            args = Namespace(mode="smoke", threads=[1, 2], sizes=[127, 128, 129],
                             keys=[56], seeds=3, flags="test", min_time=.002, min_gain=.03)
            result = tune(Simulated(), args, Path(temp))
        first, final = result["audits"]
        self.assertTrue(first["rows"][1]["audit"]["passed"])
        self.assertFalse(first["rows"][1]["vs_miss"]["passed"])
        self.assertEqual(first["rejected"], [(56, 128)])
        self.assertEqual(final["rows"][1]["choice"], AUTO)
        self.assertTrue(final["rows"][0]["vs_miss"]["passed"])
        self.assertNotIn("vs_miss", final["rows"][2])

    def test_consumer_must_execute_selected_path(self):
        with self.assertRaisesRegex(ValueError, "deployed path"):
            self.run_grid(wrong=True)
