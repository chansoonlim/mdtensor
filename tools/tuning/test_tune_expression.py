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
import zlib

from tune_expression import (AUTO, DEPLOYED, best, discovery, encode, holdout,
                             paths, shortlist, tune)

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
                    r[:2] == c and r[2] == 3 for r in rows) else AUTO
                for c in cases}

        def cost(case, path):
            if path == DEPLOYED:
                if self.observed[case] == AUTO:
                    return 103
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
        self.assertEqual([r["decision"] for r in rows],
                         ["discovery", "holdout", "discovery", "audit", "discovery", "accepted"])
        self.assertEqual(float(rows[3]["audit_path_ns"]), 103)
        self.assertEqual(rows[5]["route"], "fused")
        self.assertEqual(rows[5]["workers"], "2")

    def test_consumer_must_execute_selected_path(self):
        with self.assertRaisesRegex(ValueError, "deployed path"):
            self.run_grid(wrong=True)
