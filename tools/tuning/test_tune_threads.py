# SPDX-License-Identifier: Apache-2.0
"""Check team isolation, deployment bundles and measured choices without OpenMP."""

import csv
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from progress import atomic_json
from tune_bursts import encode_schedule
import tune_threads as sweep


def fake_table(n, team, static=False):
    scopes = (sweep.add.STATIC,) if static else sweep.add.DYNAMIC
    rows, spans = [], []
    for scope in scopes:
        hit = team == 2 and scope == "api_out"
        if hit:
            spans.append([n, n, scope, "openmp"])
        rows.append(dict(n=n, scope=scope, hit=hit, baseline="simd",
                         selected="openmp" if hit else "simd", plain_ns=10 + team,
                         status="accepted" if hit else ("plain_only" if static else "miss"),
                         passed=hit, tuned_ns=8 if hit else 1, prepare_ns=1,
                         control_ns=10, speedup=1, control_speedup=1, gate_ratios=[1]))
    costs = {"auto": {"median_ns": 10}, "openmp": {"median_ns": 8}}
    model = dict(n=n, costs=costs, candidate="openmp", predicted_prepare_ns=1)
    validation = [dict(scope=s, n=n, reason="discovery") for s in scopes]
    return dict(intervals=spans, audits=[dict(intervals=spans, rows=rows)],
                models=[model], validation=validation)


def emit(root, team):
    fp = 1000 + team
    fields = sweep.add.compare.CONTEXT + sweep.add.compare.OPENMP
    context = dict.fromkeys(fields, "known")
    context.update({"mdtensor." + k: str(team) for k in (
        "omp_max_threads", "omp_num_threads", "omp_thread_limit", "omp_probe_team",
        "tuning_workers")})
    context.update({"mdtensor.omp_dynamic": "false", "mdtensor.tuning_fingerprint": str(fp),
                    "mdtensor.tuning_openmp": "yes", "mdtensor.omp_probe_affinity":
                        "|".join("0-1" for _ in range(team))})
    for name, objective in (("dynamic", "steady"), ("static", "full"), ("bursts", "burst")):
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        tab = fake_table(32, team, name == "static")
        atomic_json(d / "progress.json", dict(status="complete"))
        atomic_json(d / "checkpoint.json", dict(executable_sha256="bench", source_sha256={}))
        atomic_json(d / "manifest.json", dict(context=context, static=name == "static",
                                              sizes=[32], calls=[4], gaps_us=[0],
                                              objective=objective, idle_us=0))
        if name == "bursts":
            data = encode_schedule((fp, team), {(0, 0): steady, (0, 4): tab["intervals"]})
            (d / "schedule.bin").write_bytes(data)
            tab = dict(steady=steady, cases=[dict(**tab, calls=4, idle_us=0)])
        else:
            if name == "dynamic":
                steady = tab["intervals"]
            (d / "profile.bin").write_bytes(sweep.add.encode(fp, team, tab["intervals"]))
        atomic_json(d / "profile.json", dict(**tab, workers=team, fingerprint=fp,
                                             objective=objective, idle_us=0))
    (root / "bursts/plan.bin").write_bytes(sweep.build_plan(root))
    (root / "results.tar.gz").write_bytes(b"child archive")


@patch.dict(os.environ, OMP_NUM_THREADS="8", OMP_THREAD_LIMIT="8", OMP_DYNAMIC="TRUE")
class ThreadSweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.calls = []
        self.interrupt = False
        self.mismatch = False

    def child(self, cmd, *, env, check):
        team = int(env["OMP_NUM_THREADS"])
        root = self.root / f"threads-{team}"
        self.assertTrue(check)
        self.assertEqual(env["OMP_DYNAMIC"], "FALSE")
        self.assertEqual(env["OMP_THREAD_LIMIT"], str(team))
        resume = "--resume" in cmd
        if resume:
            self.assertEqual(cmd[-1], str(root))
        else:
            self.assertEqual(env["MDTENSOR_TUNING_OUTPUT"], str(root))
        self.calls.append((team, resume))
        emit(root, team)
        if team == 2 and self.interrupt:
            raise subprocess.CalledProcessError(2, cmd)
        if team == 2 and self.mismatch:
            atomic_json(root / "dynamic/checkpoint.json", dict(executable_sha256="other", source_sha256={}))

    def cli(self, *args):
        cmd = ["tune_threads", "smoke", "--output", str(self.root), "--threads", *args]
        with patch.object(sys, "argv", cmd), patch.object(subprocess, "run", self.child), \
                patch("os.sched_getaffinity", return_value={0, 1}), \
                patch("sys.stdout", io.StringIO()), patch("sys.stderr", io.StringIO()):
            sweep.main()

    def test_ordered_replay_and_auto_is_a_candidate(self):
        self.interrupt = True
        with self.assertRaises(SystemExit):
            self.cli("1", "2")
        self.assertFalse((self.root / "results.tar.gz").exists())
        self.interrupt = False
        with self.assertRaises(SystemExit):
            self.cli("2", "1", "--resume")
        self.cli("1", "2", "--resume")
        self.assertEqual(self.calls, [(1, False), (2, False), (1, True), (2, True)])
        self.assertEqual(os.environ["OMP_NUM_THREADS"], "8")
        with (self.root / "fastest.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 5)
        for row in rows:
            self.assertEqual(row["auto_workers"], "1")
            self.assertEqual(row["calls"], "4" if row["family"] == "bursts" else "0")
            # A fast unapproved miss must not be promoted.
            hit = row["scope"] == "api_out"
            self.assertEqual(row["workers"], "2" if hit else "1")
            self.assertEqual(row["path"], "tuned" if hit else "auto")
            self.assertEqual(row["ns"], "8" if hit else "11")
        index = sweep.read(self.root / "index.json")
        with tarfile.open(self.root / "results.tar.gz") as tar:
            for team in index["teams"]:
                for name in sweep.FILES:
                    path = Path(team["directory"]) / name
                    self.assertEqual(tar.extractfile(str(path)).read(), (self.root / path).read_bytes())

    def test_rejects_wrong_team_plan_and_build(self):
        self.mismatch = True
        with self.assertRaises(SystemExit):
            self.cli("1", "2")
        self.assertFalse((self.root / "index.json").exists())
        run = self.root / "threads-1"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            sweep.verify(run, 2)
        (run / "bursts/plan.bin").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "plan mismatch"):
            sweep.verify(run, 1)

    def test_invalid_counts_before_launch(self):
        for counts in (("1", "1"), ("0",), ("3",), ("-1",)):
            with self.subTest(counts=counts), self.assertRaises(SystemExit):
                self.cli(*counts)
        self.assertFalse(self.calls)
