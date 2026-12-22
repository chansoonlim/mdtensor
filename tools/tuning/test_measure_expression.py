# SPDX-License-Identifier: Apache-2.0
"""Exercise the exact expression filter, counter checks and interrupted runs."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from measure_expression import AUTO, DEPLOYED, MISS, Runner, ROUTES, BACKENDS, _json
from test_tune_add import fixture
from tune_add import compare


FUSED = ("fused", "openmp", 2)
SIMD = ("direct", "simd", 1)
CASES = {(56, 17): [AUTO, FUSED], (52, 17): [SIMD], (228, 9): [AUTO],
         (56, 5): [FUSED, AUTO]}


class ExpressionMeasurement(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.binary = self.root / "binary"
        self.binary.write_bytes(b"program")
        self.model = self.root / "expression.bin"
        self.model.write_bytes(b"model")
        self.tasks = []
        self.edit = lambda data: None
        self.decision = SIMD
        fake = patch("measure_expression.subprocess.run", self.run_trial)
        fake.start()
        self.addCleanup(fake.stop)

    def runner(self, resume=False):
        return Runner(self.binary, self.root, [1, 2], "-O3", 0.002, resume)

    def run_trial(self, command, *, env, **kwargs):
        args = dict(v.split("=", 1) for v in command[1:])
        seed = env["MDTENSOR_EXPRESSION_SEED"]
        self.tasks.append(seed)
        self.assertEqual(env["OMP_NUM_THREADS"], "2")
        self.assertEqual(env["OMP_THREAD_LIMIT"], "2")
        self.assertEqual(env["OMP_DYNAMIC"], "FALSE")
        self.assertEqual(env["MDTENSOR_EXPRESSION_TEAMS"], "1,2")
        self.assertEqual(args["--benchmark_repetitions"], "1")
        model = env.get("MDTENSOR_EXPRESSION_MODEL")
        if model:
            self.assertEqual(Path(model).read_bytes(), self.model.read_bytes())
        ctx = fixture()["context"]
        ctx.update(dict.fromkeys(compare.OPENMP, "unset"))
        ctx.update({"mdtensor.shape": "ordered expression tree, length n",
                    "mdtensor.tuning_loaded": "yes" if model else "no",
                    "mdtensor.tuning_openmp": "yes", "mdtensor.openmp": "201511",
                    "mdtensor.omp_dynamic": "false", "mdtensor.omp_probe_team": "2",
                    "mdtensor.omp_probe_affinity": "0|1", "mdtensor.tuning_workers": "2",
                    "mdtensor.omp_thread_limit": "2", "mdtensor.omp_max_threads": "2",
                    "mdtensor.omp_num_threads": "2", "mdtensor.expression_seed": seed})
        rows = []
        for key in env["MDTENSOR_EXPRESSION_KEYS"].split(","):
            for size in env["MDTENSOR_EXPRESSION_SIZES"].split(","):
                for choice in [AUTO, FUSED, SIMD] + ([DEPLOYED, MISS] if model else []):
                    path = "/".join(map(str, choice))
                    name = f"expr/{key}/{size}/{path}/real_time"
                    if not re.search(args["--benchmark_filter"], name):
                        continue
                    route, backend, workers = {DEPLOYED: self.decision, MISS: AUTO}.get(choice, choice)
                    label = backend
                    if not workers:
                        label = "native" if int(size) < 32 else "simd"
                        if choice in (DEPLOYED, MISS) and int(size) <= 128:
                            label = "short"
                    rows.append(dict(name=name, run_name=name, run_type="iteration",
                                     repetitions=1, repetition_index=0, threads=1,
                                     iterations=10, real_time=12.5, cpu_time=0, time_unit="ns",
                                     actual_workers=workers, route=ROUTES.index(route),
                                     backend=BACKENDS.index(backend),
                                     operations=3 if key in ("228", "631169", "6359041") else 2,
                                     add_calls={"52": 2, "56": 2, "228": 3}.get(key, 1),
                                     label="selected=" + label))
        data = dict(context=ctx, benchmarks=rows)
        self.edit(data)
        Path(args["--benchmark_out"]).write_text(json.dumps(data))
        return subprocess.CompletedProcess(command, 0)

    @patch.dict(os.environ, MDTENSOR_EXPRESSION_MODEL="/stale")
    def test_sparse_filter_and_observed_deployed_fallback(self):
        runner = self.runner()
        result = runner.measure("first", 3, CASES)
        self.assertEqual(result, {case: dict.fromkeys(keys, 12.5) for case, keys in CASES.items()})
        self.assertEqual(runner.fingerprint, 123)
        self.assertEqual(runner.observed, {})
        for seed, answer in enumerate([SIMD, FUSED, AUTO]):
            self.decision = answer
            runner.measure("deployed", seed, {(52, 9): [DEPLOYED, AUTO]}, self.model)
            self.assertEqual(runner.observed, {(52, 9): answer})

    def test_short_control_does_not_replace_the_observed_hit(self):
        runner = self.runner()
        cases = {(56, 128): [AUTO, DEPLOYED, MISS]}
        costs = runner.measure("short", 1, cases, self.model)
        self.assertEqual(set(costs[56, 128]), set(cases[56, 128]))
        self.assertEqual(runner.observed, {(56, 128): SIMD})
        with self.assertRaises(ValueError):
            runner.measure("long", 1, {(56, 129): [DEPLOYED, MISS]}, self.model)
        with self.assertRaises(ValueError):
            runner.measure("lone", 1, {(56, 128): [MISS]})

    def test_missing_duplicate_or_wrong_route(self):
        runner = self.runner()
        for change in (lambda d: d["benchmarks"].pop(),
                       lambda d: d["benchmarks"].append(d["benchmarks"][0]),
                       lambda d: d["context"].update({"mdtensor.expression_seed": "0"}),
                       lambda d: d["context"].update({"mdtensor.omp_probe_affinity": "1"})):
            self.edit = change
            with self.assertRaises(ValueError):
                runner.measure("bad", 4, CASES)
        for field, value in (("label", "selected=native"), ("route", 2), ("backend", 3),
                             ("real_time", 0), ("real_time", float("nan")), ("actual_workers", 2),
                             ("actual_workers", 0.5), ("actual_workers", False), ("add_calls", 3),
                             ("iterations", 0), ("error_occurred", True), ("repetitions", 2)):
            self.edit = lambda d: d["benchmarks"][0].update({field: value})
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                runner.measure("bad", 4, {(56, 5): [("direct", "simd", 1)]})
        self.assertFalse(list(runner.raw.glob("*.meta.json")))

    def test_mixed_operations_match_the_tree_on_collection_and_replay(self):
        cases = {(key, 7): [AUTO, SIMD] for key in (76801, 6359041, 13441, 631169)}
        runner = self.runner()
        values = runner.measure("mixed", 3, cases)
        self.assertEqual(set(values), set(cases))
        self.assertEqual(values, self.runner(True).measure("mixed", 3, cases))
        for field, value in (("operations", 2), ("add_calls", 2)):
            self.edit = lambda d: d["benchmarks"][0].update({field: value})
            with self.subTest(field=field), self.assertRaises(ValueError):
                runner.measure("bad", 4, {(6359041, 7): [AUTO]})

    def test_auto_labels_match_each_operation_including_deployed_misses(self):
        runner = self.runner()
        self.decision = AUTO
        cases = {(56, 128): "simd", (56, 129): "simd",
                 (13441, 4095): "simd", (13441, 4096): "mixed",
                 (631169, 49151): "mixed", (631169, 49152): "openmp",
                 (56, 4096): "simd", (6359041, 49152): "openmp"}

        def label(data):
            for row in data["benchmarks"]:
                key, n = map(int, row["name"].split("/")[1:3])
                expected = "short" if n == 128 and "/deployed/" in row["name"] else cases[key, n]
                row["label"] = "selected=" + expected

        self.edit = label
        runner.measure("boundary", 4, {c: [AUTO, DEPLOYED] for c in cases}, self.model)
        for case, wrong in [((13441, 4096), "simd"), ((56, 4096), "mixed"),
                            ((631169, 49152), "mixed")]:
            self.edit = lambda d: d["benchmarks"][0].update(label="selected=" + wrong)
            with self.assertRaises(ValueError):
                runner.measure("wrong", 5, {case: [AUTO]})

    def test_resume_reprobes_and_rejects_drift(self):
        run = self.runner()
        sample = run.measure("seed", 3, CASES)
        raw = run.raw / "seed-3.json"
        raw.rename(run.raw / "seed-3.partial")  # interrupted after receipt
        replay = self.runner(resume=True)
        self.assertEqual(sample, replay.measure("seed", 3, CASES))
        self.assertEqual(self.tasks, ["3", "1"])
        self.assertEqual(replay.replayed, 1)
        self.assertTrue(raw.exists())
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            self.runner(True).measure("seed", 3, {(52, 17): [SIMD]})
        self.edit = lambda d: d["context"].update({"mdtensor.tuning_fingerprint": "99"})
        with self.assertRaisesRegex(ValueError, "unexpected expression environment"):
            self.runner(True).measure("seed", 3, CASES)
        self.edit = lambda d: None
        raw.write_bytes(raw.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            self.runner(True).measure("seed", 3, CASES)

    def test_resume_model_and_executable_identity(self):
        run = self.runner()
        cases = {(52, 17): [DEPLOYED]}
        run.measure("audit", 5, cases, self.model)
        self.model.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            self.runner(True).measure("audit", 5, cases, self.model)
        self.model.write_bytes(b"model")
        self.binary.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
            self.runner(True).measure("audit", 5, cases, self.model)
        with self.assertRaisesRegex(ValueError, "executable changed"):
            run.measure("audit", 6, cases, self.model)

    def test_duplicate_context_or_counter_does_not_override(self):
        path = self.root / "dupes.json"
        path.write_text('{"benchmarks":[{"route":2,"route":3}]}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
            _json(path)

    def test_reject_invalid_request(self):
        runner = self.runner()
        for cases in ({}, {(51, 5): [AUTO]}, {(56, 0): [AUTO]},
                      {(52, 1): [DEPLOYED]}, {(56, 3): [FUSED, FUSED]},
                      {(56, 2): [("fused", "openmp", 4)]}):
            with self.assertRaises(ValueError):
                runner.measure("bad", 7, cases)
        with self.assertRaises(ValueError):
            runner.measure("../bad", 7, CASES)
        self.assertEqual(self.tasks, [])
