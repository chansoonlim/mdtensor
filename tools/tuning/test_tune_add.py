# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -B -m unittest discover -s tools/tuning."""

import argparse
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import tune_add as tune


def fixture(n=32, request="auto", selected="simd", seed=1, scope="baseline"):
    context = dict.fromkeys(tune.compare.CONTEXT, "known")
    context.update({
        "mdtensor.dtype": "ps", "mdtensor.backend": request, "mdtensor.flags": "-O3",
        "mdtensor.accuracy": "balanced", "mdtensor.openmp": "disabled",
        "mdtensor.layout": "contiguous row-major", "mdtensor.shape": "n",
        "mdtensor.tuning_fingerprint": "123", "mdtensor.tuning_workers": "1",
        "mdtensor.tuning_openmp": "no",
        "mdtensor.tuning_seed": str(seed), "mdtensor.tuning_scope": scope,
        "mdtensor.tuning_loaded": "no" if scope == "baseline" else "yes",
    })
    row = dict(run_name=f"add/ps/{request}/{n}/real_time", threads=1, iterations=100,
               cpu_time=0.08, real_time=0.1, time_unit="us", repetitions=7,
               label=f"selected={selected}")
    if scope == "prepared_execute":
        row["prepare_ns"] = 25.0
    reports = [dict(row, run_type="iteration", repetition_index=i) for i in range(7)]
    reports.append(dict(row, run_type="aggregate", aggregate_name="median"))
    return {"context": context, "benchmarks": reports}


class Reports(unittest.TestCase):
    def check(self, doc, **kwargs):
        return tune.normalize(doc, fixture()["context"], 32, "auto", 1, "baseline", **kwargs)

    def test_actual_selection_and_wall_ns(self):
        self.assertEqual(self.check(fixture()), ("simd", [100.0] * 7))
        with self.assertRaises(ValueError):
            self.check(fixture(), expected="native")
        with self.assertRaises(ValueError):
            self.check(fixture(selected="openmp"))

    def test_conditions(self):
        for field in ("accuracy", "tuning_fingerprint", "tuning_scope", "affinity",
                      "tuning_seed", "tuning_loaded", "flags", "shape", "dtype"):
            doc = fixture()
            doc["context"]["mdtensor." + field] = "unknown"
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(doc)

    def test_openmp_probe(self):
        doc = fixture()
        ctx = doc["context"]
        ctx.update(dict.fromkeys(tune.compare.OPENMP, "unset"))
        ctx.update({"mdtensor.openmp": "201511", "mdtensor.tuning_workers": "2",
                    "mdtensor.omp_probe_team": "2", "mdtensor.omp_max_threads": "2",
                    "mdtensor.tuning_openmp": "yes",
                    "mdtensor.omp_probe_affinity": "0|1", "mdtensor.omp_dynamic": "false"})
        reference = ctx.copy()
        tune.normalize(doc, reference, 32, "auto", 1, "baseline")
        for key, value in (("omp_probe_team", "1"), ("omp_dynamic", "true"),
                           ("omp_probe_affinity", "1|0"), ("omp_wait_policy", "ACTIVE")):
            doc["context"] = {**reference, "mdtensor." + key: value}
            with self.subTest(field=key), self.assertRaises(ValueError):
                tune.normalize(doc, reference, 32, "auto", 1, "baseline")

        # The harness can support OpenMP while the library disables it.
        ctx.update({"mdtensor.tuning_workers": "1", "mdtensor.tuning_openmp": "no"})
        doc["context"] = ctx
        tune.normalize(doc, ctx, 32, "auto", 1, "baseline")

    def test_invalid_samples(self):
        for key, value in (("repetition_index", 1), ("threads", 2), ("repetitions", 1),
                           ("real_time", float("inf")), ("error_occurred", True),
                           ("label", "selected=native"), ("run_name", "add/ps/raw")):
            doc = fixture()
            doc["benchmarks"][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.check(doc)
        for cut in (1, 7):
            doc = fixture()
            del doc["benchmarks"][:cut]
            with self.assertRaises(ValueError):
                self.check(doc)


class Model(unittest.TestCase):
    def test_holdout(self):
        self.assertTrue(tune.accept([0.8, 0.9, 0.9, 0.91, 1.1]))
        self.assertFalse(tune.accept([0.8] * 4))
        self.assertFalse(tune.accept([0.8] * 4 + [1.11]))
        self.assertFalse(tune.accept([0.8] * 3 + [1.0] * 2))
        self.assertFalse(tune.accept([0.95] * 5))

    def test_wire_format(self):
        records = {(32, "prepared_execute"): "simd", (64, "api_out"): "native"}
        blob = tune.encode(123, 1, records)
        self.assertEqual(struct.unpack("<8sQIIQIIQII", blob[:-4]),
                         (b"MDTADD01", 123, 1, 2, 64, 1, 1, 32, 2, 2))
        self.assertEqual(struct.unpack("<I", blob[-4:])[0], zlib.crc32(blob[:-4]))
        self.assertEqual(len(tune.encode(123, 1, {})), 28)
        for n, workers in ((0, 4), (32, 1), (3, 4)):
            with self.assertRaises(ValueError):
                tune.encode(123, workers, {(n, "api_out"): "openmp"})


class Pipeline(unittest.TestCase):
    @patch("tune_add.platform.platform", new=lambda: "Linux")
    @patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS="-O3", MDTENSOR_TUNING_PROFILE="old")
    def test_export_only_the_accepted_scope(self):
        calls = []

        def benchmark(command, *, env, **kwargs):
            flags = dict(arg.split("=", 1) for arg in command if "=" in arg)
            request = flags["--backend"]
            scope = env["MDTENSOR_TUNING_SCOPE"]
            seed = int(env["MDTENSOR_TUNING_SEED"])
            calls.append((seed, scope))
            if scope == "baseline":
                self.assertNotIn("MDTENSOR_TUNING_PROFILE", env)
                selected = "simd" if request == "auto" else request
                time = 0.07 if selected == "native" else 0.10
            else:
                trial = Path(env["MDTENSOR_TUNING_PROFILE"]).read_bytes()
                self.assertEqual(trial, tune.encode(123, 1, {(32, s): "native" for s in tune.SCOPES}))
                self.assertEqual(request, "auto")
                selected = "native"
                time = 0.08 if scope == "api_out" else 0.095
            doc = fixture(32, request, selected, seed, scope)
            for row in doc["benchmarks"]:
                row["real_time"] = time
            Path(flags["--benchmark_out"]).write_text(json.dumps(doc))
            return tune.subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory, patch.object(tune.subprocess, "run", benchmark):
            out = Path(directory)
            tune.calibrate(argparse.Namespace(executable="add", sizes=[32], output=out,
                                              validate_all=False, min_time=0.05))
            self.assertEqual((out / "profile.bin").read_bytes(),
                             tune.encode(123, 1, {(32, "api_out"): "native"}))
            self.assertEqual(calls[9:13], [(100, "baseline"), (100, "api_out"),
                                            (102, "api_out"), (102, "baseline")])
            self.assertEqual(len(list((out / "runs").glob("*.json"))), 29)
            prepared = json.loads((out / "profile.json").read_text())["validation"][1]
            self.assertEqual(prepared["prepare_ns"], 25.0)
            self.assertEqual(prepared["break_even_calls"], 5)


if __name__ == "__main__":
    unittest.main()
