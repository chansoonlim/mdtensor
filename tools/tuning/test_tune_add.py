# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -B -m unittest discover -s tools/tuning."""

import argparse
import csv
import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import tune_add as tune


def fixture(n=32, request="auto", selected="simd", seed=1, scope="baseline", expect="none"):
    context = dict.fromkeys(tune.compare.CONTEXT, "known")
    context.update({
        "mdtensor.dtype": "ps", "mdtensor.backend": request, "mdtensor.flags": "-O3",
        "mdtensor.accuracy": "balanced", "mdtensor.openmp": "disabled",
        "mdtensor.layout": "contiguous row-major", "mdtensor.shape": "n",
        "mdtensor.tuning_fingerprint": "123", "mdtensor.tuning_workers": "1",
        "mdtensor.tuning_openmp": "no",
        "mdtensor.tuning_seed": str(seed), "mdtensor.tuning_scope": scope,
        "mdtensor.tuning_loaded": "yes" if scope in tune.DYNAMIC else "no",
        "mdtensor.tuning_expect": expect,
    })
    if scope != tune.STATIC:
        context["mdtensor.tuning_idle_us"] = "0"
        context["mdtensor.tuning_burst_calls"] = "0"
    op = "add_static" if scope == tune.STATIC else "add"
    row = dict(run_name=f"{op}/ps/{request}/{n}/real_time", threads=1, iterations=100,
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
                      "tuning_expect", "tuning_seed", "tuning_loaded", "flags", "shape", "dtype"):
            doc = fixture()
            doc["context"]["mdtensor." + field] = "unknown"
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(doc)

    def test_only_burst_diagnostics_can_round_to_zero(self):
        doc = fixture()
        rows = doc["benchmarks"]
        for row in rows[:-1]:
            row["iterations"] = 1
        rows[0]["real_time"] = 0
        self.assertEqual(self.check(doc, burst=True)[1], [0] + [100] * 6)
        with self.assertRaisesRegex(ValueError, "zero wall time"):
            self.check(doc)
        for value in (0, -1, 2, True, 1.0):
            rows[0]["iterations"] = value
            with self.subTest(count=value), self.assertRaisesRegex(ValueError, "iteration count"):
                self.check(doc, burst=True)
        rows[0]["iterations"] = 1
        for value in (-1, float("nan"), float("inf"), False):
            rows[0]["real_time"] = value
            with self.subTest(time=value), self.assertRaises(ValueError):
                self.check(doc, burst=True)
        for row in rows:
            row["real_time"] = row["cpu_time"] = 0
        with self.assertRaises(ValueError):
            tune.compare.medians(rows)
        self.assertEqual(self.check(doc, burst=True)[1], [0] * 7)
        rows[-1]["real_time"] = 0.1
        with self.assertRaisesRegex(ValueError, "inconsistent median"):
            self.check(doc, burst=True)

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
        records = [(32, 48, "prepared_execute", "simd"), (64, 64, "api_out", "native")]
        blob = tune.encode(123, 1, records)
        self.assertEqual(struct.unpack("<8sQIIQQIIQQII", blob[:-4]),
                         (b"MDTADD02", 123, 1, 2, 64, 64, 1, 1, 32, 48, 2, 2))
        self.assertEqual(struct.unpack("<I", blob[-4:])[0], zlib.crc32(blob[:-4]))
        self.assertEqual(len(tune.encode(123, 1, [])), 28)
        for lo, hi, workers in ((0, 4, 4), (32, 32, 1), (3, 4, 4), (5, 4, 4),
                                (31, 32, 2), (49151, 49152, 4), (65535, 65536, 8)):
            with self.assertRaises(ValueError):
                tune.encode(123, workers, [(lo, hi, "api_out", "openmp")])
        for workers in (1, 8):
            tune.encode(123, workers, [(49151, 49152, "api_out", "simd")])
        for invalid in ((48, 64, "prepared_execute", "native"), (16, 19, tune.STATIC, "simd")):
            with self.assertRaises(ValueError):
                tune.encode(123, 4, records + [invalid])


@patch("tune_add.platform.platform", new=lambda: "Linux")
@patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS="-O3", MDTENSOR_TUNING_PROFILE="old",
            MDTENSOR_TUNING_EXPECT="miss", MDTENSOR_TUNING_IDLE_US="999")
class Pipeline(unittest.TestCase):
    def calibrate(self, *, sizes=(32,), static=False, reject=None, budget=0,
                  fast_miss_from=None, idle_us=0, objective="steady", prepared_time=0.095):
        # Read the actual bytes passed to the mock subprocess. This oracle
        # does not depend on the tuner's in-memory candidate representation.
        calls = []

        def benchmark(command, *, env, **kwargs):
            flags = dict(arg.split("=", 1) for arg in command if "=" in arg)
            n, request = int(flags["--range_start"]), flags["--backend"]
            scope, expect = env["MDTENSOR_TUNING_SCOPE"], env["MDTENSOR_TUNING_EXPECT"]
            seed = int(env["MDTENSOR_TUNING_SEED"])
            calls.append((seed, scope, expect))
            baseline = "simd" if n >= 32 else "native"
            winner = "native" if n >= 32 else "simd"
            selected = baseline if request == "auto" else request
            if scope in tune.DYNAMIC:
                self.assertEqual(request, "auto")
                trial = Path(env["MDTENSOR_TUNING_PROFILE"]).read_bytes()
                rows = list(struct.iter_unpack("<QQII", trial[24:-4]))
                found = [b for lo, hi, s, b in rows if lo <= n <= hi and s == tune.SCOPES[scope]]
                self.assertEqual(expect, "hit" if found else "miss")
                if found:
                    self.assertEqual(found, [tune.BACKENDS[winner]])
                    selected = winner
            else:
                self.assertNotIn("MDTENSOR_TUNING_PROFILE", env)
                self.assertEqual(expect, "none")
            time = 0.10
            if expect == "miss" and fast_miss_from is not None and seed >= fast_miss_from:
                time = 0.07
            elif selected == winner:
                time = prepared_time if scope == "prepared_execute" else 0.08
                if reject and reject(n, seed, scope):
                    time = 0.20
            doc = fixture(n, request, selected, seed, scope, expect)
            self.assertEqual(env.get("MDTENSOR_TUNING_IDLE_US"), str(idle_us) if idle_us else None)
            if idle_us:
                doc["context"]["mdtensor.tuning_idle_us"] = str(idle_us)
            for row in doc["benchmarks"]:
                row["real_time"] = time
                if idle_us:
                    # The candidate wins discovery, but a hit after an idle
                    # period loses to AUTO on previously unseen inputs.
                    row["first_call_ns"] = 1000 * time
                    row["idle_call_ns"] = 200 if expect == "hit" else 1000 * time
            Path(flags["--benchmark_out"]).write_text(json.dumps(doc))
            return tune.subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as directory, patch.object(tune.subprocess, "run", benchmark):
            out = Path(directory)
            tune.calibrate(argparse.Namespace(
                executable=Path(__file__), sizes=sizes, output=out, static=static,
                probe_budget=budget, exact_only=static, validate_all=False, min_time=0.05,
                progress_interval=0, idle_us=idle_us, resume=False,
                objective="full" if static else objective))
            doc = json.loads((out / "profile.json").read_text())
            self.assertEqual((out / "profile.bin").read_bytes(), tune.encode(123, 1, doc["intervals"]))
            self.assertEqual(len(list((out / "runs").glob("*.json"))), len(calls))
            self.assertEqual(doc["objective"], "full" if static else objective)
            with (out / "states.csv").open(newline="") as stream:
                approved = [(int(r["n"]), r["scope"], r["state"]) for r in csv.DictReader(stream)
                            if r["approved"] == "True"]
            self.assertEqual(approved, [(r["n"], r["scope"], doc["objective"])
                                        for r in doc["audits"][-1]["rows"] if r["hit"]])
            for filename in ("states.csv", "final.csv", "validation.csv"):
                with (out / filename).open(newline="") as stream:
                    reader = csv.DictReader(stream)
                    self.assertTrue({"n", "scope", "plain_ns", "tuned_ns", "control_ns",
                                     "ratio_1", "control_ratio_1", "gate_ratio_5"}
                                    .issubset(reader.fieldnames))
                    self.assertTrue(list(reader))
            return doc, calls

    def test_failed_replay_preserves_existing_sample_export(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            args = argparse.Namespace(executable=Path(__file__), sizes=[32], output=out,
                                      static=False, progress_interval=0, idle_us=0, resume=False,
                                      min_time=.05, validate_all=False, exact_only=True,
                                      probe_budget=0, objective="steady")

            def invoke(path, *args):
                path.write_text(json.dumps(fixture(scope="plain")))

            with patch.object(tune.Session, "invoke", side_effect=invoke):
                with tune.Progress(args) as log:
                    session = tune.Session(args, log, out)
                    session.measure(32, "auto", 1, "plain")
                samples = out / "samples.jsonl"
                original = samples.read_bytes()
                self.assertTrue(original)
                next((out / "runs").glob("*.json")).write_text("{}")
                args.resume = True
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    tune.calibrate(args)
                self.assertEqual(samples.read_bytes(), original)

    def test_export_only_the_accepted_scope(self):
        doc, calls = self.calibrate()
        self.assertEqual(doc["intervals"], [[32, 32, "api_out", "native"]])
        self.assertEqual(calls[9:18], [
            (100, "plain", "none"), (100, "api_out", "hit"), (100, "api_out", "miss"),
            (102, "api_out", "hit"), (102, "api_out", "miss"), (102, "plain", "none"),
            (104, "api_out", "miss"), (104, "plain", "none"), (104, "api_out", "hit")])
        prepared = doc["validation"][1]
        self.assertEqual(prepared["prepare_ns"], 25.0)
        self.assertEqual(prepared["control_prepare_ns"], 25.0)
        self.assertEqual(prepared["break_even_calls"], 5)
        final = doc["audits"][-1]["rows"]
        self.assertEqual([r["status"] for r in final], ["miss", "miss", "accepted", "miss"])
        self.assertEqual(final[2]["speedup"], 1.25)
        self.assertEqual(final[2]["baseline_ns"], 100.0)
        self.assertEqual(final[2]["control_ns"], 100.0)

    def test_holdout_requires_a_win_against_the_same_scope_miss(self):
        doc, _ = self.calibrate(fast_miss_from=100)
        row = doc["validation"][0]
        self.assertEqual(row["reason"], "control")
        self.assertEqual(row["ratios"], [0.8] * 5)
        self.assertEqual(row["control_ratios"], [80 / 70] * 5)
        self.assertEqual(row["gate_ratios"], row["control_ratios"])
        self.assertEqual(doc["intervals"], [])

    def test_final_audit_rejects_a_new_loss_against_the_miss(self):
        doc, _ = self.calibrate(fast_miss_from=1000)
        self.assertEqual(doc["validation"][0]["reason"], "accepted")
        first, retry = doc["audits"]
        row = next(r for r in first["rows"] if r["hit"])
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(row["speedup"], 1.25)
        self.assertLess(row["control_speedup"], 1)
        self.assertTrue(all(r["status"] == "miss" for r in retry["rows"]))
        self.assertEqual(doc["intervals"], [])

    def test_only_the_requested_state_can_authorize_a_hit(self):
        for objective in ("steady", "initial", "first_call", "idle"):
            with self.subTest(objective=objective):
                doc, _ = self.calibrate(idle_us=25, objective=objective)
                states = doc["validation"][0]["states"]
                self.assertTrue(states["steady"]["passed"])
                self.assertTrue(states["first_call"]["passed"])
                self.assertFalse(states["idle"]["passed"])
                expected = [] if objective == "idle" else [[32, 32, "api_out", "native"]]
                self.assertEqual(doc["intervals"], expected)

    def test_interval_and_interior_rollback(self):
        doc, _ = self.calibrate(sizes=(32, 48))
        self.assertEqual(doc["intervals"], [[32, 48, "api_out", "native"]])
        self.assertEqual(doc["interior"][0]["n"], 40)
        self.assertEqual([(s["lo"], s["hi"]) for s in doc["cost_segments"]],
                         [(32, 40), (40, 48)])
        self.assertEqual(doc["cost_segments"][0]["tuned_ns"]["at_lo"], 80.0)
        doc, _ = self.calibrate(sizes=(32, 48), reject=lambda n, *_: n == 40)
        self.assertEqual(doc["intervals"], [[n, n, "api_out", "native"] for n in (32, 48)])
        self.assertEqual(doc["interior"][0]["reason"], "holdout")
        self.assertEqual([(s["lo"], s["hi"]) for s in doc["cost_segments"]],
                         [(32, 32), (48, 48)])

    def test_remeasure_every_change_in_the_final_table(self):
        doc, _ = self.calibrate(sizes=(32, 48), reject=lambda n, seed, _: n == 32 and seed >= 1000)
        self.assertEqual(len(doc["audits"]), 3)
        self.assertEqual(doc["intervals"], [[n, n, "api_out", "native"] for n in (40, 48)])
        self.assertFalse(any(r["status"] == "rejected" for r in doc["audits"][-1]["rows"]))

    def test_passed_interior_survives_failure_in_another_gap(self):
        doc, _ = self.calibrate(sizes=(32, 48, 64), reject=lambda n, *_: n == 56)
        self.assertEqual([(r["n"], r["reason"]) for r in doc["interior"]],
                         [(40, "accepted"), (56, "holdout")])
        expected = (32, 40, 48, 64)
        self.assertEqual(doc["intervals"], [[n, n, "api_out", "native"] for n in expected])
        self.assertEqual([(s["lo"], s["hi"]) for s in doc["cost_segments"]],
                         [(n, n) for n in expected])

    def test_split_never_promotes_a_probe_that_lost_in_the_audit(self):
        doc, _ = self.calibrate(sizes=(32, 48, 64), prepared_time=0.08,
                                reject=lambda n, seed, scope: (n, seed, scope) == (40, 1000, "api_out"))
        self.assertEqual(len(doc["audits"]), 2)
        self.assertEqual(doc["intervals"],
                         [[n, n, "api_out", "native"] for n in (32, 48, 56, 64)]
                         + [[32, 64, "prepared_execute", "native"]])

    def test_promoted_singleton_must_pass_a_new_audit(self):
        def noisy(n, seed, scope):
            return (n, seed) in {(32, 1000), (40, 1020)}

        doc, _ = self.calibrate(sizes=(32, 48), reject=noisy)
        first, second, third = doc["audits"]
        self.assertEqual(first["intervals"], [[32, 48, "api_out", "native"]])
        self.assertIn([40, 40, "api_out", "native"], second["intervals"])
        self.assertEqual(third["intervals"], [[n, n, "api_out", "native"] for n in (32, 48)])

    def test_conservative_retry_includes_consistently_winning_interiors(self):
        def noisy(n, seed, scope):
            return (n, seed) in {(32, 1000), (128, 1020), (512, 1040)}

        doc, _ = self.calibrate(sizes=(32, 48, 128, 512), reject=noisy)
        self.assertEqual(len(doc["audits"]), 4)
        self.assertEqual(doc["intervals"], [[n, n, "api_out", "native"] for n in (40, 48)])

    def test_repeated_rejections_keep_only_revalidated_stable_anchors(self):
        def noisy(n, seed, scope):
            return seed == {32: 1000, 128: 1020, 512: 1040}.get(n)

        sizes = (32, 128, 512, 2048)
        doc, _ = self.calibrate(sizes=sizes, reject=noisy)
        self.assertEqual(doc["intervals"], [[2048, 2048, "api_out", "native"]])
        self.assertEqual(len(doc["audits"]), 4)
        doc, _ = self.calibrate(sizes=sizes, reject=lambda n, seed, scope:
                                noisy(n, seed, scope) or (n == 2048 and seed == 1060))
        self.assertEqual(doc["intervals"], [])
        self.assertEqual(len(doc["audits"]), 5)
        self.assertTrue(all(r["status"] == "miss" for r in doc["audits"][-1]["rows"]))

    def test_static_plain_only_keeps_costs_and_headers(self):
        doc, _ = self.calibrate(static=True, reject=lambda *args: True)
        self.assertFalse(doc["intervals"])
        row = doc["audits"][-1]["rows"][0]
        self.assertEqual(row["status"], "plain_only")
        self.assertEqual(row["states"]["full"]["plain_ns"], row["plain_ns"])

    def test_static_exact_and_adaptive_dynamic(self):
        doc, calls = self.calibrate(static=True, sizes=(7, 32))
        self.assertEqual(doc["intervals"], [[7, 7, "static_add", "simd"],
                                            [32, 32, "static_add", "native"]])
        self.assertTrue(all(s == "static_add" and e == "none" for _, s, e in calls))
        doc, _ = self.calibrate(sizes=(16, 48), budget=1)
        self.assertEqual(len(doc["adaptive_sizes"]), 1)
        self.assertTrue(doc["crossovers"])


if __name__ == "__main__":
    unittest.main()
