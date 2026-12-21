# SPDX-License-Identifier: Apache-2.0
"""Exercise the burst CLI, checkpoint replay and schedule with known timings."""

import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zlib

from test_tune_add import fixture
import tune_add
import tune_bursts
import export_plan


@patch.dict("os.environ", MDTENSOR_BENCHMARK_FLAGS="-O3", MDTENSOR_TUNING_IDLE_US="999",
            MDTENSOR_TUNING_BURST_CALLS="99", MDTENSOR_TUNING_PROFILE="stale")
@patch("tune_add.platform.platform", new=lambda: "Linux")
class Bursts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.interrupt = None
        self.setup_ns = {}

    def table(self, data, magic=b"MDTADD02"):
        self.assertEqual(struct.unpack_from("<I", data, len(data) - 4)[0], zlib.crc32(data[:-4]))
        tag, fp, workers, count = struct.unpack_from("<8sQII", data)
        self.assertEqual((tag, fp, workers), (magic, 123, 2))
        if tag == b"MDTSEQ01":
            return count
        rows = list(struct.iter_unpack("<QQII", data[24:-4]))
        self.assertEqual(len(rows), count)
        return rows

    def benchmark(self, command, *, env, **kwargs):
        flags = dict(x.split("=", 1) for x in command if "=" in x)
        n, request = int(flags["--range_start"]), flags["--backend"]
        gap = int(env.get("MDTENSOR_TUNING_IDLE_US", "0"))
        calls = int(env.get("MDTENSOR_TUNING_BURST_CALLS", "0"))
        if (gap, calls) == self.interrupt:
            raise KeyboardInterrupt
        scope, expect = env["MDTENSOR_TUNING_SCOPE"], env["MDTENSOR_TUNING_EXPECT"]
        selected = ("simd" if n >= 32 else "native") if request == "auto" else request
        if scope in ("api_out", "prepared_execute"):
            records = self.table(Path(env["MDTENSOR_TUNING_PROFILE"]).read_bytes())
            target = 1 if scope == "api_out" else 2
            hits = [b for lo, hi, s, b in records if lo <= n <= hi and s == target]
            self.assertEqual(expect, "hit" if hits else "miss")
            if hits:
                selected = {1: "native", 3: "openmp"}[hits[0]]
        else:
            self.assertNotIn("MDTENSOR_TUNING_PROFILE", env)
        doc = fixture(n, request, selected, int(env["MDTENSOR_TUNING_SEED"]), scope, expect)
        doc["context"].update(dict.fromkeys(tune_add.compare.OPENMP, "unset"))
        doc["context"].update({
            "mdtensor.tuning_openmp": "yes", "mdtensor.openmp": "201511",
            "mdtensor.omp_dynamic": "false", "mdtensor.omp_probe_team": "2",
            "mdtensor.omp_max_threads": "2", "mdtensor.tuning_workers": "2",
            "mdtensor.omp_probe_affinity": "0|1", "mdtensor.tuning_idle_us": str(gap),
            "mdtensor.tuning_burst_calls": str(calls)})
        if calls:
            self.assertEqual(flags["--benchmark_min_time"], "1x")
            # All ordinary repetition means are 100 ns. Only the independently
            # measured burst prefers native initially and OpenMP after idle.
            ns = {"simd": 100, "native": 110 if gap else 70, "openmp": 80 if gap else 120}
            if gap and calls == 1 and expect == "miss":
                ns["simd"] = 75
            for row in doc["benchmarks"]:
                row["iterations"] = 1
                row["burst_ns"] = calls * ns[selected]
                # The extra n=1 audit miss can be shorter than a timer tick.
                if n == 1 and getattr(self, "zero_diagnostics", False):
                    row["real_time"] = row["cpu_time"] = 0
                if scope == "prepared_execute":
                    if (getattr(self, "cheap_plan", False) and
                            int(env["MDTENSOR_TUNING_SEED"]) in tune_bursts.PREPARE_SEEDS):
                        row["burst_ns"] = 100
                    row["burst_prepare_ns"] = 90 if gap else 45  # ordinary warm preparation is 25
                    seed = int(env["MDTENSOR_TUNING_SEED"])
                    if seed in self.setup_ns:
                        row["burst_prepare_ns"] = self.setup_ns[seed]
                        row["burst_ns"] = 99999  # must not enter gates or predictions
        Path(flags["--benchmark_out"]).write_text(json.dumps(doc))
        return subprocess.CompletedProcess(command, 0)

    def run_cli(self, module, out, *args):
        argv = ["tune", __file__, "--output", str(out), "--sizes", "32",
                "--progress-interval", "0", *args]
        with patch.object(sys, "argv", argv), patch.object(subprocess, "run", self.benchmark):
            module.main()

    def test_audited_tables_and_costs_survive_an_interrupted_grid(self):
        steady, out = self.root / "steady", self.root / "burst"
        self.run_cli(tune_add, steady, "--idle-us", "0", "--exact-only")
        # Deliberately measure in a different order than the serialized keys.
        options = ("--steady", str(steady), "--gaps-us", "1000", "0", "--calls", "4", "1")
        self.interrupt = (1000, 1)
        with self.assertRaisesRegex(SystemExit, "Interrupted"):
            self.run_cli(tune_bursts, out, *options)
        self.assertFalse((out / "schedule.bin").exists())
        completed = len(list((out / "runs").glob("*.json")))
        self.assertGreater(completed, 0)
        self.interrupt = None
        self.run_cli(tune_bursts, out, *options, "--resume")
        progress = json.loads((out / "progress.json").read_text())
        self.assertEqual((progress["status"], progress["replayed"]), ("complete", completed))
        samples = [json.loads(r) for r in (out / "samples.jsonl").read_text().splitlines()]
        self.assertEqual(len(samples), progress["reports"])
        self.assertEqual(len({r["file"] for r in samples}), len(samples))
        doc = json.loads((out / "profile.json").read_text())
        cases = {(c["idle_us"], c["calls"]): c for c in doc["cases"]}
        self.assertEqual(doc["approved_counts"], [
            dict(idle_us=0, n=32, scope="api_out", backend="native", calls=[1, 4]),
            dict(idle_us=0, n=32, scope="prepared_execute", backend="native", calls=[4]),
            dict(idle_us=1000, n=32, scope="api_out", backend="openmp", calls=[4])])
        self.assertEqual(set(cases), {(r["idle_us"], r["calls"]) for r in samples})
        self.assertEqual(cases[1000, 1]["validation"][0]["reason"], "control")
        self.assertEqual(cases[1000, 4]["validation"][1]["tuned_ns"], 410)
        plan = cases[0, 1]["validation"][1]
        self.assertEqual((plan["reason"], plan["tuned_ns"]), ("holdout", 115))

        with (out / "costs.csv").open(newline="") as f:
            costs = list(csv.DictReader(f))
        self.assertEqual(len(costs), 8)
        plan = next(r for r in costs if (r["idle_us"], r["calls"], r["scope"])
                    == ("0", "4", "prepared_execute"))
        # The prediction 70 + 3*100 + 45 exceeds plain. The measured total
        # of 4*70 + 45 passes because preparation is charged only once.
        self.assertEqual([float(plan[k]) for k in ("predicted_ns", "measured_ns", "per_call_ns",
                                                  "plain_ns", "control_ns", "prepare_ns")],
                         [415, 325, 81.25, 400, 445, 45])
        self.assertEqual(plan["prediction_source"], "first_plus_steady")
        omp = next(r for r in costs if (r["idle_us"], r["calls"], r["scope"])
                   == ("1000", "4", "api_out"))
        self.assertEqual((omp["prediction_source"], omp["prediction_request"]),
                         ("openmp_group", "openmp"))
        self.assertEqual([float(omp[k]) for k in ("predicted_prepare_ns", "predicted_ns",
                                                  "linear_ns", "error_pct")], [0, 320, 380, 0])
        self.assertEqual(float(omp["linear_error_pct"]), 18.75)

        data = (out / "schedule.bin").read_bytes()
        count = self.table(data, b"MDTSEQ01")
        pos, entries = 24, []
        for _ in range(count):
            calls, gap, size = struct.unpack_from("<III", data, pos)
            pos += 12
            entries.append(((gap, calls), self.table(data[pos:pos + size])))
            pos += size
        self.assertEqual(pos, len(data) - 4)
        self.assertEqual(entries, [
            ((0, 0), []), ((0, 1), [(32, 32, 1, 1)]),
            ((0, 4), [(32, 32, 1, 1), (32, 32, 2, 1)]),
            ((1000, 1), []), ((1000, 4), [(32, 32, 1, 3)])])

    def test_export_includes_only_audited_scopes_and_exact_keys(self):
        dynamic, out = self.root / "dynamic", self.root / "bursts"
        self.run_cli(tune_add, dynamic, "--idle-us", "0", "--exact-only")
        self.run_cli(tune_bursts, out, "--steady", str(dynamic), "--gaps-us", "1000", "0",
                     "--calls", "4", "1")
        data = export_plan.build_plan(self.root)
        schedule = (out / "schedule.bin").read_bytes()
        self.assertEqual(struct.unpack_from("<8sII", data), (b"MDTPLN01", len(schedule), 3))
        self.assertEqual(data[16:16 + len(schedule)], schedule)
        self.assertEqual(struct.unpack_from("<I", data, len(data) - 4)[0], zlib.crc32(data[:-4]))
        rows = list(struct.iter_unpack("<IIQQQ", data[16 + len(schedule):-4]))
        self.assertEqual(rows, [(0, 1, 32, 70000, 0), (0, 4, 32, 280000, 325000),
                                (1000, 4, 32, 320000, 0)])
        (out / "schedule.bin").write_bytes(schedule[:-1])
        with self.assertRaisesRegex(ValueError, "schedule mismatch"):
            export_plan.build_plan(self.root)

    def test_dual_hit_can_prefer_prepared_on_independent_seeds(self):
        self.cheap_plan = True
        out = self.root / "bursts"
        self.run_cli(tune_bursts, out, "--calls", "4", "--gaps-us", "0")
        data = export_plan.build_plan(self.root)
        self.assertEqual(struct.unpack("<IIQQQ", data[-36:-4]), (0, 4, 32, 280000, 145000))
        with (out / "costs.csv").open(newline="") as f:
            scopes = list(csv.DictReader(f))
        self.assertEqual([float(r["measured_ns"]) for r in scopes], [280, 325])
        self.assertEqual([float(r["scope_group_ns"]) for r in scopes], [280, 145])

    def test_separate_preparation_seeds_on_hit_and_miss(self):
        out = self.root / "burst"
        self.setup_ns = {11: 200, 13: 30, 15: 20}
        options = ("--gaps-us", "1000", "--calls", "4", "16")
        self.run_cli(tune_bursts, out, *options)
        with (out / "costs.csv").open(newline="") as f:
            miss, hit = [r for r in csv.DictReader(f) if r["scope"] == "prepared_execute"]
        self.assertEqual((miss["hit"], miss["prediction_request"], miss["prediction_source"]),
                         ("False", "auto", "unavailable"))
        self.assertEqual(float(miss["exact_group_ns"]), 430)
        self.assertEqual((hit["hit"], hit["prediction_source"], hit["linear_ns"]),
                         ("True", "openmp_group", ""))
        self.assertEqual([float(hit[k]) for k in ("predicted_prepare_ns", "prepare_ns",
                                                  "predicted_ns", "measured_ns")],
                         [30, 90, 1310, 1370])
        self.assertAlmostEqual(float(hit["error_pct"]), -6000 / 1370)
        before = (out / "costs.csv").read_bytes()
        self.run_cli(tune_bursts, out, *options, "--resume")
        self.assertEqual((out / "costs.csv").read_bytes(), before)

    def test_auto_openmp_uses_exact_auto_group(self):
        row = dict(n=32, scope="api_out", baseline="openmp", selected="openmp", hit=False,
                   prepare_ns=None, tuned_ns=98, plain_ns=91, control_ns=99, speedup=0.9,
                   control_speedup=1.0, gate_ratios=[1.1])
        model = dict(n=32, candidate="simd",
                     costs={"auto": dict(median_ns=90), "openmp": dict(median_ns=70)})
        case = dict(calls=4, idle_us=100, models=[model], audits=[dict(rows=[row])],
                    validation=[dict(n=32, scope="api_out", reason="discovery")])
        result, = tune_bursts.cost_rows([case], None)
        self.assertEqual((result["predicted_ns"], result["prediction_request"]), (90, "auto"))

    def test_zero_diagnostic_times_on_extra_miss_and_replay(self):
        self.zero_diagnostics = True
        out = self.root / "burst"
        options = ("--gaps-us", "0", "--calls", "1")
        self.run_cli(tune_bursts, out, *options)
        original = (out / "schedule.bin").read_bytes()
        samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
        miss = next(x for x in samples if x["file"] == "g0-k1-1-1000-auto-plain.json")
        self.assertEqual(miss["wall_ns"], [0] * 7)
        self.assertEqual(miss["costs"], {"burst": 70})
        self.run_cli(tune_bursts, out, *options, "--resume")
        self.assertEqual((out / "schedule.bin").read_bytes(), original)
        self.assertEqual(len(samples), json.loads((out / "progress.json").read_text())["replayed"])

    def test_measured_bursts_without_first_or_steady_probes(self):
        out = self.root / "burst"
        self.run_cli(tune_bursts, out, "--gaps-us", "0", "--calls", "4")
        self.assertEqual(self.table((out / "schedule.bin").read_bytes(), b"MDTSEQ01"), 1)
        with (out / "costs.csv").open(newline="") as f:
            direct, plan = csv.DictReader(f)
        for row, measured in ((direct, 280), (plan, 325)):
            self.assertEqual((row["first_ns"], row["steady_ns"], row["predicted_ns"]), ("", "", ""))
            self.assertEqual(float(row["measured_ns"]), measured)


if __name__ == "__main__":
    unittest.main()
