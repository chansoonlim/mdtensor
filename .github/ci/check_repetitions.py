#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the add reports written by benchmark_backends.sh on the host."""

import csv
import io
import json
import subprocess
import sys
from pathlib import Path

directory = Path(sys.argv[1])
compare = Path(__file__).resolve().parents[2] / "benchmarks" / "compare.py"
for workers in ("1", "4"):
    report = json.loads((directory / f"{workers}.json").read_text())
    context = report["context"]
    if context["mdtensor.accuracy"] != "balanced":
        raise SystemExit("Unexpected default numerical policy")
    if context["mdtensor.shape"] != "n" or context["mdtensor.layout"] != "contiguous row-major":
        raise SystemExit("Unexpected add workload")
    for key in ("omp_num_threads", "omp_max_threads", "omp_thread_limit", "omp_probe_team"):
        if context[f"mdtensor.{key}"] != workers:
            raise SystemExit(f"Unexpected {key} for {workers} threads")
    if sys.platform == "linux":
        masks = context["mdtensor.omp_probe_affinity"].split("|")
        if len(masks) != int(workers) or any(not mask or not mask[0].isdigit() for mask in masks):
            raise SystemExit(f"Incomplete OpenMP worker masks for {workers} threads")
    for key in ("gomp_cpu_affinity", "kmp_affinity", "kmp_hw_subset",
                "gomp_spincount", "kmp_blocktime"):
        if f"mdtensor.{key}" not in context:
            raise SystemExit(f"Missing {key} setting")
    if context["mdtensor.omp_dynamic"] != "false":
        raise SystemExit("Expected dynamic teams disabled")

# A comparison across these environments must require explicit consent.
command = [sys.executable, "-B", str(compare), str(directory / "1.json"),
           str(directory / "4.json")]
result = subprocess.run(command, capture_output=True, text=True)
if result.returncode != 2 or result.stdout or "mdtensor.omp_thread_limit" not in result.stderr:
    raise SystemExit(f"Expected incompatible OpenMP conditions: {result.stderr}")
result = subprocess.run([*command, "--allow-mismatch"], capture_output=True, text=True)
if result.returncode:
    raise SystemExit(result.stderr)
rows = {row["run_name"]: row for row in csv.DictReader(io.StringIO(result.stdout))}
for mode in ("auto", "native", "simd", "openmp"):
    for size in (131071, 131072):
        name = f"add/ps/{mode}/{size}/real_time"
        row = rows.pop(name)
        if row["conditions"] != "mismatch":
            raise SystemExit(f"Missing conditions mismatch for {name}")
        for side in ("before", "after"):
            expected = mode
            if mode == "auto":
                expected = "openmp" if side == "after" and size == 131072 else "simd"
            if (row[f"{side}_label"] != f"selected={expected}" or
                    row[f"{side}_repetitions"] != "7" or
                    row[f"{side}_wall_stddev_ns"] == "unknown"):
                raise SystemExit(f"Unexpected {side} measurement: {row}")
if rows:
    raise SystemExit(f"Unexpected add benchmarks: {list(rows)}")
print("Checked add dispatch and seven repetitions with one and four OpenMP workers")
