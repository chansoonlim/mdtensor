#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Google Benchmark JSON files produced with --benchmark_repetitions=7.

Run the same sizes, dtypes, filters and thread settings in both builds. Use
--benchmark_out=before.json --benchmark_out_format=json, repeat for after.json,
then run python3 benchmarks/compare.py before.json after.json > comparison.csv.
A ratio below 1 means the candidate was faster. OpenMP CPU time covers the
benchmark thread only. Conditions marked unknown need independent verification.
Use --probe-team on both OpenMP runs to compare worker CPU masks in thread
order. The probe measures the setup team, which can change with dynamic teams.
Use --strict to require complete, matching conditions.
"""

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path


def timing(row):
    scale = {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}[row["time_unit"]]
    wall, cpu = row["real_time"], row["cpu_time"]
    if any(type(t) not in (int, float) or not math.isfinite(t * scale) or t < 0
           for t in (wall, cpu)):
        raise ValueError(f"invalid timing for {row['run_name']}")
    return wall * scale, cpu * scale


def medians(rows, *, allow_zero=False):
    """Require positive medians for ratios. Diagnostic clocks can round to zero."""
    result = {}
    names = set()
    for row in rows:
        if row.get("error_occurred") or row.get("skipped"):
            raise ValueError(f"failed or skipped benchmark {row.get('run_name')}")
        if row["run_type"] not in ("iteration", "aggregate"):
            raise ValueError(f"unknown run type {row['run_type']}")
        # Complexity fits describe a whole family with no measured size.
        kind = row["aggregate_name"] if row["run_type"] == "aggregate" else None
        if kind in ("BigO", "RMS"):
            continue
        name = row["run_name"]
        names.add(name)
        if kind != "median":
            continue
        wall, cpu = timing(row)
        if not allow_zero and (not wall or not cpu):
            raise ValueError(f"invalid timing for {name}")
        if name in result or not row.get("label"):
            raise ValueError(f"duplicate name or missing backend label for {name}")
        result[name] = row["label"], wall, cpu
    missing = names - result.keys()
    if not result or missing:
        raise ValueError(f"missing median rows {sorted(missing)}, use --benchmark_repetitions=7")
    return result


def compare(before, after):
    if before.keys() != after.keys():
        missing = sorted(before.keys() ^ after.keys())
        raise ValueError(f"unmatched benchmarks {missing}")
    for name, (label, wall, cpu) in before.items():
        new_label, new_wall, new_cpu = after[name]
        yield (name, label, new_label, wall, new_wall, new_wall / wall,
               cpu, new_cpu, new_cpu / cpu)


# The exact dtype, requested backend, size and variant are in the matched
# run_name. A filter on --backend=all may intentionally select only AUTO.
CONTEXT = ("host_name", "num_cpus", "library_version", "library_build_type",
           "mdtensor.cpu", "mdtensor.affinity", "mdtensor.compiler",
           "mdtensor.cplusplus", "mdtensor.flags", "mdtensor.fp",
           "mdtensor.shape", "mdtensor.layout", "mdtensor.openmp",
           "mdtensor.accuracy")
OPENMP = ("mdtensor.omp_num_threads", "mdtensor.omp_max_threads",
          "mdtensor.omp_thread_limit", "mdtensor.omp_dynamic",
          "mdtensor.omp_proc_bind", "mdtensor.omp_places",
          "mdtensor.omp_wait_policy", "mdtensor.gomp_cpu_affinity",
          "mdtensor.gomp_spincount", "mdtensor.kmp_blocktime",
          "mdtensor.kmp_affinity", "mdtensor.kmp_hw_subset",
          "mdtensor.omp_probe_team", "mdtensor.omp_probe_affinity")


def worker_affinity(context):
    """Require a complete, ordered list of Linux CPU masks for the probe."""
    masks = context.get("mdtensor.omp_probe_affinity")
    if not isinstance(masks, str):
        return "unknown"
    workers = masks.split("|")
    if str(len(workers)) != context.get("mdtensor.omp_probe_team"):
        return "unknown"
    for mask in workers:
        previous = -1
        for entry in mask.split(","):
            interval = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", entry)
            if not interval:
                return "unknown"
            start, stop = interval.groups()
            end = int(stop or start)
            if not previous < int(start) <= end:
                return "unknown"
            previous = end
    return masks


def check_conditions(before, after, allow_mismatch=False, *, strict=False):
    """Compare stable fields only. Runtime clock and load naturally vary."""
    left, right = before.get("context", {}), after.get("context", {})
    keys = CONTEXT
    # The short FAST norm dispatch depends on the active FP environment.
    if any(r.get("run_name", "").startswith("norm/") for r in before["benchmarks"]):
        keys += ("mdtensor.protect_subnormals",)
    if left.get("mdtensor.openmp") != "disabled" or right.get("mdtensor.openmp") != "disabled":
        keys += OPENMP

    missing, different = set(), set()

    def check(key, a, b):
        if a in (None, "", "unknown") or b in (None, "", "unknown"):
            missing.add(key)
        elif a != b:
            # A probe on only one side may warm up just that worker pool.
            different.add(f"{key}={a!r} vs {b!r}")
        elif a == "unmeasured":
            missing.add(key)

    for key in keys:
        if key == "mdtensor.omp_probe_affinity":
            check(key, worker_affinity(left), worker_affinity(right))
        else:
            check(key, left.get(key), right.get(key))

    def metrics(document):
        return {r["run_name"]: r for r in document["benchmarks"]
                if r["run_type"] == "aggregate" and r["aggregate_name"] == "median"}

    # Google Benchmark threads count the harness workers, independently of
    # the library's OpenMP configuration.
    previous = metrics(before)
    for name, row in metrics(after).items():
        for key in ("threads", "repetitions"):
            check(key, previous[name].get(key), row.get(key))

    if different:
        message = "different benchmark conditions: " + ", ".join(sorted(different))
        if not allow_mismatch:
            raise ValueError(message + " (use --allow-mismatch to compare explicitly)")
        print("warning:", message, file=sys.stderr)
    if missing:
        message = "unknown benchmark conditions: " + ", ".join(sorted(missing))
        if strict:
            raise ValueError(message)
        print("warning:", message, file=sys.stderr)
    return "mismatch" if different else "unknown" if missing else "matched"


def statistics(rows):
    """Older JSON reports may contain just the medians."""
    counts, spread, samples = {}, {}, {}
    for row in rows:
        if row["run_type"] == "iteration":
            samples.setdefault(row["run_name"], []).append(row)
            continue
        if row["aggregate_name"] not in ("median", "stddev"):
            continue
        name = row["run_name"]
        if row["aggregate_name"] == "median":
            n = row.get("repetitions", "unknown")
            if n != "unknown" and (type(n) is not int or n <= 0):
                raise ValueError(f"invalid repetition count for {name}")
            counts[name] = n
        else:
            if name in spread:
                raise ValueError(f"duplicate stddev for {name}")
            spread[name] = timing(row)
    # Aggregate-only output is valid. When individual runs are present,
    # verify that the reported medians have a complete set of repetitions.
    for name, runs in samples.items():
        n = counts[name]
        if n != "unknown" and len(runs) != n:
            raise ValueError(f"missing or extra repetitions for {name}")
        indices = [row.get("repetition_index") for row in runs]
        if any(i is not None for i in indices) and set(indices) != set(range(len(runs))):
            raise ValueError(f"invalid repetition indices for {name}")
    return {name: (n, *spread.get(name, ("unknown", "unknown")))
            for name, n in counts.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--allow-mismatch", action="store_true",
                        help="report ratios even when recorded conditions differ")
    policy.add_argument("--strict", action="store_true",
                        help="reject unknown as well as mismatched conditions")
    args = parser.parse_args()
    try:
        before, after = (json.loads(p.read_text()) for p in (args.before, args.after))
        old, new = before["benchmarks"], after["benchmarks"]
        rows = list(compare(medians(old), medians(new)))
        status = check_conditions(before, after, args.allow_mismatch, strict=args.strict)
        old_stats, new_stats = statistics(old), statistics(new)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, AttributeError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout)
    writer.writerow(("run_name", "before_label", "after_label", "before_wall_ns",
                     "after_wall_ns", "wall_ratio", "before_cpu_ns", "after_cpu_ns",
                     "cpu_ratio", "conditions", "before_repetitions",
                     "before_wall_stddev_ns", "before_cpu_stddev_ns", "after_repetitions",
                     "after_wall_stddev_ns", "after_cpu_stddev_ns"))
    for row in rows:
        writer.writerow((*row, status, *old_stats[row[0]], *new_stats[row[0]]))


if __name__ == "__main__":
    main()
