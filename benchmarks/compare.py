#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare Google Benchmark JSON files produced with --benchmark_repetitions=7.

Run the same sizes, dtypes, filters and thread settings in both builds. Use
--benchmark_out=before.json --benchmark_out_format=json, repeat for after.json,
then run python3 benchmarks/compare.py before.json after.json > comparison.csv.
A time ratio below 1 means the candidate was faster. No timing threshold is
imposed. CPU time for OpenMP is the benchmark thread's time, not the team sum.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def medians(rows):
    """Use exactly one Google Benchmark median per measured name."""
    result = {}
    individual = set()
    for row in rows:
        if row.get("error_occurred") or row.get("skipped"):
            raise ValueError(f"failed or skipped benchmark {row['run_name']}")
        if row["run_type"] == "iteration":
            individual.add(row["run_name"])
            continue
        if row["aggregate_name"] != "median":
            continue
        name = row["run_name"]
        scale = {"ns": 1, "us": 1000, "ms": 10**6, "s": 10**9}[row["time_unit"]]
        wall, cpu = row["real_time"] * scale, row["cpu_time"] * scale
        if not all(math.isfinite(t) and t > 0 for t in (wall, cpu)):
            raise ValueError(f"invalid timing for {name}")
        if name in result or not row.get("label"):
            raise ValueError(f"duplicate name or missing backend label for {name}")
        result[name] = row["label"], wall, cpu
    if not result or individual - result.keys():
        raise ValueError("missing median rows, use --benchmark_repetitions=7")
    return result


def compare(before, after):
    if before.keys() != after.keys():
        missing = sorted(before.keys() ^ after.keys())
        raise ValueError(f"unmatched benchmarks {missing}")
    for name, (label, wall, cpu) in before.items():
        new_label, new_wall, new_cpu = after[name]
        yield (name, label, new_label, wall, new_wall, new_wall / wall,
               cpu, new_cpu, new_cpu / cpu)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        before = medians(json.loads(args.before.read_text())["benchmarks"])
        after = medians(json.loads(args.after.read_text())["benchmarks"])
        rows = list(compare(before, after))
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout)
    writer.writerow(("run_name", "before_label", "after_label", "before_wall_ns",
                     "after_wall_ns", "wall_ratio", "before_cpu_ns", "after_cpu_ns",
                     "cpu_ratio"))
    writer.writerows(rows)
