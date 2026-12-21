#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the two robotics smoke reports on the CI host, without timing gates."""

import csv
import math
import sys
from pathlib import Path


def workloads():
    for n in (6, 7):
        for batch in (1, 4):
            cases = ("dense", "coupled", "mixed") if batch == 4 else (
                "dense", "diagonal", "cancellation", "range", "coupled")
            for rhs in ((3, n) if batch == 4 else (1, 3, n)):
                for case in cases:
                    for policy in ("fast", "balanced", "accurate"):
                        for scope in ("api", "kernel"):
                            yield ("inv" if rhs == n else "solve", str(n),
                                   str(rhs), str(batch), case, policy, scope)


def check(path, timing):
    missing = set(workloads())
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[k] for k in ("operation", "order", "rhs", "batch",
                                         "case", "accuracy", "scope"))
            if key not in missing or None in row or None in row.values():
                raise ValueError(f"Unexpected row in {path}: {row}")
            missing.remove(key)
            batch = int(row["batch"])
            rejected, inaccurate = int(row["rejected"]), int(row["inaccurate"])
            bad = rejected + inaccurate
            valid = (0 <= rejected <= bad <= batch and
                     float(row["rejection_rate"]) == rejected / batch)
            if bad:
                valid &= (key[5] == "fast" and
                          key[4] in ("cancellation", "range", "coupled", "mixed"))
                if key[4] == "mixed":
                    valid &= bad <= 2  # Dense and diagonal must succeed.
            for label in ("max_relative_error", "max_zero_abs_error"):
                if rejected == batch:
                    valid &= not row[label]
                else:
                    error = float(row[label])
                    valid &= 0 <= error < math.inf
                    if not inaccurate:
                        # Allow for rounding to nine significant CSV digits.
                        valid &= error <= 512 * sys.float_info.epsilon * (1 + 1e-8)
            retry = row["bounded_retry_rate"]
            valid &= (0 <= float(retry) <= 1 if key[5] == "balanced" else not retry)
            if timing:
                times = [row[k] for k in ("median_ns", "p95_ns", "p99_ns", "max_ns")]
                if bad:
                    valid &= int(row["samples"]) == 0 and not any(times)
                else:
                    a, b, c, d = map(float, times)
                    valid &= int(row["samples"]) == 32 and 0 <= a <= b <= c <= d < math.inf
            else:
                valid &= int(row["new_calls"]) >= 0 and int(row["new_bytes"]) >= 0
            if not valid:
                raise ValueError(f"Inconsistent metrics in {path}: {row}")
    if missing:
        raise ValueError(f"Missing {len(missing)} workloads in {path}")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    check(directory / "latency.csv", True)
    check(directory / "allocations.csv", False)
    print("Checked robotics sample distributions, error and allocation metrics")
