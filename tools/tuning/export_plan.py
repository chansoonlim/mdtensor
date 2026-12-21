#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Bind exact add scope costs to the audited schedule for lazy evaluation."""

import argparse
import json
import math
from pathlib import Path
import struct
import tempfile
import zlib

import tune_add as add
import tune_bursts as bursts


def picoseconds(ns):
    if type(ns) not in (int, float) or not 0 < ns < 2**64 / 1000 or not math.isfinite(ns):
        raise ValueError("invalid add cost")
    return max(1, round(ns * 1000))


def completed(folder):
    if json.loads((folder / "progress.json").read_text())["status"] != "complete":
        raise ValueError(f"incomplete calibration in {folder}")
    return json.loads((folder / "profile.json").read_text())


def approved(doc):
    audit = doc["audits"][-1]
    if audit["intervals"] != doc["intervals"]:
        raise ValueError("table changed since final audit")
    seen = set()
    for row in audit["rows"]:
        n, scope = row["n"], row["scope"]
        if (n, scope) in seen or scope not in add.DYNAMIC:
            raise ValueError("duplicate or invalid scope")
        seen.add((n, scope))
        if not row["hit"]:
            if row["status"] != "miss":
                raise ValueError("unexpected audit failure")
            continue
        if (not row["passed"] or row["status"] != "accepted" or
                not any(s == scope and lo <= n <= hi and backend == row["selected"]
                        for lo, hi, s, backend in doc["intervals"])):
            raise ValueError("unapproved plan entry")
        yield row


def build_plan(run):
    source = run / "bursts"
    doc = completed(source)
    key = doc["fingerprint"], doc["workers"]
    tables, costs = {}, {}

    def record(group, row, ns):
        pair = costs.setdefault((*group, row["n"]), [0, 0])
        pair[0 if row["scope"] == "api_out" else 1] = picoseconds(ns)

    steady = None
    if doc["steady"] is not None:
        steady = completed(run / "dynamic")
        if (steady["objective"] != "steady" or steady["intervals"] != doc["steady"] or
                (steady["fingerprint"], steady["workers"]) != key):
            raise ValueError("steady profile mismatch")
        tables[0, 0] = doc["steady"]
        for row in approved(steady):
            record((0, 0), row, row["tuned_ns"])

    for case in doc["cases"]:
        group = case["idle_us"], case["calls"]
        if group in tables or not group[1]:
            raise ValueError("invalid burst key")
        tables[group] = case["intervals"]
    schedule = (source / "schedule.bin").read_bytes()
    if bursts.encode_schedule(key, tables) != schedule:
        raise ValueError("schedule mismatch")

    # Recompute predictions from source measurements, never trust a CSV edit.
    # A custom grid may lack a first/sustained term. In that case prefer the
    # audited total for that exact key over extrapolating a neighbouring key.
    predictions = {(r["idle_us"], r["calls"], r["n"], r["scope"]):
                   (r["predicted_ns"] if r["scope_group_ns"] is None else r["scope_group_ns"])
                   for r in bursts.cost_rows(doc["cases"], steady) if r["hit"]}
    for case in doc["cases"]:
        group = case["idle_us"], case["calls"]
        for row in approved(case):
            value = predictions[(*group, row["n"], row["scope"])]
            record(group, row, row["tuned_ns"] if value is None else value)

    if 20 + len(schedule) + 32 * len(costs) > 32 * 1024 * 1024:
        raise ValueError("plan exceeds 32 MiB")
    buf = bytearray(struct.pack("<8sII", b"MDTPLN01", len(schedule), len(costs)))
    buf.extend(schedule)
    for coordinates, times in sorted(costs.items()):
        buf.extend(struct.pack("<IIQQQ", *coordinates, *times))
    return bytes(buf) + struct.pack("<I", zlib.crc32(buf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="benchmark_add.sh output directory")
    args = parser.parse_args()
    try:
        data = build_plan(args.run)
        dst = args.run / "bursts/plan.bin"
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            file = Path(tmp) / "plan.bin"
            file.write_bytes(data)
            file.replace(dst)
        print(f"Lazy plan: {struct.unpack_from('<I', data, 12)[0]} exact keys in {dst}")
    except (KeyError, OSError, ValueError, IndexError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
