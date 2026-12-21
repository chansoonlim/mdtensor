#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure the four add loops against a completed dynamic profile."""

import argparse
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from statistics import median

import tune_add as add
from progress import atomic_json, digest

PATHS = ("plain", "direct", "prepared", "executor")
SMALL = (1, 7, 12, 16, 24, 31, 32, 64, 96, 128)


def load(directory):
    def read(name):
        return json.loads((directory / name).read_text())

    doc = read("profile.json")
    manifest = read("manifest.json")
    reference = manifest["context"]
    key = add.environment(reference)
    records = doc["intervals"]
    data = (directory / "profile.bin").read_bytes()
    if (read("progress.json")["status"] != "complete" or manifest["static"] or
            doc["format"] != add.FORMAT or manifest["format"] != add.FORMAT or
            doc["objective"] != manifest["objective"] or
            reference["mdtensor.tuning_burst_calls"] != "0" or
            reference["mdtensor.flags"] != os.environ.get("MDTENSOR_BENCHMARK_FLAGS") or
            (doc["fingerprint"], doc["workers"]) != key or
            not doc["audits"] or doc["audits"][-1]["intervals"] != records or
            any(r[2] not in add.DYNAMIC for r in records) or
            add.encode(*key, records) != data):
        raise ValueError("expected a complete matching dynamic profile and build flags")
    return reference, doc, data


def select(doc, smoke):
    """Cover all observed hit/miss combinations, including split decisions."""
    cases = {}
    records = doc["intervals"]
    for row in doc["audits"][-1]["rows"]:
        n, scope, baseline = row["n"], row["scope"], row["baseline"]
        case = cases.setdefault(n, {"plain": (False, baseline)})
        if (type(n) is not int or not 0 < n <= add.MAX_N or scope not in add.DYNAMIC or
                baseline not in add.BACKENDS or case["plain"][1] != baseline):
            raise ValueError("invalid audit length, scope or baseline")
        path = "direct" if scope == "api_out" else "prepared"
        match = next((b for lo, hi, s, b in records if s == scope and lo <= n <= hi), None)
        hit = match is not None
        if (path in case or row["hit"] is not hit or row["selected"] != (match or baseline) or
                row["status"] != ("accepted" if hit else "miss") or (hit and not row["passed"])):
            raise ValueError(f"inconsistent final audit at {scope}/{n}")
        case[path] = hit, row["selected"]

    groups = {}
    for n, case in sorted(cases.items()):
        if len(case) != 3:
            raise ValueError(f"incomplete audit at {n}")
        case["executor"] = case["prepared"]
        key = case["direct"][0], case["prepared"][0]
        groups.setdefault(key, []).append(n)
    if ((False, False) not in groups or
            any(lo not in cases or hi not in cases for lo, hi, _, _ in records)):
        raise ValueError("missing audited miss or interval endpoint")
    chosen = set()
    for sizes in groups.values():
        chosen.add(sizes[0])
        if not smoke:
            chosen.update((sizes[len(sizes) // 2], sizes[-1]))
    if not smoke:
        chosen.update(cases.keys() & set(SMALL))
    return {n: cases[n] for n in sorted(chosen)}


def summarize(report, reference, n, expected):
    ctx, rows = report["context"], report["benchmarks"]
    if (ctx["mdtensor.tuning_loaded"] != "yes" or ctx["mdtensor.dtype"] != "ps" or
            ctx["mdtensor.backend"] != "auto" or ctx["mdtensor.accuracy"] != "balanced" or
            ctx["mdtensor.tuning_openmp"] != reference["mdtensor.tuning_openmp"] or
            add.environment(ctx) != add.environment(reference)):
        raise ValueError("invalid executor context")
    add.compare.check_conditions({"context": reference, "benchmarks": []},
                                 {"context": ctx, "benchmarks": []}, strict=True)
    summaries = add.compare.medians(rows)
    add.compare.statistics(rows)
    names = {f"add_profile/ps/auto/{path}/{n}/real_time": path for path in PATHS}
    if summaries.keys() != names.keys():
        raise ValueError(f"expected four add paths at {n}")
    samples = {path: [] for path in PATHS}
    for row in rows:
        path = names[row["run_name"]]
        hit, backend = expected[path]
        if (row["label"] != f"selected={backend}" or row["threads"] != 1 or
                row["repetitions"] != add.REPETITIONS):
            raise ValueError(f"inconsistent path or backend at {path}/{n}")
        if row["run_type"] != "iteration":
            continue
        wall, _ = add.compare.timing(row)
        if (row["profile_hit"] != int(hit) or not wall or
                type(row["iterations"]) is not int or row["iterations"] <= 0 or
                type(row["repetition_index"]) is not int):
            raise ValueError(f"invalid execution or timing at {path}/{n}")
        samples[path].append(wall)
    times = {}
    for name, path in names.items():
        values = samples[path]
        if (len(values) != add.REPETITIONS or
                not math.isclose(median(values), summaries[name][1], rel_tol=1e-8)):
            raise ValueError(f"inconsistent samples at {path}/{n}")
        times[path] = median(values)
    return dict(n=n, direct_hit=expected["direct"][0], prepared_hit=expected["prepared"][0],
                selected={p: expected[p][1] for p in PATHS}, median_ns=times,
                executor_overhead_ns=times["executor"] - times["plain"],
                executor_over_plain=times["executor"] / times["plain"],
                executor_over_prepared=times["executor"] / times["prepared"])


def benchmark(args):
    reference, doc, data = load(args.profile_dir)
    cases = select(doc, args.smoke)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw, results = [], []
    seconds = 0.002 if args.smoke else 0.05
    with tempfile.TemporaryDirectory(dir=output) as temp:
        # Run against an immutable snapshot of the exact checked bytes.
        profile = Path(temp) / "profile.bin"
        profile.write_bytes(data)
        env = dict(os.environ, MDTENSOR_TUNING_PROFILE=str(profile))
        for index, (n, expected) in enumerate(cases.items(), 1):
            print(f"executor {index}/{len(cases)} n={n} prepared_hit={expected['prepared'][0]}",
                  flush=True)
            path = Path(temp) / f"{n}.json"
            command = [str(args.executable.absolute()), "--strict", "--probe-team",
                       "--dtype=ps", "--backend=auto", "--accuracy=balanced",
                       f"--range_start={n}", f"--range_end={n}",
                       f"--benchmark_repetitions={add.REPETITIONS}",
                       "--benchmark_enable_random_interleaving=true",
                       f"--benchmark_min_time={seconds}s", "--benchmark_out_format=json",
                       f"--benchmark_out={path}"]
            run = subprocess.run(command, env=env, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE, text=True)
            if run.returncode:
                raise ValueError(f"executor benchmark failed for {n}\n{run.stderr}")
            report = json.loads(path.read_text())
            results.append(summarize(report, reference, n, expected))
            raw.append(report)
        hits = sum(row["prepared_hit"] for row in results)
        atomic_json(output / "raw.json", raw)
        atomic_json(output / "summary.json", dict(
            fingerprint=doc["fingerprint"], workers=doc["workers"],
            profile_sha256=digest(profile), executable_sha256=digest(args.executable),
            profile_objective=doc["objective"], measurement="steady_loop",
            profile_records=len(doc["intervals"]), repetitions=add.REPETITIONS,
            min_time=seconds, prepared_hits=hits, prepared_misses=len(results) - hits,
            rows=results))
    print(f"{hits} executor hits, {len(results) - hits} misses in {output}")
    if not hits:
        print("No accepted prepared choice. Only executor fallback was measured.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="benchmarks/math/add/miss")
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        benchmark(args)
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
