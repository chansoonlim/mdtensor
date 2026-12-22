#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tune and independently audit complete warm float32 expressions."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import zlib
from statistics import median

import expression_ranges as gaps
from expression_cost import AUTO, select_candidate, validate_candidate
from measure_expression import BACKENDS, DEPLOYED, MISS, ROUTES, SHORT_LIMIT, TREES, Runner
from progress import atomic_json, digest, identity

SHAPES = {key: tree[0] for key, tree in TREES.items()}
SMOKE = [7, 10922, 40960, 131073]
FULL = [7, 24, 31, 32, 33, 64, 128, 512, 1024, 4096, 8192, 10922, 12288,
        16384, 24576, 32768, 40960, 57344, 65536, 81920, 98304, 131071,
        131072, 131073, 196608, 229376, 245760, 262143, 262144, 524288, 1048576]
FORMAT = "MDTEXP01"
RANGE_FORMAT = "MDTEXP02"
EXPR_VERSION = 8


def full_sizes(cap, keys):
    sizes = set(FULL)
    for n in gaps.thresholds(cap, keys):
        if FULL[0] < n < FULL[-1]:
            sizes.update((n - 1, n, n + 1))
    return sorted(sizes)


def paths(teams):
    return [AUTO] + [(route, backend, workers) for route in ROUTES[1:]
                     for workers in teams
                     for backend in (("native", "simd") if workers == 1 else ("openmp",))]


def discovery(samples, gain):
    # Keep one materialized and one fused candidate, so extraction can
    # compare measured whole-tree alternatives with identical semantics.
    trials = []
    for fused in (False, True):
        group = {k: v for k, v in samples.items() if k == AUTO or (k[0] == "fused") == fused}
        choice, info = select_candidate(group, min_gain=gain)
        trials.append(info)
    return trials


def shortlist(trials):
    selected = [AUTO]
    for t in trials:
        if not t["winner"]:
            continue
        choice = tuple(t["winner"])
        selected.append(choice)
        if choice[0] == "prepared":
            selected.append(("direct", *choice[1:]))
    return selected


def ps(ns):
    if not math.isfinite(ns) or ns <= 0 or ns >= 2**64 / 1000:
        raise ValueError("unrepresentable measurement")
    return max(1, round(ns * 1000))


def holdout(trials, costs, gain):
    approved, diagnostics = [], []
    for t in trials:
        if not t["winner"]:
            continue
        choice = tuple(t["winner"])
        passed, audit = validate_candidate(costs[AUTO], costs[choice], min_gain=gain)
        record = dict(choice=choice, vs_auto=audit)
        if choice[0] == "prepared":
            direct = ("direct", *choice[1:])
            better, record["vs_direct"] = validate_candidate(
                costs[direct], costs[choice], min_gain=gain)
            passed &= better
        # Convert the conservative paired ratio back to time using the same
        # AUTO reference for both lowerings. No interpolation across keys.
        baseline = ps(audit["plain_ns"])
        score = ps(audit["plain_ns"] * audit["upper_ratio"])
        record.update(approved=passed and score < baseline,
                      score_ps=score, baseline_ps=baseline)
        diagnostics.append(record)
        if record["approved"]:
            approved.append((choice, score, baseline))
    # A near tie between two lowerings must not quietly undo the team
    # preference applied during discovery. A more expensive team (or fusion
    # at equal width) must earn its place in the final comparison.
    if len(approved) == 2:
        incumbent, challenger = sorted(approved, key=lambda e: (e[0][2], e[0][0] == "fused"))
        better, check = validate_candidate(costs[incumbent[0]], costs[challenger[0]],
                                           min_gain=gain)
        record = next(d for d in diagnostics if d["choice"] == challenger[0])
        record.update(incumbent=incumbent[0], vs_incumbent=check, approved=better)
        if not better:
            approved.remove(challenger)
    return approved, diagnostics


def encode(fingerprint, cap, records, intervals=()):
    count = sum(map(len, records.values()))
    if count > 65536 or not 0 < fingerprint < 2**64 or not 0 < cap < 2**31:
        raise ValueError("invalid expression profile")
    # Version 2 reuses the reserved word on each lowering of the left
    # anchor. The consumer only admits that anchor's common winning path.
    bounds = {(key, lo - 1): hi for key, lo, hi, _, _ in intervals}
    if intervals and (len(bounds) != len(intervals) or
                      not set(intervals).issubset(gaps.propose(records, cap))):
        raise ValueError("invalid expression intervals")
    magic = RANGE_FORMAT if intervals else FORMAT
    data = bytearray(struct.pack("<8sQII", magic.encode(), fingerprint, cap, count))
    for (key, n), entries in sorted(records.items()):
        previous = -1
        for (route, backend, team), score, baseline in entries:
            order = int(route == "fused")
            if (key not in SHAPES or not 0 < n < 2**31 or order <= previous
                    or route not in ROUTES[1:] or backend not in BACKENDS[1:]
                    or not 0 < score < baseline < 2**64
                    or (not 2 <= team <= cap if backend == "openmp" else team != 1)):
                raise ValueError("invalid expression record")
            previous = order
            data.extend(struct.pack("<QQIIIIQQ", key, n, ROUTES.index(route),
                                    BACKENDS.index(backend), team, bounds.get((key, n), 0),
                                    score, baseline))
    data.extend(struct.pack("<I", zlib.crc32(data)))
    return bytes(data)


def best(entries):
    # Stable order matches the C++ extractor on equal costs.
    return min(entries, key=lambda x: x[1])[0] if entries else AUTO


def gather(runner, stage, start, count, cases, model=None, expected=None):
    # Short batches limit the loss on interruption, even in the full sweep.
    values = {c: {p: [] for p in choices} for c, choices in cases.items()}
    entries = sorted(cases)
    batches = [entries[i:i+6] for i in range(0, len(entries), 6)]
    total = count * len(batches)
    began = time.monotonic()
    for i in range(count):
        for j, batch in enumerate(batches):
            step = i * len(batches) + j + 1
            point = f"{stage}-{j}"
            print(f"[{stage} {step}/{total}] seed={start+i} "
                  f"keys={len(batch)} replayed={runner.replayed} "
                  f"elapsed={time.monotonic()-began:.1f}s", flush=True)
            request = {c: cases[c] for c in batch}
            report = runner.measure(point, start+i, request, model)
            if expected is not None and runner.observed != {c: expected[c] for c in batch}:
                raise ValueError("deployed path differs from measured choice")
            for c in batch:
                for k in request[c]:
                    values[c][k].append(report[c][k])
    return values


def tune(runner, args, work):
    choices = paths(args.threads)
    cases = {(k, n): choices for k in args.keys for n in args.sizes}
    seeds, gain = args.seeds, args.min_gain
    training = gather(runner, "discovery", 1, seeds, cases)
    trials = {c: discovery(costs, gain) for c, costs in training.items()}
    checks = {c: shortlist(t) for c, t in trials.items() if any(r["winner"] for r in t)}
    validation = gather(runner, "holdout", 1001, seeds, checks)
    records, diagnostics = {}, {}
    for c, t in trials.items():
        records[c], diagnostics[c] = holdout(t, validation.get(c, {}), gain)

    proposed = (gaps.propose(records, max(args.threads))
                if getattr(args, "probe_gaps", False) else [])
    probes = {(key, n): gaps.controls(choice) for key, _, _, choice, points in proposed
              for n in points}
    interior = gather(runner, "interior", 1501, seeds, probes)
    intervals = gaps.validate(proposed, interior, gain)
    candidate = work / "expression.bin"
    audits = []
    while True:
        # Validate the serialized plan via the public C++ consumer. A failed
        # key cannot silently fall through to another unaudited choice.
        attempt = len(audits)
        blob = encode(runner.fingerprint, max(args.threads), records, intervals)
        candidate.write_bytes(blob)
        deployed = {c: best(entries) for c, entries in records.items()}
        deployed.update(dict.fromkeys(probes, AUTO))
        for key, _, _, choice, points in intervals:
            deployed.update({(key, n): choice for n in points})
        # Repeat hits and misses together so every reported comparison
        # refers to the same frozen model and the same set of seeds.
        tested = {c: [AUTO, DEPLOYED] for c in deployed}
        for c, choice in deployed.items():
            if c[1] <= SHORT_LIMIT and choice != AUTO:
                tested[c].append(MISS)
        results = gather(runner, f"audit{attempt}", 2001+attempt*seeds, seeds, tested,
                         candidate, deployed)
        rejected, report = [], []
        for c in sorted(results):
            sample = results[c]
            passed, info = validate_candidate(sample[AUTO], sample[DEPLOYED], min_gain=gain)
            row = dict(key=c[0], n=c[1], choice=deployed[c], audit=info)
            if MISS in sample:
                # A small hit must also beat the optimized plan fallback.
                better, row["vs_miss"] = validate_candidate(
                    sample[MISS], sample[DEPLOYED], min_gain=gain)
                passed &= better
            if deployed[c] != AUTO and not passed:
                rejected.append(c)
            report.append(row)
        audits.append(dict(sha256=digest(candidate), rows=report, rejected=rejected))
        if not rejected:
            break
        intervals = gaps.audit_prune(intervals, rejected)
        for c in rejected:
            if c in records:
                records[c] = []

    with (work / "candidates.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["key", "n", "route", "backend", "workers", "median_ns",
                      "speedup_vs_auto", *[f"seed_{s}_ns" for s in range(1, seeds+1)]])
        for (k, n), samples in sorted(training.items()):
            for choice, v in samples.items():
                out.writerow([k, n, *choice, median(v),
                              1 / median(x/y for x, y in zip(v, samples[AUTO])), *v])
    verified = {(r["key"], r["n"]): r for r in audits[-1]["rows"]}
    details = []
    with (work / "selection.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["key", "expression", "n", "route", "backend", "workers",
                      "score_ns", "audit_auto_ns", "audit_path_ns", "audit_speedup",
                      "audit_wins", "audit_upper_ratio", "decision"])
        for k, n in sorted(cases):
            c = (k, n)
            selected = deployed[c]
            v = verified[c]
            audited = v["audit"] if tuple(v["choice"]) == selected else None
            decision = ("accepted" if records[c] else "audit" if any(
                d["approved"] for d in diagnostics[c]) else "holdout" if c in checks
                        else "discovery")
            score = min((r[1]/1000 for r in records[c]), default=None)
            if not audited:
                raise ValueError("missing final deployment measurement")
            timing = [audited["plain_ns"], audited["chosen_ns"],
                      1 / audited["median_ratio"], audited["wins"], audited["upper_ratio"]]
            out.writerow([k, SHAPES[k], n, *selected, score, *timing, decision])
            details.append(dict(key=k, n=n, discovery=trials[c], holdout=diagnostics[c],
                                deployed=selected, records=records[c], decision=decision))
    controls = []
    for (key, n), trials_at_n in sorted(probes.items()):
        choice = trials_at_n[1]
        sample = interior[key, n]
        info = dict(key=key, n=n, choice=choice, vs_auto=validate_candidate(
            sample[AUTO], sample[choice], min_gain=gain)[1])
        if choice[0] == "prepared":
            info["vs_direct"] = validate_candidate(
                sample[trials_at_n[2]], sample[choice], min_gain=gain)[1]
        controls.append(info)
    table = dict(format=blob[:8].decode(), mode=args.mode, objective="steady", teams=args.threads,
                 intervals=[dict(key=k, first=lo, last=hi, choice=choice, probes=points)
                            for k, lo, hi, choice, points in intervals],
                 interior=controls,
                 fingerprint=runner.fingerprint, flags=args.flags, seeds=seeds, min_gain=gain,
                 min_time=args.min_time, records=sum(map(len, records.values())),
                 accepted=sum(map(bool, records.values())), sha256=digest(candidate),
                 cases=details, audits=audits)
    atomic_json(work / "profile.json", table)
    return table


def calibrate(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {root}\nBuild identity: {args.flags}", flush=True)
    key = root / "checkpoint.json"
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configuration = identity(args)
        if args.resume:
            if configuration != json.loads(key.read_bytes()):
                raise ValueError("checkpoint mismatch: build, sources, settings or environment")
        else:
            if any(root.iterdir()):
                raise ValueError("use an empty output directory or --resume")
            atomic_json(key, configuration)
        runner = Runner(args.executable, root, args.threads, args.flags, args.min_time, args.resume)
        files = ["selection.csv", "candidates.csv", "profile.json", "expression.bin"]
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            work = Path(tmp)
            table = tune(runner, args, work)
            if identity(args) != configuration:
                raise ValueError("calibration configuration changed")
            with tarfile.open(work / "results.tar.gz", "w:gz") as archive:
                for name in files:
                    archive.add(work / name, arcname=name)
                archive.add(key, arcname=key.name)
                for path in sorted(runner.raw.glob("*.json")):
                    archive.add(path, arcname=f"raw/{path.name}")
            for name in [*files, "results.tar.gz"]:
                (work / name).replace(root / name)
        print(f"[complete] {table['accepted']}/{len(table['cases'])} selected, "
              f"{table['records']} records, {len(table['intervals'])} intervals, {runner.replayed} replayed\n{root / 'results.tar.gz'}")
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["smoke", "full"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--executable", type=Path,
                   default=Path("bazel-bin/benchmarks/math/add/expression"))
    p.add_argument("--threads", type=int, nargs="+")
    p.add_argument("--keys", nargs="+", type=int, choices=tuple(SHAPES), default=list(SHAPES))
    p.add_argument("--sizes", nargs="+", type=int)
    p.add_argument("--min-gain", type=float, default=0.03)
    p.add_argument("--probe-gaps", action="store_true",
                   help="Validate interior lengths between matching winners before reusing a path")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    smoke = a.mode == "smoke"
    a.threads = sorted(a.threads or ([1, 2, 4] if smoke else [1, 2, 4, 8]))
    a.sizes = a.sizes or (SMOKE if smoke else full_sizes(a.threads[-1], a.keys))
    a.seeds, a.min_time = (3, 0.002) if smoke else (5, 0.02)
    if (not 0 <= a.min_gain < 1 or min(a.sizes) < 1 or max(a.sizes) >= 2**31 or
            a.threads[0] != 1 or max(a.threads) >= 2**31 or
            len(a.sizes)*len(a.keys) > 32768 or
            any(len(set(v)) != len(v) for v in (a.threads, a.keys, a.sizes))):
        p.error("invalid gain or grid (use unique positive sizes and teams including 1)")
    a.flags = os.getenv("MDTENSOR_BENCHMARK_FLAGS")
    if not a.flags:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        a.flags = (f"rev={rev} expr-v{EXPR_VERSION} -std=c++20 -O3 -DNDEBUG "
                   "-funroll-loops -march=native -fopenmp")
    elif set(a.flags.split()).intersection(f"expr-v{i}" for i in range(EXPR_VERSION)):
        print(f"Warning: MDTENSOR_BENCHMARK_FLAGS contains a pre-v{EXPR_VERSION} label. "
              "Keeping the explicit build identity. Unset it for new calibrations "
              "with the default build.", file=sys.stderr)
    if smoke:
        print("Integration check only. Use full for deployment.")
    if not a.resume:
        print("Resume (same environment): " + shlex.join(
            ["python3", "-B", *sys.argv, "--resume"]), flush=True)
    try:
        calibrate(a)
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
