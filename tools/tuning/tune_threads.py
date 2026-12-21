#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run independent add calibrations for fixed OpenMP teams, then compare common keys."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile

from export_plan import build_plan
from progress import atomic_json, digest
import tune_add as add


DRIVER = Path(__file__).with_name("benchmark_add.sh")
FILES = ("dynamic/profile.bin", "static/profile.bin", "bursts/schedule.bin", "bursts/plan.bin")
# Only worker count/limit and the resulting team placement vary between runs.
VARIABLE = {"mdtensor." + name for name in ("omp_num_threads", "omp_thread_limit",
            "omp_max_threads", "omp_probe_team", "omp_probe_affinity")}


def read(path):
    return json.loads(path.read_text())


def measured(table, family, objective, idle_us, calls, sizes):
    """Only final audited rows can enter the cross-team comparison."""
    audit = table["audits"][-1]
    if audit["intervals"] != table["intervals"]:
        raise ValueError("unverified intervals")
    scopes = (add.STATIC,) if family == "static" else add.DYNAMIC
    pending = {(n, scope) for n in sizes for scope in scopes}
    for row in audit["rows"]:
        n, scope = row["n"], row["scope"]
        if n not in sizes:  # Exclude extra miss probes and adaptive grid differences.
            continue
        if (n, scope) not in pending:
            raise ValueError("duplicate or unexpected measurement")
        pending.remove((n, scope))
        expected = next((b for lo, hi, s, b in audit["intervals"]
                         if s == scope and lo <= n <= hi), None)
        if (row["hit"] != bool(expected) or row["selected"] != (expected or row["baseline"])
                or row["status"] != ("accepted" if expected else
                                     "plain_only" if family == "static" else "miss")
                or (expected and not row["passed"])):
            raise ValueError("inconsistent final add audit")
        # The public operation remains an option even with an approved override.
        paths = [("auto", row["baseline"], row["plain_ns"])]
        if expected:
            paths.append(("tuned", expected, row["tuned_ns"]))
        if not all(b in add.BACKENDS and type(t) in (int, float) and 0 < t < math.inf
                   for _, b, t in paths):
            raise ValueError("invalid final measurement")
        yield (family, objective, idle_us, calls, n, scope), paths
    if pending:
        raise ValueError("incomplete final add audit")


def verify(run, workers):
    """Rebuild deployment bytes and check which team actually produced them."""
    rows = {}
    metadata = {}
    reference = None
    steady = None
    for family in ("dynamic", "static", "bursts"):
        folder = run / family
        manifest = read(folder / "manifest.json")
        context = manifest.pop("context")
        key = add.environment(context)
        doc = read(folder / "profile.json")
        if reference is None:
            reference = key, context["mdtensor.flags"]
        if (read(folder / "progress.json")["status"] != "complete"
                or context["mdtensor.tuning_openmp"] != "yes" or key[1] != workers
                or context["mdtensor.omp_thread_limit"] != str(workers)
                or context["mdtensor.omp_num_threads"] != str(workers)
                or key != (doc["fingerprint"], doc["workers"])
                or (key, context["mdtensor.flags"]) != reference
                or manifest["static"] != (family == "static")):
            raise ValueError(f"incomplete or incompatible {folder}")
        stable = {k: context[k] for k in add.compare.CONTEXT + add.compare.OPENMP
                  if k not in VARIABLE}
        checkpoint = read(folder / "checkpoint.json")
        metadata[family] = (stable, manifest, checkpoint["executable_sha256"],
                            checkpoint["source_sha256"])
        sizes = set(manifest["sizes"])
        objective = manifest["objective"]
        if family != "bursts":
            if (objective != doc["objective"] or manifest["idle_us"] != doc["idle_us"]
                    or add.encode(*key, doc["intervals"]) != (folder / "profile.bin").read_bytes()):
                raise ValueError(f"profile mismatch in {folder}")
            if family == "dynamic" and objective == "steady":
                steady = doc["intervals"]
            gap = doc["idle_us"] if objective == "idle" else 0
            rows.update(measured(doc, family, objective, gap, 0, sizes))
            continue
        if doc["steady"] != steady:
            raise ValueError("incorrect steady binding")
        pending = {(gap, k) for gap in manifest["gaps_us"] for k in manifest["calls"]}
        for case in doc["cases"]:
            gap, k = case["idle_us"], case["calls"]
            pending.remove((gap, k))
            rows.update(measured(case, family, objective, gap, k, sizes))
        if pending:
            raise ValueError("incomplete burst grid")
    # Rebuilding the lazy plan also compares the schedule to the audited tables.
    if build_plan(run) != (run / "bursts/plan.bin").read_bytes():
        raise ValueError("lazy plan mismatch")
    return metadata, rows, dict(workers=workers, fingerprint=key[0],
                               flags=context["mdtensor.flags"], directory=run.name,
                               sha256={name: digest(run / name) for name in FILES})


def fastest(samples):
    """Diagnostic minima, not new dispatch records. Prefer AUTO on exact ties."""
    first = next(iter(samples.values()))
    if not first or any(report.keys() != first.keys() for report in samples.values()):
        raise ValueError("workload grids differ across teams")
    for key in sorted(first):
        options = [(t, path, workers, backend) for workers, report in samples.items()
                   for path, backend, t in report[key]]
        ns, path, workers, backend = min(options)
        plain, _, auto_workers, auto_backend = min(o for o in options if o[1] == "auto")
        yield (*key, workers, path, backend, ns, auto_workers, auto_backend, plain, plain / ns)


def publish(root, info, samples):
    # Publish after every team passes verification. Never merge records from different
    # fingerprints or use this diagnostic ranking to reconfigure a running process.
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        atomic_json(work / "index.json", info)
        with (work / "fastest.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("family", "objective", "idle_us", "calls", "n", "scope", "workers",
                             "path", "backend", "ns", "auto_workers", "auto_backend", "auto_ns",
                             "speedup_vs_fastest_auto"))
            writer.writerows(fastest(samples))
        with tarfile.open(work / "results.tar.gz", "w:gz") as archive:
            for name in ("index.json", "fastest.csv"):
                archive.add(work / name, arcname=name)
            for team in info["teams"]:
                for name in (*FILES, "results.tar.gz"):
                    path = Path(team["directory"]) / name
                    archive.add(root / path, arcname=str(path))
        for name in ("fastest.csv", "index.json", "results.tar.gz"):
            (work / name).replace(root / name)


def sweep(root, mode, counts, resume):
    # The worker wrappers retain their own locks, executable identity, raw reports
    # and validated replay. Serialize wrappers to avoid benchmarking against each other.
    request = dict(mode=mode, threads=counts, driver_sha256=digest(DRIVER))
    checkpoint = root / "sweep.json"
    if resume:
        if read(checkpoint) != request:
            raise ValueError("thread sweep checkpoint mismatch")
    else:
        if any(root.iterdir()):
            raise ValueError("use an empty directory or --resume")
        atomic_json(checkpoint, request)
    print(f"Output directory: {root}", flush=True)
    print("Resume (same environment): " + shlex.join(
        ["python3", "-B", "tools/tuning/tune_threads.py", mode, "--threads", *map(str, counts),
         "--output", str(root), "--resume"]), flush=True)
    teams, samples, reference = [], {}, None
    for i, count in enumerate(counts, 1):
        run = root / f"threads-{count}"
        env = dict(os.environ, OMP_NUM_THREADS=str(count), OMP_THREAD_LIMIT=str(count),
                   OMP_DYNAMIC="FALSE")
        cmd = ["bash", str(DRIVER), mode]
        if resume and (run / "dynamic/checkpoint.json").is_file():
            cmd.extend(("--resume", str(run)))
            env.pop("MDTENSOR_TUNING_OUTPUT", None)
        else:
            env["MDTENSOR_TUNING_OUTPUT"] = str(run)
        print(f"[team {i}/{len(counts)}] workers={count}", flush=True)
        subprocess.run(cmd, env=env, check=True)
        identity, samples[count], team = verify(run, count)
        if reference is not None and identity != reference:
            raise ValueError("team runs differ in hardware, build or tuning settings")
        reference = identity
        teams.append(team)
    publish(root, dict(format="MDTTHREADS01", mode=mode, teams=teams), samples)
    print(f"Comparison: {root}/fastest.csv\nResults: {root}/results.tar.gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "full"))
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    available = len(os.sched_getaffinity(0))
    if (len(set(args.threads)) != len(args.threads)
            or not all(1 <= count <= available for count in args.threads)):
        parser.error(f"--threads requires distinct counts in 1..{available} (CPU affinity)")
    if args.resume and not args.output:
        parser.error("--resume requires --output")
    try:
        root = args.output or Path(tempfile.mkdtemp(prefix=f"mdtensor-threads-{args.mode}."))
        if not args.resume:
            root.mkdir(parents=True, exist_ok=True)
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sweep(root.resolve(), args.mode, args.threads, args.resume)
        finally:
            os.close(fd)
    except KeyboardInterrupt:
        sys.exit("Interrupted. Use the printed resume command.")
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError,
            subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
