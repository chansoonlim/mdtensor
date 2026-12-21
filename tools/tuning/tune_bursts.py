#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure complete add bursts and build a state-indexed dispatch schedule."""

import argparse
import copy
import csv
import json
import os
from pathlib import Path
from statistics import median
import struct
import sys
import tempfile
import zlib

import tune_add as add
from progress import Progress, atomic_json, digest
import ranges
from state_cost import predict_burst

FORMAT = "MDTSEQ01"
MAX_BYTES = 16 * 1024 * 1024
SIZES = [12288, 32768, 65536, 131071, 131072, 262144]
CALLS = [1, 2, 4, 8, 16, 32]
GAPS = [0, 100, 1000, 10000]
PREPARE_SEEDS = (11, 13, 15)


def encode_schedule(key, tables):
    """Bundle audited MDTADD02 tables in (idle_us, calls) order."""
    if not 1 <= len(tables) <= 128:
        raise ValueError("invalid schedule length")
    out = bytearray(struct.pack("<8sQII", FORMAT.encode(), *key, len(tables)))
    for (gap, calls), records in sorted(tables.items()):
        if not (0 <= gap <= 1000000 and 0 <= calls <= 1024 and (calls or not gap)):
            raise ValueError("invalid schedule key")
        if any(scope not in add.DYNAMIC or (calls and lo != hi) for lo, hi, scope, _ in records):
            raise ValueError("invalid scheduled scope or burst interval")
        table = add.encode(*key, records)
        if len(out) + 16 + len(table) > MAX_BYTES:
            raise ValueError("schedule exceeds 16 MiB")
        out.extend(struct.pack("<III", calls, gap, len(table)))
        out.extend(table)
    return bytes(out) + struct.pack("<I", zlib.crc32(out))


def load_steady(args):
    """Keep the optional sustained case independent of every finite burst."""
    if not args.steady:
        return None

    def read(name):
        return json.loads((args.steady / name).read_text())

    doc = read("profile.json")
    manifest = read("manifest.json")
    key = add.environment(manifest["context"])
    if (read("progress.json")["status"] != "complete" or doc["objective"] != "steady"
            or manifest["static"] or manifest["objective"] != "steady"
            or manifest["context"].get("mdtensor.tuning_burst_calls") != "0"
            or manifest["context"]["mdtensor.flags"] != os.environ["MDTENSOR_BENCHMARK_FLAGS"]
            or (doc["fingerprint"], doc["workers"]) != key
            or read("checkpoint.json")["executable_sha256"] != digest(args.executable)
            or not doc["audits"] or any(row["status"] == "rejected"
                                        for row in doc["audits"][-1]["rows"])
            or doc["audits"][-1]["intervals"] != doc["intervals"]
            or add.encode(*key, doc["intervals"]) != (args.steady / "profile.bin").read_bytes()):
        raise ValueError("expected a complete matching steady run")
    return doc


def approved_counts(cases):
    """Return the observed wins, allowing holes and backend changes as k grows."""
    wins = {}
    for case in cases:
        for n, _, scope, backend in case["intervals"]:
            key = (case["idle_us"], n, scope, backend)
            wins.setdefault(key, []).append(case["calls"])
    return [dict(idle_us=gap, n=n, scope=scope, backend=backend, calls=sorted(calls))
            for (gap, n, scope, backend), calls in sorted(wins.items())]


def calibrate_routes(session, models, intervals, data, work):
    """Isolate plan setup and compare approved scopes on fresh, matched seeds.

    A shared backend prediction cannot capture differences in dispatch overhead.
    On dual hits time both paths, including one preparation for the whole group.
    These samples never change approvals or the independent backend forecast.
    """
    table = work / "approved.bin"
    table.write_bytes(data)
    selected = {(n, scope): b for n, _, scope, b in intervals}
    direct = {n for n, scope in selected if scope == "api_out"}
    dual = {n for n in direct if (n, "prepared_execute") in selected}
    session.progress.stage("plan setup", (len(models) + len(dual)) * len(PREPARE_SEEDS))
    for model in models:
        n = model["n"]
        times = {scope: [] for scope in add.DYNAMIC}
        for i, seed in enumerate(PREPARE_SEEDS):
            scopes = add.DYNAMIC if n in dual else ("prepared_execute",)
            for scope in (scopes[::-1] if i % 2 else scopes):
                backend = selected.get((n, scope))
                _, measured = session.measure(n, "auto", seed, scope,
                                              backend or model["baseline"], table,
                                              "hit" if backend else "miss")
                times[scope].append(measured["burst"])
        model["predicted_prepare_ns"] = median(session.preparations[n, seed, False]
                                               for seed in PREPARE_SEEDS)
        if n in dual:
            model["scope_group_ns"] = {scope: median(values) for scope, values in times.items()}


def cost_rows(cases, steady):
    """Compare conditional predictions with measured totals. Only audits authorize hits."""
    def error(estimate, measured):
        return None if estimate is None else 100 * (estimate / measured - 1)

    starts = {(c["idle_us"], m["n"]): m["costs"] for c in cases if c["calls"] == 1
              for m in c["models"]}
    slopes = {m["n"]: m["costs"] for m in steady["models"]} if steady else {}
    for case in cases:
        k, gap = case["calls"], case["idle_us"]
        models = {m["n"]: m for m in case["models"]}
        reasons = {(v["n"], v["scope"]): v["reason"] for v in case["validation"]}
        for row in case["audits"][-1]["rows"]:
            n, scope = row["n"], row["scope"]
            if n not in models:  # Extra audit miss
                continue
            model = models[n]
            source = row["selected"] if row["hit"] else "auto"
            first = starts.get((gap, n), {}).get(source, {}).get("median_ns")
            slope = slopes.get(n, {}).get(source, {}).get("median_ns")
            prepare = model.get("predicted_prepare_ns") if scope == "prepared_execute" else 0
            group = model["costs"][source]["median_ns"]
            prediction = predict_burst(row["selected"], k, discovery=group,
                                       first=first, steady=slope, prepare=prepare)
            measured = row["tuned_ns"]
            yield dict(idle_us=gap, calls=k, n=n, scope=scope, baseline=row["baseline"],
                       candidate=model["candidate"], holdout=reasons[n, scope],
                       hit=row["hit"], selected=row["selected"], first_ns=first, steady_ns=slope,
                       prepare_ns=row["prepare_ns"], predicted_prepare_ns=prepare,
                       prediction_request=source, **prediction,
                       scope_group_ns=model.get("scope_group_ns", {}).get(scope),
                       error_pct=error(prediction["predicted_ns"], measured),
                       linear_error_pct=error(prediction["linear_ns"], measured),
                       plain_ns=row["plain_ns"], measured_ns=measured, control_ns=row["control_ns"],
                       per_call_ns=measured / k, speedup=row["speedup"],
                       control_speedup=row["control_speedup"], worst_ratio=max(row["gate_ratios"]))


def calibrate(args):
    steady = load_steady(args)
    if steady:
        args.steady_sha256 = digest(args.steady / "profile.json")
    with Progress(args) as progress, tempfile.TemporaryDirectory(dir=args.output) as directory:
        work = Path(directory)
        cases, tables = [], {}
        # Preserve the checkpoint options while iterating over workload keys.
        run = copy.copy(args)
        run.idle_us, run.burst_calls = args.gaps_us[0], args.calls[0]
        session = add.Session(run, progress, work)
        expected = None
        if steady:
            expected = (steady["fingerprint"], steady["workers"])
            tables[0, 0] = steady["intervals"]
        count = len(args.gaps_us) * len(args.calls)
        for gap in args.gaps_us:
            for k in args.calls:
                progress.prefix = f"burst {len(cases)+1}/{count} idle_us={gap} calls={k} "
                run.idle_us, run.burst_calls = gap, k
                session.preparations.clear()
                models, validation, _, audits, data = add.measure_table(session, work)
                key = add.environment(session.context)
                if expected is not None and key != expected:
                    raise ValueError("steady and burst environments differ")
                tables[gap, k] = audits[-1]["intervals"]
                calibrate_routes(session, models, tables[gap, k], data, work)
                cases.append(dict(calls=k, idle_us=gap, models=models, validation=validation,
                                  audits=audits, intervals=tables[gap, k]))

        progress.prefix = ""
        progress.stage("export")
        progress.check_replay()
        data = encode_schedule(key, tables)
        atomic_json(work / "profile.json", dict(
            format=FORMAT, fingerprint=key[0], workers=key[1], steady=tables.get((0, 0)),
            cases=cases, approved_counts=approved_counts(cases), prepare_seeds=PREPARE_SEEDS,
            cost_unit="ns_per_group_including_one_preparation"))
        rows = iter(cost_rows(cases, steady))
        with (work / "costs.csv").open("w", newline="") as f:
            first = next(rows)
            writer = csv.DictWriter(f, fieldnames=first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
        (work / "schedule.bin").write_bytes(data)
        if args.resume:
            session.samples.replace(args.output / "samples.jsonl")
        for name in ("profile.json", "costs.csv", "schedule.bin"):
            (work / name).replace(args.output / name)
        (args.output / "partial.json").unlink(missing_ok=True)
        progress.finish()
        print(f"{len(cases)} burst cases, {sum(len(c['intervals']) for c in cases)} "
              f"approved burst records in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="benchmarks/math/add/main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steady", type=Path, help="completed steady dynamic tuning directory")
    parser.add_argument("--calls", type=int, nargs="+", default=CALLS)
    parser.add_argument("--gaps-us", type=int, nargs="+", default=GAPS,
                        help="0 for first burst, positive for a controlled idle period")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--validate-all", action="store_true")
    parser.add_argument("--progress-interval", type=float, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.executable = args.executable.absolute()
    args.objective = "burst"
    args.static, args.exact_only, args.probe_budget, args.min_time = False, True, 0, None
    for name, values, low, high in (("calls", args.calls, 1, 1024),
                                    ("gaps-us", args.gaps_us, 0, 1000000),
                                    ("sizes", args.sizes, 1, add.MAX_N)):
        if len(set(values)) != len(values) or not all(low <= x <= high for x in values):
            parser.error(f"--{name} requires distinct values in {low}..{high}")
    if (len(args.calls) * len(args.gaps_us) + int(bool(args.steady)) > 128
            or len(args.sizes) > ranges.MAX_RECORDS // 2):
        parser.error("at most 128 schedule keys and 32768 lengths per key")
    if os.getenv("MDTENSOR_BENCHMARK_FLAGS", "").strip().lower() in ("", "unknown"):
        parser.error("set MDTENSOR_BENCHMARK_FLAGS to the effective build flags")
    try:
        if not args.resume:
            args.output.mkdir(parents=True, exist_ok=True)
            if any(p.name != "checkpoint.json.tmp" for p in args.output.iterdir()):
                raise ValueError("use an empty output directory or --resume")
        calibrate(args)
    except KeyboardInterrupt:
        sys.exit(f"Interrupted. Resume with the same arguments and --resume ({args.output})")
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
