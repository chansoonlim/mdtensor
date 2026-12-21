#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate contiguous float32 add using the existing benchmark executable."""

import argparse
import csv
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
import compare
import ranges

DYNAMIC = ("api_out", "prepared_execute")
STATIC = "static_add"
STATIC_SIZES = (3, 6, 7, 16, 24, 28, 31, 32, 36, 49, 64)
SCOPES = {"api_out": 1, "prepared_execute": 2, STATIC: 3}
FORMAT = "MDTADD02"
BACKENDS = {"native": 1, "simd": 2, "openmp": 3}
REPETITIONS = 7
DISCOVERY = 3
HOLDOUT = 5
MAX_N = sys.maxsize // 4
SIZES = [7, 16, 31, 32, 33, 64, 256, 1024, 4096, 16384, 32768, 65536,
         131071, 131072, 131073, 262144, 1048576]


def environment(context):
    fingerprint = int(context["mdtensor.tuning_fingerprint"])
    workers = int(context["mdtensor.tuning_workers"])
    if not 0 < fingerprint < 2**64 or not 0 < workers < 2**32:
        raise ValueError("invalid environment key")
    # A Clang benchmark can probe a team even when the library has
    # only serial and SIMD loops. Use the library's actual capability.
    if context["mdtensor.tuning_openmp"] == "no":
        if workers != 1:
            raise ValueError("invalid serial worker count")
    elif (context["mdtensor.tuning_openmp"] != "yes" or
          context["mdtensor.openmp"] == "disabled" or
          context["mdtensor.omp_dynamic"] != "false" or
          context["mdtensor.omp_probe_team"] != str(workers) or
          context["mdtensor.omp_max_threads"] != str(workers)):
        raise ValueError("OpenMP team must match a fixed worker count")
    return fingerprint, workers


def normalize(doc, reference, n, request, seed, scope, expected=None, expect="none"):
    """Validate one process before comparing costs across different requests."""
    context, rows = doc["context"], doc["benchmarks"]
    fields = dict(backend=request, dtype="ps", accuracy="balanced", shape="n",
                  layout="contiguous row-major", tuning_scope=scope, tuning_seed=str(seed),
                  tuning_loaded="yes" if scope in DYNAMIC else "no", tuning_expect=expect)
    for key, value in fields.items():
        if context.get("mdtensor." + key) != value:
            raise ValueError(f"unexpected benchmark field {key}, expected {value!r}")
    fingerprint, workers = environment(context)
    if ((fingerprint, workers) != environment(reference) or
            context["mdtensor.tuning_openmp"] != reference["mdtensor.tuning_openmp"]):
        raise ValueError("environment key changed")
    # The harness metrics are checked below for each individual sample.
    compare.check_conditions({"context": reference, "benchmarks": []},
                             {"context": context, "benchmarks": []}, strict=True)
    operation = "add_static" if scope == STATIC else "add"
    name = f"{operation}/ps/{request}/{n}/real_time"
    summaries = compare.medians(rows)
    if set(summaries) != {name}:
        raise ValueError(f"expected just {name}")
    label, reported_ns, _ = summaries[name]
    compare.statistics(rows)
    if label not in {f"selected={key}" for key in BACKENDS}:
        raise ValueError(f"unknown label {label!r}")
    selected = label.split("=")[1]
    if selected == "openmp" and not 1 < workers <= n:
        raise ValueError(f"invalid OpenMP selection for {name}")
    if (expected and selected != expected) or (request != "auto" and selected != request):
        raise ValueError(f"{name} selected {selected} instead of {expected or request}")

    samples = {}
    for row in rows:
        if row.get("aggregate_name") in ("BigO", "RMS"):
            continue
        if (row["threads"] != 1 or row["repetitions"] != REPETITIONS or
                row["label"] != label or row["run_name"] != name):
            raise ValueError(f"inconsistent measurement for {name}")
        if row["run_type"] == "iteration":
            wall_ns, _ = compare.timing(row)
            if wall_ns <= 0 or row["iterations"] <= 0:
                raise ValueError(f"empty iteration for {name}")
            samples[row["repetition_index"]] = wall_ns
    if set(samples) != set(range(REPETITIONS)):
        raise ValueError(f"incomplete samples for {name}")
    values = [samples[i] for i in range(REPETITIONS)]
    if not math.isclose(median(values), reported_ns, rel_tol=1e-8):
        raise ValueError(f"inconsistent median for {name}")
    return selected, values


def encode(fingerprint, workers, records):
    """Wire format shared with mdtensor/core/dispatch/profile.hpp."""
    if not 0 < fingerprint < 2**64 or not 0 < workers < 2**32 or len(records) > 65536:
        raise ValueError("invalid profile header")
    data = bytearray(struct.pack("<8sQII", FORMAT.encode(), fingerprint, workers, len(records)))
    parallel = max(131072, workers * 32768)
    last = {}
    for lo, hi, scope, backend in sorted(records, key=lambda r: (SCOPES[r[2]], r[0])):
        if (not last.get(scope, 0) < lo <= hi <= MAX_N or
                (backend == "openmp" and not 1 < workers <= lo) or
                (scope == STATIC and lo != hi) or lo < 32 <= hi or
                (workers > 1 and lo < parallel <= hi)):
            raise ValueError("invalid add interval or OpenMP worker count")
        data.extend(struct.pack("<QQII", lo, hi, SCOPES[scope], BACKENDS[backend]))
        last[scope] = hi
    return bytes(data) + struct.pack("<I", zlib.crc32(data))


def accept(ratios):
    """Use held-out paired process medians. Lower ratios are faster."""
    return (len(ratios) == HOLDOUT and all(0 < x <= 1.10 for x in ratios)
            and median(ratios) <= 0.90 and sum(x < 1.0 for x in ratios) >= 4)


def save_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


class Session:
    def __init__(self, args):
        self.args = args
        self.scopes = (STATIC,) if args.static else DYNAMIC
        self.context = None
        self.runs = args.output / "runs"
        self.runs.mkdir()
        self.preparations = {}

    def measure(self, n, request, seed, scope="baseline", expected=None, profile=None, expect="none"):
        if self.args.static:
            scope = STATIC
        elif profile and expect == "none":
            expect = "hit"
        raw = self.runs / f"{n}-{seed}-{request}-{scope}.json"
        if raw.exists():
            raise ValueError(f"reused sample {raw.name}")
        env = os.environ.copy()
        env["MDTENSOR_TUNING_EXPECT"] = expect
        env.update(MDTENSOR_TUNING_SCOPE=scope, MDTENSOR_TUNING_SEED=str(seed))
        env.pop("MDTENSOR_TUNING_PROFILE", None)
        if profile:
            env["MDTENSOR_TUNING_PROFILE"] = str(profile)
        command = [str(self.args.executable), "--strict", "--probe-team", "--dtype=ps",
                   "--accuracy=balanced", f"--backend={request}", f"--range_start={n}",
                   f"--range_end={n}", f"--benchmark_repetitions={REPETITIONS}",
                   f"--benchmark_min_time={self.args.min_time}s", "--benchmark_out_format=json",
                   f"--benchmark_out={raw}"]
        run = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True)
        if run.returncode:
            raise ValueError(f"{raw.name} failed ({run.returncode})\n{run.stderr}")
        doc = json.loads(raw.read_text())
        if self.context is None:
            self.context = doc["context"]
            if self.context["mdtensor.flags"] != env["MDTENSOR_BENCHMARK_FLAGS"]:
                raise ValueError("build flags do not match the requested configuration")
            save_json(self.args.output / "manifest.json", {
                "format": FORMAT, "platform": platform.platform(), "context": self.context,
                "sizes": self.args.sizes, "min_time": self.args.min_time,
                "repetitions": REPETITIONS, "discovery": DISCOVERY, "holdout": HOLDOUT,
                "validate_all": self.args.validate_all, "static": self.args.static,
                "exact_only": self.args.exact_only, "probe_budget": self.args.probe_budget,
            })
        try:
            selected, values = normalize(doc, self.context, n, request, seed, scope, expected, expect)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{raw.name}: {error}") from error
        sample = dict(file=raw.name, n=n, seed=seed, request=request, scope=scope,
                      selected=selected, wall_ns=values, expect=expect)
        if scope == "prepared_execute":
            prep = [row["prepare_ns"] for row in doc["benchmarks"]
                    if row["run_type"] == "iteration"]
            if not all(math.isfinite(t) and t >= 0 for t in prep):
                raise ValueError(f"invalid preparation time for {raw.name}")
            sample["prepare_ns"] = prep
            self.preparations[n, seed] = median(prep)
        with (self.args.output / "samples.jsonl").open("a") as out:
            print(json.dumps(sample), file=out)
        return selected, median(values)

    def fit(self, n):
        # Each call uses seeds s and s + 1. Advance by two to avoid
        # reusing one operand between rounds. The first run probes the team.
        baseline, first = self.measure(n, "auto", 1, "plain")
        workers = environment(self.context)[1]
        costs = {"auto": [first], "native": [], "simd": []}
        if 1 < workers <= n:
            costs["openmp"] = []
        for block in range(DISCOVERY):
            order = list(costs)
            for request in order[block:] + order[:block]:
                if block == 0 and request == "auto":
                    continue
                expected = baseline if request == "auto" else request
                _, value = self.measure(n, request, 2 * block + 1,
                                        "plain" if request == "auto" else "baseline", expected)
                costs[request].append(value)
        # A second name for the default loop cannot demonstrate a dispatch gain.
        candidates = [b for b in costs if b not in ("auto", baseline)]
        best = min(candidates, key=lambda b: median(costs[b]))
        forecast = median(costs[best]) / median(costs["auto"])
        summary = {}
        for backend, values in costs.items():
            center = median(values)
            summary[backend] = dict(median_ns=center, mad_ns=median(abs(v - center) for v in values),
                                    wins=sum(a < b for a, b in zip(values, costs["auto"])))
        return dict(n=n, baseline=baseline, costs=summary, candidate=best,
                    validate=self.args.validate_all or forecast <= 0.90)

    def validate(self, model, scope, trial, *, interior=False):
        n, candidate = model["n"], model["candidate"]
        ratios, savings, preparation = [], [], []
        if model["validate"]:
            for block in range(HOLDOUT):
                seed = (400 if interior else 0) + 100 * SCOPES[scope] + 2 * block
                pair = ["plain", scope]
                if block % 2:
                    pair.reverse()
                times = {}
                for side in pair:
                    tuned = side != "plain"
                    expected = candidate if tuned else model["baseline"]
                    request = candidate if tuned and self.args.static else "auto"
                    _, times[side] = self.measure(n, request, seed, side, expected,
                                                  trial if tuned and not self.args.static else None)
                ratios.append(times[scope] / times["plain"])
                if scope == "prepared_execute":
                    savings.append(times["plain"] - times[scope])
                    preparation.append(self.preparations[n, seed])
        reason = "accepted" if accept(ratios) else ("holdout" if ratios else "discovery")
        result = dict(n=n, scope=scope, candidate=candidate, reason=reason, ratios=ratios)
        if preparation:
            result.update(preparation_cost(preparation, savings))
        return result

    def audit(self, n, selected, baseline, trial, start):
        """Re-time deployment choices with new inputs and the final lookup table."""
        static = self.args.static
        modes = ["plain"] if static else ["plain", "baseline"]
        # Static AUTO fallback is not a measured specialization. Do not
        # manufacture a latency for a static miss or claim a runtime lookup.
        modes += [s for s in self.scopes if not static or s in selected]
        values = {mode: [] for mode in modes}
        preparation = []
        for block in range(HOLDOUT):
            seed = start + 2 * block
            shift = block % len(modes)
            for side in modes[shift:] + modes[:shift]:
                request = selected[side] if side == STATIC else "auto"
                profile = trial if side in DYNAMIC else None
                expect = ("hit" if side in selected else "miss") if profile else "none"
                actual, wall = self.measure(n, request, seed, side, selected.get(side, baseline),
                                            profile, expect)
                if side == "plain":
                    baseline = actual
                values[side].append(wall)
                if side == "prepared_execute":
                    preparation.append(self.preparations[n, seed])
        plain = values["plain"]
        for scope in self.scopes:
            hit = scope in selected
            measured = values.get(scope)
            ratios = [t / p for t, p in zip(measured or [], plain)]
            row = dict(n=n, scope=scope, hit=hit, selected=selected.get(scope, baseline),
                       baseline=baseline, plain_ns=median(plain),
                       baseline_ns=median(values["baseline"]) if not static else None,
                       tuned_ns=median(measured) if measured else None,
                       overhead_ns=None, speedup=None, prepare_ns=None, break_even_calls=None,
                       status="plain_only", ratios=ratios)
            if measured:
                savings = [p - t for p, t in zip(plain, measured)]
                row.update(overhead_ns=-median(savings), speedup=1 / median(ratios),
                           status=("accepted" if accept(ratios) else "rejected") if hit else "miss")
                if scope == "prepared_execute":
                    row.update(preparation_cost(preparation, savings))
            yield row


def preparation_cost(preparation, savings):
    cost, gain = median(preparation), median(savings)
    return dict(prepare_ns=cost, break_even_calls=max(1, math.ceil(cost / gain)) if gain > 0 else None)


def fit_models(session):
    args = session.args
    models = [session.fit(n) for n in args.sizes]
    workers = environment(session.context)[1]
    cache = ranges.cache_sizes(session.context)
    remaining = args.probe_budget
    while remaining:
        probes = ranges.next_probes(models, workers, min(2, remaining), cache_bytes=cache)
        if not probes:
            break
        models.extend(session.fit(n) for n in probes)
        remaining -= len(probes)
    return sorted(models, key=lambda m: m["n"])


def verify_interiors(session, models, validation, trial, key):
    if session.args.exact_only:
        return [(v["n"], v["n"], scope, v["candidate"])
                for scope in session.scopes for v in validation
                if v["scope"] == scope and v["reason"] == "accepted"], []
    spans = ranges.propose(models, validation, key[1], cache_bytes=ranges.cache_sizes(session.context))
    trial.write_bytes(encode(*key, spans))
    baselines = {m["n"]: m["baseline"] for m in models}
    checks, failed = [], set()
    for interval in spans:
        lo, hi, scope, candidate = interval
        if hi - lo < 2:
            continue
        for n in ranges.probes_for(interval, models):
            model = dict(n=n, candidate=candidate, baseline=baselines[lo], validate=True)
            row = session.validate(model, scope, trial, interior=True)
            checks.append(dict(row, lo=lo, hi=hi))
            if row["reason"] != "accepted":
                failed.add(interval)
    return ranges.split_failed(spans, failed, models), checks


def stable_exact(models, audits):
    """Keep only measured anchors that saved at least 10% in every final pair."""
    anchors = {m["n"] for m in models}
    common = None
    for audit in audits:
        stable = {(row["n"], row["n"], row["scope"], row["selected"])
                  for row in audit["rows"] if row["n"] in anchors
                  and row["status"] == "accepted" and max(row["ratios"]) <= 0.90}
        common = stable if common is None else common & stable
    return sorted(common or (), key=lambda r: (SCOPES[r[2]], r[0]))


def audit_final(session, models, checks, spans, trial, key):
    # Re-run after any deletion: even the cost of a successful lookup depends
    # on table size and position. Bound the retries on a noisy machine.
    baselines = {m["n"]: m["baseline"] for m in models}
    points = set(baselines) | {c["n"] for c in checks}
    if not session.args.static:
        # Arrange one real miss per scope even if every requested point won.
        extra = 1
        for lo, hi, _, _ in sorted(spans):
            if lo <= extra <= hi:
                extra = hi + 1
        if extra <= MAX_N:
            points.add(extra)
    audits = []
    for attempt in range(5):
        data = encode(*key, spans)
        trial.write_bytes(data)
        rows, rejected = [], set()
        queues = {s: [r for r in reversed(spans) if r[2] == s] for s in session.scopes}
        for n in sorted(points):
            matches = {}
            for scope, queue in queues.items():
                while queue and queue[-1][1] < n:
                    queue.pop()
                if queue and queue[-1][0] <= n:
                    matches[scope] = queue[-1]
            selected = {scope: r[3] for scope, r in matches.items()}
            for row in session.audit(n, selected, baselines.get(n), trial, 1000 + 20 * attempt):
                rows.append(row)
                if row["status"] == "rejected":
                    rejected.add(matches[row["scope"]])
        audits.append(dict(intervals=spans, rows=rows))
        if not rejected:
            return data, audits
        # An interval failure must not invalidate unrelated records. Exact
        # anchors surviving a split must pass another complete-table audit.
        if attempt == 2:
            # A noisy point should not erase stable wins in unrelated ranges.
            # Try one conservative exact table before falling back to AUTO.
            spans = stable_exact(models, audits)
        elif attempt >= 3:
            spans = []
        else:
            spans = [r for r in ranges.split_failed(spans, rejected, models) if r not in rejected]
    raise ValueError("final add audit did not converge")


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row if k != "ratios"))
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(columns + [f"ratio_{i + 1}" for i in range(HOLDOUT)])
        for row in rows:
            writer.writerow([row.get(k) for k in columns] + (row["ratios"] or [""] * HOLDOUT))


def calibrate(args):
    session = Session(args)
    models = fit_models(session)
    key = environment(session.context)
    candidates = [(m["n"], m["n"], scope, m["candidate"]) for m in models if m["validate"]
                  for scope in session.scopes]
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        trial = Path(work) / "trial.bin"
        trial.write_bytes(encode(*key, candidates))
        validation = [session.validate(model, scope, trial)
                      for model in models for scope in session.scopes]
        spans, checks = verify_interiors(session, models, validation, trial, key)
        data, audits = audit_final(session, models, checks, spans, trial, key)

    final = audits[-1]
    save_json(args.output / "profile.json", dict(
        format=FORMAT, fingerprint=key[0], workers=key[1], models=models, validation=validation,
        adaptive_sizes=[m["n"] for m in models if m["n"] not in args.sizes],
        crossovers=[] if args.static else ranges.find_crossovers(models, key[1]),
        interior=checks, audits=audits, intervals=final["intervals"],
        cost_segments=ranges.cost_segments(final)))
    write_csv(args.output / "validation.csv", validation)
    write_csv(args.output / "final.csv", final["rows"])
    with (args.output / "machine_profile.hpp").open("w") as out:
        print("#pragma once\nnamespace mdtensor::tuning {", file=out)
        print("inline constexpr unsigned char machine_profile[] = {", file=out)
        for i in range(0, len(data), 16):
            print("    " + ", ".join(map(str, data[i:i + 16])) + ",", file=out)
        print("};\n} // namespace mdtensor::tuning", file=out)
    (args.output / "profile.bin").write_bytes(data)
    print(f"{sum(v['reason'] == 'accepted' for v in validation)}/{len(validation)} "
          f"initial checks passed, {len(final['intervals'])} final records in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="benchmarks/math/add/main")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    parser.add_argument("--min-time", type=float, default=0.05, help="seconds per repetition")
    parser.add_argument("--validate-all", action="store_true",
                        help="exercise holdout even if discovery predicts little benefit")
    parser.add_argument("--static", action="store_true",
                        help="use the static executable and calibrate exact compile-time lengths")
    parser.add_argument("--probe-budget", type=int,
                        help="maximum additional discovery sizes (default 4, exact mode 0)")
    parser.add_argument("--exact-only", action="store_true", help="disable interval proposals")
    args = parser.parse_args()
    args.exact_only |= args.static
    args.sizes = args.sizes or (STATIC_SIZES if args.static else SIZES)
    if args.static and not set(args.sizes).issubset(STATIC_SIZES):
        parser.error(f"supported static sizes are {STATIC_SIZES}")
    if args.probe_budget is None:
        args.probe_budget = 0 if args.exact_only else 4
    if not 0 <= args.probe_budget <= 256 or (args.static and args.probe_budget):
        parser.error("probe budget must be 0..256 (0 for static)")
    args.executable = args.executable.absolute()
    if os.getenv("MDTENSOR_BENCHMARK_FLAGS", "").strip().lower() in ("", "unknown"):
        parser.error("set MDTENSOR_BENCHMARK_FLAGS to the effective build flags")
    if (not all(0 < n <= MAX_N for n in args.sizes)
            or len(set(args.sizes)) != len(args.sizes) or len(args.sizes) + args.probe_budget > 32768):
        parser.error(f"provide up to 32768 distinct lengths (including probes) between 1 and {MAX_N}")
    if not math.isfinite(args.min_time) or args.min_time <= 0:
        parser.error("--min-time must be positive and finite")
    try:
        args.output.mkdir(parents=True)
        calibrate(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
