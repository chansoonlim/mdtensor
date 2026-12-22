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
from progress import Progress, atomic_json
from state_cost import OBJECTIVES, accept, assess, costs, read_burst, read_probes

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
SIZES = [7, 16, 31, 32, 33, 64, 256, 1024, 4096, 16384, 32768, 49151, 49152,
         49153, 65535, 65536, 65537, 131071, 131072, 131073, 262144, 1048576]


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


def normalize(doc, reference, n, request, seed, scope, expected=None, expect="none", *,
              burst=False):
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
    # The 1x harness timer can round short operations to zero. In burst
    # mode only the separately timed group contributes to cost and gates.
    summaries = compare.medians(rows, allow_zero=burst)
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
            count = row["iterations"]
            if type(count) is not int or count <= 0 or (burst and count != 1):
                raise ValueError(f"invalid iteration count {count!r} for {name}")
            if not burst and wall_ns == 0:
                raise ValueError(f"zero wall time for {name}")
            if row["repetition_index"] in samples:
                raise ValueError(f"duplicate repetition for {name}")
            samples[row["repetition_index"]] = wall_ns
    if set(samples) != set(range(REPETITIONS)):
        raise ValueError(f"incomplete samples for {name}")
    values = [samples[i] for i in range(REPETITIONS)]
    if not math.isclose(median(values), reported_ns, rel_tol=1e-8):
        raise ValueError(f"inconsistent median for {name}")
    return selected, values


def encode(fingerprint, workers, records):
    """Wire format shared with mdtensor/core/dispatch/profile.hpp."""
    if not 0 < fingerprint < 2**64 or not 0 < workers < 2**32 or len(records) > ranges.MAX_RECORDS:
        raise ValueError("invalid profile header")
    data = bytearray(struct.pack("<8sQII", FORMAT.encode(), fingerprint, workers, len(records)))
    parallel = ranges.arithmetic_threshold(workers)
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


def preparation_cost(preparation, savings):
    cost, gain = median(preparation), median(savings)
    return dict(prepare_ns=cost, break_even_calls=max(1, math.ceil(cost / gain)) if gain > 0 else None)


def compare_paths(plain, tuned, control, objective):
    states = assess(plain, tuned, control, objective)
    active = states[objective]
    result = dict(states=states, ratios=active["ratios"], control_ratios=active["control_ratios"],
                  gate_ratios=active["gate_ratios"], control_ns=active["control_ns"],
                  plain_ns=active["plain_ns"], tuned_ns=active["tuned_ns"],
                  speedup=1 / median(active["ratios"]), passed=active["passed"],
                  control_speedup=(1 / median(active["control_ratios"]) if control else None))
    return result


class Session:
    def __init__(self, args, progress, work):
        self.args = args
        self.progress = progress
        self.scopes = (STATIC,) if args.static else DYNAMIC
        self.context = None
        self.runs = args.output / "runs"
        # Failed resume must leave the previous sample export intact.
        self.samples = (work if args.resume else args.output) / "samples.jsonl"
        self.preparations = {}
        self.control = work / "empty.bin"
        self.manifest = args.output / "manifest.json"
        if progress.cached and not self.manifest.exists():
            raise ValueError("missing checkpoint manifest")
        if args.resume and self.manifest.exists():
            # Re-probe the real runtime even on a complete replay. A changed
            # worker mask or FP mode may be invisible to the process environment.
            self.context = json.loads(self.manifest.read_text())["context"]
            path = work / "resume.json"
            scope = STATIC if args.static else "plain"
            self.invoke(path, args.sizes[0], "auto", 1, scope, None, "none")
            self.read(path, args.sizes[0], "auto", 1, scope, None, "none")
        # The journal and validated raw files are authoritative. Replay
        # reconstructs derived samples without double-counting any processes.
        self.samples.write_text("")

    @property
    def burst(self):
        return getattr(self.args, "burst_calls", 0)

    def invoke(self, path, n, request, seed, scope, profile, expect):
        env = os.environ.copy()
        env.update(MDTENSOR_TUNING_SCOPE=scope, MDTENSOR_TUNING_SEED=str(seed),
                   MDTENSOR_TUNING_EXPECT=expect)
        env.pop("MDTENSOR_TUNING_PROFILE", None)
        env.pop("MDTENSOR_TUNING_IDLE_US", None)
        env.pop("MDTENSOR_TUNING_BURST_CALLS", None)
        if self.burst:
            env["MDTENSOR_TUNING_BURST_CALLS"] = str(self.burst)
        if self.args.idle_us:
            env["MDTENSOR_TUNING_IDLE_US"] = str(self.args.idle_us)
        if profile:
            env["MDTENSOR_TUNING_PROFILE"] = str(profile)
        duration = "1x" if self.burst else f"{self.args.min_time}s"
        command = [str(self.args.executable), "--strict", "--probe-team", "--dtype=ps",
                   "--accuracy=balanced", f"--backend={request}", f"--range_start={n}",
                   f"--range_end={n}", f"--benchmark_repetitions={REPETITIONS}",
                   f"--benchmark_min_time={duration}", "--benchmark_out_format=json",
                   f"--benchmark_out={path}"]
        run = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                             text=True)
        if run.returncode:
            raise ValueError(f"{path.name} failed ({run.returncode})\n{run.stderr}")

    def read(self, path, n, request, seed, scope, expected, expect):
        doc = json.loads(path.read_text())
        context = doc["context"]
        if context["mdtensor.flags"] != os.environ["MDTENSOR_BENCHMARK_FLAGS"]:
            raise ValueError("build flags do not match the requested configuration")
        if not self.args.static and context.get("mdtensor.tuning_idle_us") != str(self.args.idle_us):
            raise ValueError("missing or inconsistent latency probe setting, rebuild add benchmark")
        if not self.args.static and context.get("mdtensor.tuning_burst_calls") != str(self.burst):
            raise ValueError("missing or inconsistent burst length, rebuild add benchmark")
        selected, values = normalize(doc, self.context or context, n, request, seed,
                                     scope, expected, expect, burst=bool(self.burst))
        nested = request == "auto" and environment(context)[1] > 1
        if self.burst:
            probes = read_burst(doc["benchmarks"], scope == "prepared_execute")
        else:
            probes = read_probes(doc["benchmarks"], self.args.idle_us, nested)
        sample = dict(n=n, seed=seed, request=request, scope=scope, selected=selected,
                      wall_ns=values, expect=expect, probes=probes,
                      costs=costs(values, probes))
        if self.burst:
            sample.update(calls=self.burst, idle_us=self.args.idle_us)
        if scope == "prepared_execute":
            prep = [row["prepare_ns"] for row in doc["benchmarks"] if row["run_type"] == "iteration"]
            if not all(math.isfinite(t) and t >= 0 for t in prep):
                raise ValueError(f"invalid preparation time for {path.name}")
            sample["prepare_ns"] = prep
        if self.context is None:
            self.context = context
            grid = (dict(calls=self.args.calls, gaps_us=self.args.gaps_us,
                         schedule="MDTSEQ01") if self.burst else {})
            atomic_json(self.manifest, {
                **grid,
                "format": FORMAT, "platform": platform.platform(), "context": context,
                "sizes": self.args.sizes, "min_time": self.args.min_time,
                "repetitions": REPETITIONS, "discovery": DISCOVERY, "holdout": HOLDOUT,
                "validate_all": self.args.validate_all, "static": self.args.static,
                "exact_only": self.args.exact_only, "probe_budget": self.args.probe_budget,
                "objective": self.args.objective, "idle_us": self.args.idle_us,
                "control": "none" if self.args.static else "same_scope_empty_profile",
            })
        return sample

    def measure(self, n, request, seed, scope="baseline", expected=None, profile=None, expect="none",
                *, control=False):
        if self.args.static:
            scope = STATIC
        elif control:
            profile, expect = self.control, "miss"
        elif profile and expect == "none":
            expect = "hit"
        suffix = "-control" if control else ""
        prefix = f"g{self.args.idle_us}-k{self.burst}-" if self.burst else ""
        raw = self.runs / f"{prefix}{n}-{seed}-{request}-{scope}{suffix}.json"
        with self.progress.report(raw, n, profile) as (path, cached):
            if not cached:
                self.invoke(path, n, request, seed, scope, profile, expect)
            try:
                sample = self.read(path, n, request, seed, scope, expected, expect)
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{raw.name}: {error}") from error
        sample.update(file=raw.name, control=control)
        if scope == "prepared_execute":
            self.preparations[n, seed, control] = (
                sample["probes"]["burst_prepare_ns"] if self.burst else median(sample["prepare_ns"]))
        with self.samples.open("a") as out:
            print(json.dumps(sample, allow_nan=False), file=out)
        return sample["selected"], sample["costs"]

    def fit(self, n):
        baseline, first = self.measure(n, "auto", 1, "plain")
        workers = environment(self.context)[1]
        times = {"auto": [first], "native": [], "simd": []}
        if 1 < workers <= n:
            times["openmp"] = []
        for block in range(DISCOVERY):
            order = list(times)
            for request in order[block:] + order[:block]:
                if block == 0 and request == "auto":
                    continue
                expected = baseline if request == "auto" else request
                _, value = self.measure(n, request, 2 * block + 1,
                                        "plain" if request == "auto" else "baseline", expected)
                times[request].append(value)
        # Plan exploration in the selected execution state. Preserve the
        # remaining observations for diagnosis, not unvalidated dispatch.
        states = {}
        for state in first:
            if state == "nested":
                continue
            plain = [t[state] for t in times["auto"]]
            summary = {}
            for backend, samples in times.items():
                values = [t[state] for t in samples]
                center = median(values)
                summary[backend] = dict(median_ns=center,
                                        mad_ns=median(abs(v - center) for v in values),
                                        wins=sum(a < b for a, b in zip(values, plain)))
            states[state] = summary
        summary = states[self.args.objective]
        candidates = [b for b in times if b not in ("auto", baseline)]
        best = min(candidates, key=lambda b: summary[b]["median_ns"])
        forecast = summary[best]["median_ns"] / summary["auto"]["median_ns"]
        return dict(n=n, baseline=baseline, costs=summary, state_costs=states, candidate=best,
                    validate=self.args.validate_all or forecast <= 0.90)

    def validate(self, model, scope, trial, *, interior=False):
        n, candidate = model["n"], model["candidate"]
        result = dict(n=n, scope=scope, candidate=candidate, reason="discovery", ratios=[])
        if not model["validate"]:
            return result
        # Rotate same-input processes; the empty profile exercises the same
        # API, including lookup/prepare, without a measured backend choice.
        modes = ["plain", scope] if self.args.static else ["plain", scope, "control"]
        times = {mode: [] for mode in modes}
        seeds = [(400 if interior else 0) + 100 * SCOPES[scope] + 2 * i for i in range(HOLDOUT)]
        for block, seed in enumerate(seeds):
            shift = block % len(modes)
            for side in modes[shift:] + modes[:shift]:
                tuned = side == scope
                request = candidate if tuned and self.args.static else "auto"
                _, value = self.measure(n, request, seed, scope if side == "control" else side,
                                        candidate if tuned else model["baseline"],
                                        trial if tuned and not self.args.static else None,
                                        control=side == "control")
                times[side].append(value)
        result.update(compare_paths(times["plain"], times[scope], times.get("control"),
                                    self.args.objective))
        result["reason"] = "accepted" if result["passed"] else (
            "control" if accept(result["ratios"]) else "holdout")
        if scope == "prepared_execute":
            self.add_preparation(result, times, seeds)
        return result

    def add_preparation(self, row, times, seeds):
        n, state = row["n"], self.args.objective
        prep = [self.preparations[n, seed, False] for seed in seeds]

        def savings(reference):
            return [a[state] - b[state] for a, b in zip(times[reference], times["prepared_execute"])]

        row["control_prepare_ns"] = median(self.preparations[n, seed, True] for seed in seeds)
        if self.burst:
            row["prepare_ns"] = median(prep)
            return
        row.update(preparation_cost(prep, savings("plain")))
        if "api_out" in times:
            row["break_even_vs_direct"] = preparation_cost(prep, savings("api_out"))["break_even_calls"]

    def audit(self, n, selected, baseline, trial, start, nonempty):
        static = self.args.static
        modes = ["plain"] if static else ["plain", "baseline"]
        modes += [s for s in self.scopes if not static or s in selected]
        if not static:
            # With an empty final table both controls are exactly the same
            # binary as deployment. No duplicate processes are needed.
            if nonempty:
                modes += ["control_" + s for s in self.scopes]
        times = {mode: [] for mode in modes}
        seeds = [start + 2 * i for i in range(HOLDOUT)]
        for block, seed in enumerate(seeds):
            shift = block % len(modes)
            for side in modes[shift:] + modes[:shift]:
                control = side.startswith("control_")
                scope = side.removeprefix("control_")
                request = selected[side] if side == STATIC else "auto"
                profile = trial if side in DYNAMIC else None
                expect = ("hit" if side in selected else "miss") if profile else "none"
                actual, value = self.measure(n, request, seed, scope, selected.get(side, baseline),
                                             profile, expect, control=control)
                if side == "plain":
                    baseline = actual
                times[side].append(value)
        state = self.args.objective
        for scope in self.scopes:
            hit = scope in selected
            measured = times.get(scope)
            row = dict(n=n, scope=scope, hit=hit, selected=selected.get(scope, baseline),
                       baseline=baseline, plain_ns=median(t[state] for t in times["plain"]),
                       baseline_ns=median(t[state] for t in times["baseline"]) if not static else None,
                       tuned_ns=None, overhead_ns=None, speedup=None, prepare_ns=None,
                       break_even_calls=None, status="plain_only", ratios=[])
            if measured:
                control = None if static else times.get("control_" + scope, measured)
                row.update(compare_paths(times["plain"], measured, control, state))
                row["overhead_ns"] = median(t[state] - p[state] for t, p in zip(measured, times["plain"]))
                row["status"] = ("accepted" if row["passed"] else "rejected") if hit else "miss"
                if scope == "prepared_execute":
                    if "control_" + scope not in times:
                        for seed in seeds:
                            self.preparations[n, seed, True] = self.preparations[n, seed, False]
                    self.add_preparation(row, times, seeds)
            else:
                row["states"] = {
                    name: dict(plain_ns=median(t[name] for t in times["plain"]), passed=False)
                    for name in times["plain"][0]
                }
            yield row


def fit_models(session):
    args = session.args
    progress = session.progress
    progress.stage("discovery")
    models = [session.fit(args.sizes[0])]
    workers = environment(session.context)[1]

    def count(sizes):
        return DISCOVERY * sum(3 + int(1 < workers <= n) for n in sizes)

    progress.total = count(args.sizes)
    models.extend(session.fit(n) for n in args.sizes[1:])
    cache = ranges.cache_sizes(session.context)
    remaining = args.probe_budget
    while remaining:
        probes = ranges.next_probes(models, workers, min(2, remaining), cache_bytes=cache)
        if not probes:
            break
        progress.stage("adaptive", count(probes))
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
    probes = [(span, n) for span in spans for n in ranges.probes_for(span, models)]
    session.progress.stage("interior", len(probes) * HOLDOUT * 3)
    for interval, n in probes:
        lo, hi, scope, candidate = interval
        model = dict(n=n, candidate=candidate, baseline=baselines[lo], validate=True)
        row = session.validate(model, scope, trial, interior=True)
        checks.append(dict(row, lo=lo, hi=hi))
        if row["reason"] != "accepted":
            failed.add(interval)
    return ranges.split_failed(spans, failed, models, checks), checks


def stable_exact(models, audits, checks=()):
    """Keep only anchors and verified probes saving 10% in every audit pair."""
    anchors = {m["n"] for m in models}
    probes = {(c["scope"], c["n"], c["candidate"])
              for c in checks if c["reason"] == "accepted"}
    common = None
    for audit in audits:
        stable = {(row["n"], row["n"], row["scope"], row["selected"])
                  for row in audit["rows"]
                  if (row["n"] in anchors or (row["scope"], row["n"], row["selected"]) in probes)
                  and row["status"] == "accepted" and max(row["gate_ratios"]) <= 0.90}
        common = stable if common is None else common & stable
    records = sorted(common or (), key=lambda r: (SCOPES[r[2]], r[0]))
    return ranges.limit_records(records, models)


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
        active, misses = [], []
        for n in sorted(points):
            matches = {}
            for scope, queue in queues.items():
                while queue and queue[-1][1] < n:
                    queue.pop()
                if queue and queue[-1][0] <= n:
                    matches[scope] = queue[-1]
            (active if matches else misses).append((n, matches))
        # A rejected table will be rebuilt. Defer miss-only points until all
        # hits pass so we only pay for the full miss audit once.
        for phase, batch in (("hits", active), ("misses", misses)):
            if rejected or not batch:
                continue
            modes = (2 if phase == "hits" else 1) if session.args.static else (6 if spans else 4)
            session.progress.stage(f"audit {attempt + 1} {phase}", len(batch) * HOLDOUT * modes)
            for n, matches in batch:
                selected = {scope: r[3] for scope, r in matches.items()}
                for row in session.audit(n, selected, baselines.get(n), trial,
                                         1000 + 20 * attempt, bool(spans)):
                    rows.append(row)
                    if row["status"] == "rejected":
                        rejected.add(matches[row["scope"]])
        rows.sort(key=lambda r: (r["n"], r["scope"]))
        audits.append(dict(intervals=spans, rows=rows))
        atomic_json(session.args.output / "partial.json",
                    dict(stage="audit", attempt=attempt + 1, rejected=len(rejected),
                         intervals=spans, rows=rows))
        if not rejected:
            return data, audits
        # Exact anchors and probes surviving a split must pass another
        # complete-table audit, including fresh measurements on the new table.
        if attempt == 2:
            # A noisy point should not erase stable wins in unrelated ranges.
            # Try one conservative exact table before falling back to AUTO.
            spans = stable_exact(models, audits, checks)
        elif attempt >= 3:
            spans = []
        else:
            spans = ranges.split_failed(spans, rejected, models, checks, rows)
    raise ValueError("final add audit did not converge")


def write_csv(path, rows):
    # Keep a stable header even if discovery rejects every candidate.
    costs = "plain_ns tuned_ns control_ns passed"
    extra = "speedup control_speedup prepare_ns control_prepare_ns break_even_calls"
    columns = {
        "validation.csv": f"n scope candidate reason {costs} {extra}",
        "final.csv": (f"n scope hit selected baseline status baseline_ns {costs} overhead_ns "
                      f"{extra} break_even_vs_direct"),
        "states.csv": f"n scope state path approved {costs}",
    }[path.name].split()
    keys = ("ratios", "control_ratios", "gate_ratios")
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(columns + [f"{k[:-1]}_{i + 1}" for k in keys for i in range(HOLDOUT)])
        for row in rows:
            writer.writerow([row.get(k) for k in columns]
                            + [x for k in keys for x in (row.get(k) or [""] * HOLDOUT)])


def state_rows(final, objective):
    rows = []
    for row in final["rows"]:
        for state, values in row.get("states", {}).items():
            path = "hit" if row["hit"] else row["status"]
            if state == "nested":
                path = "fallback"
            rows.append(dict(n=row["n"], scope=row["scope"], state=state, path=path,
                             approved=row["hit"] and state == objective and values["passed"],
                             **values))
    return rows


def measure_table(session, work):
    """Measure and re-audit exactly the table that will be deployed."""
    args, progress = session.args, session.progress
    models = fit_models(session)
    key = environment(session.context)
    session.control.write_bytes(encode(*key, []))
    candidates = [(m["n"], m["n"], scope, m["candidate"]) for m in models if m["validate"]
                  for scope in session.scopes]
    partial = args.output / "partial.json"
    atomic_json(partial, dict(stage="discovery", models=models))
    trial = work / "trial.bin"
    trial.write_bytes(encode(*key, candidates))
    progress.stage("holdout", len(candidates) * HOLDOUT * (2 if args.static else 3))
    validation = [session.validate(model, scope, trial)
                  for model in models for scope in session.scopes]
    atomic_json(partial, dict(stage="holdout", validation=validation))
    spans, checks = verify_interiors(session, models, validation, trial, key)
    atomic_json(partial, dict(stage="interior", intervals=spans, interior=checks))
    data, audits = audit_final(session, models, checks, spans, trial, key)
    return models, validation, checks, audits, data


def calibrate(args):
    with Progress(args) as progress, tempfile.TemporaryDirectory(dir=args.output) as directory:
        work = Path(directory)
        session = Session(args, progress, work)
        models, validation, checks, audits, data = measure_table(session, work)
        key = environment(session.context)
        final = audits[-1]
        progress.stage("export")
        state_crossovers = {}
        if not args.static:
            for state in models[0]["state_costs"]:
                by_state = [dict(m, costs=m["state_costs"][state]) for m in models]
                state_crossovers[state] = ranges.find_crossovers(by_state, key[1])
        atomic_json(work / "profile.json", dict(
            format=FORMAT, fingerprint=key[0], workers=key[1], models=models, validation=validation,
            objective=args.objective, idle_us=args.idle_us, state_crossovers=state_crossovers,
            adaptive_sizes=[m["n"] for m in models if m["n"] not in args.sizes],
            crossovers=state_crossovers.get(args.objective, []),
            interior=checks, audits=audits, intervals=final["intervals"],
            cost_segments=ranges.cost_segments(final)))
        write_csv(work / "validation.csv", validation)
        write_csv(work / "final.csv", final["rows"])
        write_csv(work / "states.csv", state_rows(final, args.objective))
        with (work / "machine_profile.hpp").open("w") as out:
            print("#pragma once\nnamespace mdtensor::tuning {", file=out)
            print("inline constexpr unsigned char machine_profile[] = {", file=out)
            for i in range(0, len(data), 16):
                print("    " + ", ".join(map(str, data[i:i + 16])) + ",", file=out)
            print("};\n} // namespace mdtensor::tuning", file=out)
        (work / "profile.bin").write_bytes(data)
        progress.check_replay()
        if args.resume:
            session.samples.replace(args.output / "samples.jsonl")
        for name in ("profile.json", "validation.csv", "final.csv", "states.csv",
                     "machine_profile.hpp", "profile.bin"):
            (work / name).replace(args.output / name)
        (args.output / "partial.json").unlink(missing_ok=True)
        progress.finish()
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
    parser.add_argument("--objective", choices=OBJECTIVES,
                        help="dynamic optimization objective (default steady)")
    parser.add_argument("--idle-us", type=int,
                        help="idle pause in microseconds (default 1000, 0 disables probes)")
    parser.add_argument("--progress-interval", type=float, default=10,
                        help="seconds between process-boundary updates (0 for quiet)")
    parser.add_argument("--resume", action="store_true", help="replay a matching checkpoint")
    args = parser.parse_args()
    if args.static and (args.objective or args.idle_us):
        parser.error("static calibration uses all seven repetitions without latency probes")
    args.objective = args.objective or ("full" if args.static else "steady")
    if args.idle_us is None:
        args.idle_us = 0 if args.static else 1000
    if not 0 <= args.idle_us <= 1000000:
        parser.error("--idle-us must be in 0..1000000")
    if not args.idle_us and args.objective in ("first_call", "idle"):
        parser.error("this objective requires a positive --idle-us")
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
            or len(set(args.sizes)) != len(args.sizes) or len(args.sizes) + args.probe_budget > ranges.MAX_RECORDS // 2):
        parser.error(f"provide up to 32768 distinct lengths (including probes) between 1 and {MAX_N}")
    if not math.isfinite(args.min_time) or args.min_time <= 0:
        parser.error("--min-time must be positive and finite")
    try:
        if not args.resume:
            args.output.mkdir(parents=True, exist_ok=True)
            # An interruption before the first checkpoint can leave the
            # static directory empty or just the unpublished checkpoint.
            if any(p.name != "checkpoint.json.tmp" for p in args.output.iterdir()):
                raise ValueError("use an empty output directory or --resume")
        calibrate(args)
    except KeyboardInterrupt:
        sys.exit(f"Interrupted. Resume with the same arguments and --resume ({args.output})")
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
