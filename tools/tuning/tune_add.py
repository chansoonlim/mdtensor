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

SCOPES = {"api_out": 1, "prepared_execute": 2}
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


def normalize(doc, reference, n, request, seed, scope, expected=None):
    """Validate one process before comparing costs across different requests."""
    context, rows = doc["context"], doc["benchmarks"]
    fields = dict(backend=request, dtype="ps", accuracy="balanced", shape="n",
                  layout="contiguous row-major", tuning_scope=scope, tuning_seed=str(seed),
                  tuning_loaded="no" if scope == "baseline" else "yes")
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
    name = f"add/ps/{request}/{n}/real_time"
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
    data = bytearray(struct.pack("<8sQII", b"MDTADD01", fingerprint, workers, len(records)))
    for scope, n, backend in sorted((SCOPES[s], k, b) for (k, s), b in records.items()):
        if not 0 < n <= MAX_N or (backend == "openmp" and not 1 < workers <= n):
            raise ValueError("invalid length or OpenMP worker count")
        data.extend(struct.pack("<QII", n, scope, BACKENDS[backend]))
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
        self.context = None
        self.runs = args.output / "runs"
        self.runs.mkdir()
        self.preparations = {}

    def measure(self, n, request, seed, scope="baseline", expected=None, profile=None):
        raw = self.runs / f"{n}-{seed}-{request}-{scope}.json"
        env = os.environ.copy()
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
                "format": "MDTADD01", "platform": platform.platform(), "context": self.context,
                "sizes": self.args.sizes, "min_time": self.args.min_time,
                "repetitions": REPETITIONS, "discovery": DISCOVERY, "holdout": HOLDOUT,
                "validate_all": self.args.validate_all,
            })
        try:
            selected, values = normalize(doc, self.context, n, request, seed, scope, expected)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{raw.name}: {error}") from error
        sample = dict(file=raw.name, n=n, seed=seed, request=request, scope=scope,
                      selected=selected, wall_ns=values)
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
        baseline, first = self.measure(n, "auto", 1)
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
                _, value = self.measure(n, request, 2 * block + 1, expected=expected)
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

    def validate(self, model, scope, trial):
        n = model["n"]
        ratios, savings, preparation = [], [], []
        if model["validate"]:
            for block in range(HOLDOUT):
                seed = 100 * SCOPES[scope] + 2 * block
                pair = ["baseline", scope]
                if block % 2:
                    pair.reverse()
                times = {}
                for side in pair:
                    tuned = side != "baseline"
                    expected = model["candidate"] if tuned else model["baseline"]
                    _, times[side] = self.measure(n, "auto", seed, side, expected,
                                                  trial if tuned else None)
                ratios.append(times[scope] / times["baseline"])
                if scope == "prepared_execute":
                    savings.append(times["baseline"] - times[scope])
                    preparation.append(self.preparations[n, seed])
        reason = "accepted" if accept(ratios) else ("holdout" if ratios else "discovery")
        result = dict(n=n, scope=scope, candidate=model["candidate"], reason=reason,
                      ratios=ratios)
        if preparation:
            result["prepare_ns"] = median(preparation)
            gain = median(savings)
            result["break_even_calls"] = (math.ceil(median(preparation) / gain)
                                          if gain > 0 else None)
        return result


def calibrate(args):
    session = Session(args)
    models = [session.fit(n) for n in args.sizes]
    key = environment(session.context)
    candidates = {(m["n"], scope): m["candidate"] for m in models if m["validate"]
                  for scope in SCOPES}
    # Validate the actual API, including lookup, in fresh processes against
    # the unchanged AUTO path. Never ship the unvalidated candidate table.
    with tempfile.TemporaryDirectory(dir=args.output) as work:
        trial = Path(work) / "trial.bin"
        trial.write_bytes(encode(*key, candidates))
        validation = [session.validate(model, scope, trial)
                      for model in models for scope in SCOPES]

    accepted = {(v["n"], v["scope"]): v["candidate"]
                for v in validation if v["reason"] == "accepted"}
    save_json(args.output / "profile.json", dict(format="MDTADD01", fingerprint=key[0],
              workers=key[1], models=models, validation=validation))
    with (args.output / "validation.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["n", "scope", "candidate", "reason"] +
                        [f"ratio_{i + 1}" for i in range(HOLDOUT)])
        for v in validation:
            writer.writerow([v["n"], v["scope"], v["candidate"], v["reason"]] +
                            (v["ratios"] or [""] * HOLDOUT))

    data = encode(*key, accepted)
    with (args.output / "machine_profile.hpp").open("w") as out:
        print("#pragma once\nnamespace mdtensor::tuning {", file=out)
        print("inline constexpr unsigned char machine_profile[] = {", file=out)
        for i in range(0, len(data), 16):
            print("    " + ", ".join(map(str, data[i:i + 16])) + ",", file=out)
        print("};\n} // namespace mdtensor::tuning", file=out)
    (args.output / "profile.bin").write_bytes(data)
    print(f"{len(accepted)}/{len(validation)} entries accepted in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path, help="benchmarks/math/add/main")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    parser.add_argument("--min-time", type=float, default=0.05, help="seconds per repetition")
    parser.add_argument("--validate-all", action="store_true",
                        help="exercise holdout even if discovery predicts little benefit")
    args = parser.parse_args()
    args.executable = args.executable.absolute()
    if os.getenv("MDTENSOR_BENCHMARK_FLAGS", "").strip().lower() in ("", "unknown"):
        parser.error("set MDTENSOR_BENCHMARK_FLAGS to the effective build flags")
    if (not all(0 < n <= MAX_N for n in args.sizes)
            or len(set(args.sizes)) != len(args.sizes) or len(args.sizes) > 32768):
        parser.error(f"provide up to 32768 distinct lengths between 1 and {MAX_N}")
    if not math.isfinite(args.min_time) or args.min_time <= 0:
        parser.error("--min-time must be positive and finite")
    try:
        args.output.mkdir(parents=True)
        calibrate(args)
    except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
