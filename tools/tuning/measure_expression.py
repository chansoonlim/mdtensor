# SPDX-License-Identifier: Apache-2.0
"""Collect matched expression trials, with one isolated process per seed."""

import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from expression_cost import AUTO
from expression_ranges import SINE_KEYS
from ranges import arithmetic_threshold, sine_threshold
from progress import atomic_json, digest
import tune_add as add

DEPLOYED = ("deployed", "auto", 0)
MISS = ("miss", "auto", 0)
SHORT_LIMIT = 128
ROUTES = ("auto", "direct", "prepared", "fused")
BACKENDS = ("auto", "native", "simd", "openmp")

# Key, ordered expression, operation count and number of additions. The
# C++ benchmark checks each key against expression_ir() at compile time.
TREES = {
    56: ("(a+b)+c", 2, 2),
    52: ("a+(b+c)", 2, 2),
    228: ("(a+b)+(c+d)", 3, 3),
    76801: ("(a*b)+c", 2, 1),
    6359041: ("(a+(b-c))/d", 3, 1),
    13441: ("sin(a+b)", 2, 1),
    631169: ("sin(a)+(b*c)", 3, 1),
}


def _json(path):
    # A duplicate counter or context field must never silently shadow a value.
    def fields(pairs):
        data = dict(pairs)
        if len(pairs) != len(data):
            raise ValueError(f"duplicate JSON field in {path.name}")
        return data

    def invalid(token):
        raise ValueError(f"invalid JSON constant {token} in {path.name}")

    return json.loads(path.read_bytes(), object_pairs_hook=fields, parse_constant=invalid)


def _allowed(teams):
    return {AUTO, DEPLOYED, MISS} | {
        (route, backend, team) for route in ROUTES[1:] for team in teams
        for backend in (("native", "simd") if team == 1 else ("openmp",))
    }


def _patterns(cases, allowed):
    # Group identical route lists to keep the command line short. A Cartesian
    # product of keys and sizes would measure unrequested holdout candidates.
    groups, names = {}, {}
    for (key, n), choices in cases.items():
        if (type(key) is not int or key not in TREES or
                type(n) is not int or not 0 < n < 2**31 or not choices):
            raise ValueError("invalid expression or length")
        paths = []
        for choice in choices:
            if choice == MISS and (n > SHORT_LIMIT or DEPLOYED not in choices):
                raise ValueError("short miss requires a matching deployment trial")
            if (not isinstance(choice, tuple) or choice not in allowed or
                    type(choice[2]) is not int):
                raise ValueError("invalid expression candidate")
            path = "/".join(map(str, choice))
            name = f"expr/{key}/{n}/{path}/real_time"
            if name in names:
                raise ValueError(f"duplicate candidate {name}")
            names[name] = (key, n), choice
            paths.append(path)
        groups.setdefault((key, "|".join(sorted(paths))), []).append(n)
    filters = [f"{key}/({'|'.join(map(str, sorted(sizes)))})/({paths})"
               for (key, paths), sizes in sorted(groups.items())]
    if not filters:
        raise ValueError("empty expression trials")
    return "^expr/(" + "|".join(filters) + ")/real_time$", names


def _counter(row, key):
    v = row[key]
    if type(v) not in (int, float) or not 0 <= v < 2**31 or int(v) != v:
        raise ValueError(f"invalid expression counter {key}")
    return int(v)


def _auto_backend(case, cap, deployed):
    key, n = case
    if deployed and n <= SHORT_LIMIT:
        return "short"
    if cap > 1:
        if n >= arithmetic_threshold(cap):
            return "openmp"
        if key in SINE_KEYS and n >= sine_threshold(cap):
            return "mixed"
    return "simd" if n >= 32 else "native"


def _rows(rows, expected, allowed, cap):
    results, observed = {}, {}
    pending = expected.copy()
    for row in rows:
        name = row["run_name"]
        if (name not in pending or name != row["name"] or row.get("error_occurred")
                or row.get("skipped") or row["run_type"] != "iteration"
                or any(type(row[k]) is not int or row[k] != value for k, value in
                       (("threads", 1), ("repetitions", 1), ("repetition_index", 0)))
                or type(row["iterations"]) is not int or row["iterations"] < 1
                or row["time_unit"] != "ns"):
            raise ValueError(f"unexpected expression measurement {name}")
        case, requested = pending.pop(name)
        wall, _ = add.compare.timing(row)
        r, b = _counter(row, "route"), _counter(row, "backend")
        if r >= len(ROUTES) or b >= len(BACKENDS):
            raise ValueError(f"invalid expression counters for {name}")
        actual = ROUTES[r], BACKENDS[b], _counter(row, "actual_workers")
        _, operations, additions = TREES[case[0]]
        label = _auto_backend(case, cap, requested != AUTO) if actual == AUTO else actual[1]
        expected_path = AUTO if requested == MISS else requested
        if (not wall or actual not in allowed or
                _counter(row, "operations") != operations or
                _counter(row, "add_calls") != additions or
                (requested != DEPLOYED and expected_path != actual) or
                row["label"] != "selected=" + label):
            raise ValueError(f"inconsistent time or actual expression route for {name}")
        results.setdefault(case, {})[requested] = wall
        if requested == DEPLOYED:
            observed[case] = actual
    if pending:
        raise ValueError(f"missing expression measurement {next(iter(pending))}")
    return results, observed


class Runner:
    """Validate raw timing data on collection and on deterministic replay."""

    def __init__(self, binary, output, teams, flags, min_time, resume=False):
        if (not teams or any(type(v) is not int or not 1 <= v < 2**31 for v in teams)
                or 1 not in teams or len(set(teams)) != len(teams)
                or not isinstance(flags, str) or not flags.strip()
                or type(min_time) not in (int, float) or not 0 < min_time < math.inf):
            raise ValueError("invalid expression runner settings")
        self.binary = Path(binary).resolve(strict=True)
        self.binary_hash = digest(self.binary)
        self.teams = sorted(teams)
        self.cap = max(teams)
        self.flags = flags
        self.min_time = float(min_time)
        self.allowed = _allowed(teams)
        self.raw = Path(output).resolve() / "raw"
        self.raw.mkdir(parents=True, exist_ok=resume)
        self.resume = resume
        self.replayed = 0
        self.context = None
        self.fingerprint = 0
        self.observed = {}

    def _invoke(self, path, pattern, cases, seed, model):
        env = dict(os.environ, OMP_NUM_THREADS=str(self.cap), OMP_THREAD_LIMIT=str(self.cap),
                   OMP_DYNAMIC="FALSE", MDTENSOR_BENCHMARK_FLAGS=self.flags,
                   MDTENSOR_EXPRESSION_TEAMS=",".join(map(str, self.teams)),
                   MDTENSOR_EXPRESSION_KEYS=",".join(map(str, sorted({k for k, _ in cases}))),
                   MDTENSOR_EXPRESSION_SIZES=",".join(map(str, sorted({n for _, n in cases}))),
                   MDTENSOR_EXPRESSION_SEED=str(seed))
        env.pop("MDTENSOR_EXPRESSION_MODEL", None)
        if model is not None:
            env["MDTENSOR_EXPRESSION_MODEL"] = str(Path(model).resolve(strict=True))
        cmd = [str(self.binary), f"--benchmark_filter={pattern}",
               "--benchmark_repetitions=1", "--benchmark_enable_random_interleaving=true",
               f"--benchmark_min_time={self.min_time}s", "--benchmark_out_format=json",
               f"--benchmark_out={path}"]
        run = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.PIPE, text=True)
        if run.returncode:
            raise ValueError(f"expression benchmark failed for seed {seed}\n{run.stderr}")

    def _read(self, path, names, seed, model):
        try:
            doc = _json(path)
            ctx = doc["context"]
            fields = dict(tuning_loaded="yes" if model is not None else "no",
                          flags=self.flags, expression_seed=str(seed),
                          dtype="ps", accuracy="balanced", backend="auto",
                          shape="ordered expression tree, length n", layout="contiguous row-major")
            fp, workers = add.environment(ctx)
            if ctx["mdtensor.openmp"] != "disabled":
                fields.update(omp_thread_limit=str(self.cap), omp_num_threads=str(self.cap))
            fields.update(tuning_workers=str(self.cap), tuning_fingerprint=str(fp))
            if (workers != self.cap or self.fingerprint not in (0, fp) or
                    any(ctx["mdtensor." + k] != v for k, v in fields.items())):
                raise ValueError("unexpected expression environment or seed")
            add.compare.check_conditions({"context": self.context or ctx, "benchmarks": []},
                                         {"context": ctx, "benchmarks": []}, strict=True)
            values, observed = _rows(doc["benchmarks"], names, self.allowed, self.cap)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"invalid {path.name}: {error}") from error
        if self.context is None:
            self.context = ctx
            self.fingerprint = fp
        self.observed = observed
        return values

    def measure(self, stage, seed, cases, model=None):
        if (not re.fullmatch(r"[A-Za-z0-9_.-]+", stage) or
                type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError("invalid expression stage or seed")
        pattern, names = _patterns(cases, self.allowed)
        if any(c == DEPLOYED for _, c in names.values()) != (model is not None):
            raise ValueError("deployed trials require a matching deployment model")
        if digest(self.binary) != self.binary_hash:
            raise ValueError("expression benchmark executable changed")
        if self.resume and self.context is None:
            # Revalidate the real OpenMP team, including worker placement and
            # FP controls, even when every report is already in the cache.
            with tempfile.TemporaryDirectory(dir=self.raw) as temp:
                probe = Path(temp) / "probe.json"
                probe_cases = {(56, 7): [AUTO]}
                filt, expected = _patterns(probe_cases, self.allowed)
                self._invoke(probe, filt, probe_cases, 1, None)
                self._read(probe, expected, 1, None)

        stem = f"{stage}-{seed}"
        raw = self.raw / (stem + ".json")
        temp = self.raw / (stem + ".partial")
        receipt = self.raw / (stem + ".meta.json")
        request = dict(binary=self.binary_hash, teams=self.teams, flags=self.flags,
                       min_time=self.min_time, stage=stage, seed=seed, pattern=pattern,
                       model=digest(model) if model is not None else None)
        if receipt.exists() or raw.exists():
            if not self.resume or not receipt.is_file():
                raise ValueError(f"unexpected existing report {stem}")
            saved = _json(receipt)
            source = raw if raw.exists() else temp
            if (not source.is_file() or
                    saved != dict(request=request, sha256=digest(source))):
                raise ValueError(f"expression checkpoint mismatch for {stem}")
            data = self._read(source, names, seed, model)
            if source == temp:
                temp.replace(raw)
            self.replayed += 1
            return data

        # An interrupted run without a receipt can never authorize a replay.
        if temp.exists():
            temp.unlink()
        self._invoke(temp, pattern, cases, seed, model)
        data = self._read(temp, names, seed, model)
        if digest(self.binary) != self.binary_hash or (
                model is not None and request["model"] != digest(model)):
            raise ValueError("expression executable or deployment model changed during measurement")
        atomic_json(receipt, dict(request=request, sha256=digest(temp)))
        temp.replace(raw)
        return data
