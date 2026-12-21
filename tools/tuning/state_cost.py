# SPDX-License-Identifier: Apache-2.0
"""Paired add costs for distinct execution states, in nanoseconds."""

import math
from statistics import median

OBJECTIVES = ("steady", "initial", "first_call", "idle")
_TIMES = {"first_call_ns": "first_call", "idle_call_ns": "idle", "nested_call_ns": "nested"}
_BURST = {"burst_ns", "burst_prepare_ns"}
_PROBES = set(_TIMES) | {"nested_backend", "nested_hit"} | _BURST


def _positive(value):
    return type(value) in (float, int) and 0 < value < math.inf


def read_probes(rows, idle_us, nested):
    """The benchmark copies each single-call probe across seven repetitions."""
    iterations = [r for r in rows if r.get("run_type", "iteration") == "iteration"]
    if len(iterations) != 7 or type(idle_us) is not int or idle_us < 0:
        raise ValueError("invalid probe settings or repetition count")
    expected = set()
    if idle_us:
        expected = _PROBES - _BURST if nested else {"first_call_ns", "idle_call_ns"}
    for row in iterations:
        if _PROBES.intersection(row) != expected:
            raise ValueError("unexpected or missing single-call probes")
        for key in expected:
            value = row[key]
            if (type(value) not in (int, float) or value != iterations[0][key]
                    or (key in _TIMES and not _positive(value))):
                raise ValueError(f"invalid or inconsistent {key}")
    first = iterations[0]
    if idle_us and nested and (first["nested_backend"] not in (1, 2) or first["nested_hit"] != 0):
        raise ValueError("nested execution must fall back to native or SIMD")
    return {key: first[key] for key in sorted(expected)}


def read_burst(rows, prepared):
    """Count one timed group, even though seven rows carry its counters."""
    iterations = [r for r in rows if r["run_type"] == "iteration"]
    expected = _BURST if prepared else {"burst_ns"}
    if len(iterations) != 7:
        raise ValueError("missing burst rows")
    for row in iterations:
        if (type(row.get("iterations")) is not int or row["iterations"] != 1
                or _PROBES.intersection(row) != expected):
            raise ValueError("missing or unexpected burst counters")
        for name in expected:
            if not _positive(row[name]) or row[name] != iterations[0][name]:
                raise ValueError(f"invalid or inconsistent {name}")
    return {k: iterations[0][k] for k in sorted(expected)}


def costs(wall_ns, counters):
    """Keep batch means and single operations separate even for the first run."""
    if len(wall_ns) != 7 or not all(type(t) in (int, float) and 0 <= t < math.inf
                                    for t in wall_ns):
        raise ValueError("expected seven finite nonnegative iteration means")
    if "burst_ns" in counters:
        # A prepared group pays for one actual plan construction. Do not
        # reuse the steady-state amortization estimate or count it twice.
        if not all(_positive(counters[k]) for k in _BURST if k in counters):
            raise ValueError("expected positive burst and preparation times")
        total = counters["burst_ns"] + counters.get("burst_prepare_ns", 0)
        if not _positive(total):
            raise ValueError("invalid burst total")
        return {"burst": total}
    if 0 in wall_ns:
        raise ValueError("expected positive iteration means")
    result = dict(steady=median(wall_ns[3:]), initial=wall_ns[0], full=median(wall_ns))
    result.update((state, counters[key]) for key, state in _TIMES.items() if key in counters)
    if not all(map(_positive, result.values())):
        raise ValueError("invalid state cost")
    return result


def predict_burst(backend, calls, *, discovery, first, steady, prepare):
    """Estimate an audited path from independent calibration data only.

    discovery is a complete execution at this exact gap, count and size.
    prepare is zero for direct calls, or one separate plan construction.
    Missing terms stay missing rather than borrowing a neighbouring key.
    """
    if (backend not in ("native", "simd", "openmp") or
            type(calls) is not int or not 1 <= calls <= 1024 or
            not _positive(discovery) or
            any(t is not None and not _positive(t) for t in (first, steady)) or
            (prepare is not None and
             (type(prepare) not in (float, int) or not 0 <= prepare < math.inf))):
        raise ValueError("invalid burst calibration")
    exact = linear = None
    if prepare is not None:
        exact = discovery + prepare
        if first is not None and (calls == 1 or steady is not None):
            linear = first + (calls - 1) * (steady or 0) + prepare
        if not _positive(exact) or (linear is not None and not _positive(linear)):
            raise ValueError("invalid burst prediction")
    # Team activation and scheduling can extend beyond the first call.
    predicted, source = ((exact, "openmp_group") if backend == "openmp"
                         else (linear, "first_plus_steady"))
    if predicted is None:
        source = "unavailable"
    return dict(predicted_ns=predicted, prediction_source=source,
                exact_group_ns=exact, linear_ns=linear)


def accept(ratios):
    """Require four wins, at least 10% median savings and at most 10% slowdown."""
    return (len(ratios) == 5 and all(_positive(r) and r <= 1.10 for r in ratios)
            and median(ratios) <= 0.90 and sum(r < 1.0 for r in ratios) >= 4)


def assess(plain, tuned, control, objective):
    """Compare five same-seed pairs against plain AUTO and any forced miss.

    Choose the faster reference within each pair. Independent medians can
    hide regressions when different controls are faster on different seeds.
    Nested observations always describe fallback and cannot authorize a hit.
    """
    groups = (plain, tuned) if control is None else (plain, tuned, control)
    if any(len(group) != 5 for group in groups):
        raise ValueError("expected five complete pairs per state")
    states = plain[0].keys()
    if (objective not in (*OBJECTIVES, "full", "burst") or objective not in states
            or any(row.keys() != states or not all(map(_positive, row.values()))
                   for group in groups for row in group)):
        raise ValueError("missing or inconsistent state costs")

    results = {}
    for state in states:
        p, t = [row[state] for row in plain], [row[state] for row in tuned]
        c = [row[state] for row in control] if control is not None else []
        ratios = [a / b for a, b in zip(t, p)]
        against_control = [a / b for a, b in zip(t, c)]
        gate = [max(a, b) for a, b in zip(ratios, against_control)] if c else ratios.copy()
        if not all(map(_positive, ratios + against_control)):
            raise ValueError("invalid paired time ratio")
        passed = (state != "nested" and accept(ratios) and
                  (not c or accept(against_control)) and accept(gate))
        results[state] = dict(plain_ns=median(p), tuned_ns=median(t),
                              control_ns=median(c) if c else None,
                              ratios=ratios, control_ratios=against_control,
                              gate_ratios=gate, passed=passed)
    return results
