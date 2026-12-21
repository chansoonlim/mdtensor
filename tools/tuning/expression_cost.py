# SPDX-License-Identifier: Apache-2.0
"""Compare steady costs for one exact expression, length and environment.

A position holds one whole-expression measurement per independent seed.
All alternatives use the same seed order, including the public AUTO path.
The caller must supply fresh seeds to validate the selected candidate.
"""

from statistics import median
import sys


AUTO = ("auto", "auto", 0)
_ROUTES = ("direct", "fused", "prepared")
_BACKENDS = ("native", "simd", "openmp")


def _validate_key(key):
    if not isinstance(key, tuple) or len(key) != 3 or type(key[2]) is not int:
        raise ValueError("invalid expression candidate")
    if key == AUTO:
        return
    route, backend, workers = key
    if (route not in _ROUTES or backend not in _BACKENDS or
            (workers < 2 if backend == "openmp" else workers != 1)):
        raise ValueError("inconsistent route, backend or team")


def _order(key):
    route, backend, workers = key
    return workers, _ROUTES.index(route), _BACKENDS.index(backend)


def _check_gain(gain):
    if type(gain) not in (float, int) or not 0 <= gain < 1:
        raise ValueError("min_gain must be in [0, 1)")


def _prices(values):
    if (not isinstance(values, (list, tuple)) or len(values) < 3 or
            any(type(t) not in (float, int) or not 0 < t <= sys.float_info.max
                for t in values)):
        raise ValueError("expected at least three positive finite seed costs")
    costs = [float(t) for t in values]
    if median(costs) > sys.float_info.max:
        raise ValueError("unrepresentable cost")
    return costs


def _compare(plain, chosen, min_gain):
    if len(plain) != len(chosen):
        raise ValueError("mismatched seed counts")
    ratios = [a / b for a, b in zip(chosen, plain)]
    if not all(0 < r <= sys.float_info.max for r in ratios):
        raise ValueError("unrepresentable cost ratio")

    # Compare within each seed first. Two independently sorted medians can
    # reverse the winner. Charge one robust scale estimate for uncertainty.
    # This is a dispersion margin, not a statistical confidence interval.
    center = median(ratios)
    mad = median(abs(r - center) for r in ratios)
    penalty = 1.4826 * mad
    upper = center + penalty
    if upper > sys.float_info.max:
        raise ValueError("unrepresentable dispersion")
    worst = max(ratios)
    wins = sum(r < 1 for r in ratios)
    count = len(ratios)
    if worst > 1.10:
        reason = "regression"
    elif 5 * wins < 4 * count:
        reason = "wins"
    elif center > 1 - min_gain:
        reason = "gain"
    elif upper > 1 - min_gain:
        reason = "dispersion"
    else:
        reason = "accepted"
    return dict(plain_ns=median(plain), chosen_ns=median(chosen), count=count,
                wins=wins, win_fraction=wins / count, median_ratio=center,
                mad_ratio=mad, penalty=penalty, upper_ratio=upper, worst_ratio=worst,
                min_gain=min_gain, passed=reason == "accepted", reason=reason)


def validate_candidate(plain, chosen, *, min_gain=0.03):
    """Gate the locked choice against AUTO on independent holdout seeds."""
    _check_gain(min_gain)
    result = _compare(_prices(plain), _prices(chosen), min_gain)
    return result["passed"], result


def select_candidate(samples, *, min_gain=0.03):
    """Return (key or None, report) for discovery, before independent validation.

    Prefer fewer workers and simpler routes. Every promotion must beat both
    AUTO and the incumbent by the required margin. A prepared candidate must
    also establish a benefit over its matching direct path when measured.
    """
    _check_gain(min_gain)
    if not isinstance(samples, dict) or AUTO not in samples:
        raise ValueError("missing AUTO seed costs")
    for key in samples:
        _validate_key(key)
    costs = {key: _prices(values) for key, values in samples.items()}

    winner = None
    records = []
    for key in sorted(costs.keys() - {AUTO}, key=_order):
        chosen = costs[key]
        auto = _compare(costs[AUTO], chosen, min_gain)
        row = dict(key=list(key), vs_auto=auto)
        records.append(row)
        if not auto["passed"]:
            row["reason"] = "auto"
            continue
        route, backend, workers = key
        direct = ("direct", backend, workers)
        if route == "prepared" and direct in costs:
            row["vs_direct"] = _compare(costs[direct], chosen, min_gain)
            if not row["vs_direct"]["passed"]:
                row["reason"] = "direct"
                continue
        if winner is not None:
            row["incumbent"] = list(winner)
            row["vs_incumbent"] = _compare(costs[winner], chosen, min_gain)
            if not row["vs_incumbent"]["passed"]:
                row["reason"] = "incumbent"
                continue
        row["reason"] = "promoted"
        winner = key

    return winner, dict(plain_ns=median(costs[AUTO]), min_gain=min_gain,
                        chosen_ns=median(costs[winner or AUTO]), candidates=records,
                        winner=list(winner) if winner else None)
