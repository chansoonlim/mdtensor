# SPDX-License-Identifier: Apache-2.0
"""Propose and independently verify gaps between exact expression hits."""

from expression_cost import AUTO, validate_candidate
from ranges import arithmetic_threshold, sine_threshold

SINE_KEYS = {13441, 631169}


def thresholds(cap, keys):
    # Every current tree contains arithmetic. The two sine trees may change
    # their AUTO baseline at either operation's parallel transition.
    if cap > 1:
        yield arithmetic_threshold(cap)
        if not SINE_KEYS.isdisjoint(keys):
            yield sine_threshold(cap)


def _probes(left, right):
    gap = right - left
    points = [(left + right) // 2]
    # Aligned anchors can hide the cost of partial vectors on either side.
    if gap >= 8:
        points.extend((left + 1, right - 1))
    if gap >= 4096:
        points.extend((left + gap // 4, left + 3 * gap // 4))
    return tuple(sorted(points))


def propose(records, cap):
    """Return (tree, lo, hi, choice, probes) for inclusive interiors only.

    Each measured anchor remains an exact record and each miss breaks a run.
    Reuse a decision only after a separate holdout at the proposed probes.
    """
    plans = []
    anchors = sorted(records)
    for a, b in zip(anchors, anchors[1:]):
        key, left = a
        other, right = b
        if (key != other or not records[a] or not records[b] or
                left < 1024 or right <= left + 1 or right > 2 * left or
                any(left < n <= right for n in thresholds(cap, (key,)))):
            continue
        # Match the stable tie break of tune_expression.best.
        first, last = (min(records[c], key=lambda row: row[1]) for c in (a, b))
        choice = first[0]
        if choice != last[0] or choice == AUTO or choice[2] > cap:
            continue
        # Allow fixed overhead plus linear growth, with 50% headroom for
        # both the conservative selected cost and the public AUTO baseline.
        if any(2 * x > 3 * y or 2 * y * left > 3 * x * right
               for x, y in zip(first[1:], last[1:])):
            continue
        plans.append((key, left + 1, right - 1, choice, _probes(left, right)))
    return plans


def controls(choice):
    trials = [AUTO, choice]
    if choice[0] == "prepared":
        trials.append(("direct", *choice[1:]))
    return trials


def validate(plans, samples, gain):
    """Retain a gap only if the locked choice passes at every interior probe."""
    accepted = []
    for plan in plans:
        key, lo, hi, choice, probes = plan
        if lo > hi or probes != _probes(lo - 1, hi + 1):
            raise ValueError("invalid expression interval probes")
        for n in probes:
            sample = samples[key, n]
            passed, _ = validate_candidate(sample[AUTO], sample[choice], min_gain=gain)
            if passed and choice[0] == "prepared":
                passed, _ = validate_candidate(sample[("direct", *choice[1:])],
                                               sample[choice], min_gain=gain)
            if not passed:
                break
        else:
            accepted.append(plan)
    return accepted


def audit_prune(plans, rejected):
    """Drop both adjacent gaps when a shared anchor fails the deployment audit."""
    failed = set(rejected)
    survivors = []
    for plan in plans:
        key, lo, hi, _, probes = plan
        if all((key, n) not in failed for n in (lo - 1, hi + 1, *probes)):
            survivors.append(plan)
    return survivors
