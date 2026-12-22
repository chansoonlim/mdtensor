# SPDX-License-Identifier: Apache-2.0
"""Offline proposals for contiguous float32 add, using tune_add's model rows.

Discovery estimates only schedule measurements. A proposed (lo, hi, scope,
backend) covers inclusive lengths, with independent holdout required in each
unsampled gap. A failed span can retain its original anchors and individually
verified probes as exact candidates. Every changed table needs a fresh audit.
"""

MAX_RECORDS = 65536


# Match the packed float32 AUTO selector. A single worker stays serial.
def arithmetic_threshold(workers):
    return max(49152, 8192 * workers)


def sine_threshold(workers):
    return max(4096, 1024 * workers)


def cache_sizes(context):
    """Data and unified cache capacities reported by Google Benchmark, in bytes."""
    return sorted({c["size"] for c in context.get("caches", [])
                   if c.get("type") in ("Data", "Unified") and c.get("size", 0) > 0})


def _costs(model, workers):
    return {name: item["median_ns"] for name, item in model["costs"].items()
            if name in ("native", "simd") or
            (name == "openmp" and 1 < workers <= model["n"])}


def _ordered(models):
    return sorted(models, key=lambda m: m["n"])


def _crossing(a, b, workers):
    x, y = _costs(a, workers), _costs(b, workers)
    left, right = min(x, key=x.get), min(y, key=y.get)
    if left == right:
        return None
    lo, hi = a["n"], b["n"]
    estimate = None
    if right in x and left in y:
        # Opposite signs by construction. Do not extrapolate a missing cost.
        gain_left, gain_right = x[right] - x[left], y[left] - y[right]
        if gain_left + gain_right > 0:
            estimate = lo + (hi - lo) * (gain_left / (gain_left + gain_right))
    return dict(left_n=lo, right_n=hi, left_backend=left,
                right_backend=right, estimate=estimate)


def find_crossovers(models, workers):
    """Return adjacent changes in fastest eligible explicit loop, excluding AUTO."""
    points = _ordered(models)
    return [change for a, b in zip(points, points[1:])
            if (change := _crossing(a, b, workers)) is not None]


def _boundaries(a, b, workers, cache_bytes):
    # Match select_elementwise_backend, including its per-worker minimum.
    limits = {32}
    if workers > 1:
        limits.add(arithmetic_threshold(workers))
    # Treat cache capacities as conservative boundaries, not fitted latencies.
    # The two inputs and one output occupy 12 bytes per element. Also consider
    # a partition per worker if OpenMP is in use on either side.
    parallel = any("openmp" in (m["baseline"], m["candidate"]) for m in (a, b))
    for size in cache_bytes:
        limits.add(size // 12 + 1)
        if parallel:
            limits.add(size * workers // 12 + 1)
    return sorted(n for n in limits if a["n"] < n <= b["n"])


def _jump(a, b, backend):
    # A fixed overhead plus nonnegative linear work predicts a latency ratio
    # between 1 and hi/lo. Leave 50% headroom for noise and SIMD tails.
    for name in ("auto", backend):
        left, right = (m["costs"][name]["median_ns"] for m in (a, b))
        if left > right * 1.5 or right > left * 1.5 * b["n"] / a["n"]:
            return True
    return False


def next_probes(models, workers, budget, cache_bytes=()):
    """Prioritize crossings, discovery gate changes, jumps, then nearby lengths."""
    if budget <= 0:
        return []
    points = _ordered(models)
    proposals = []
    for a, b in zip(points, points[1:]):
        lo, hi = a["n"], b["n"]
        if hi - lo < 2:
            continue
        change = _crossing(a, b, workers)
        midpoint = (lo + hi) // 2
        if change:
            estimate = change["estimate"]
            center = midpoint if estimate is None else round(estimate)
            center = max(lo + 1, min(hi - 1, center))
            proposals.extend([(0, center), (4, center - 1), (4, center + 1),
                              (4, midpoint)])
        elif a["validate"] != b["validate"]:
            proposals.append((1, midpoint))
        else:
            costs = _costs(a, workers)
            if _jump(a, b, min(costs, key=costs.get)):
                proposals.append((2, midpoint))
        for boundary in _boundaries(a, b, workers, cache_bytes):
            proposals.extend([(3, boundary - 1), (3, boundary)])
    measured = {m["n"] for m in points}
    chosen = set()
    for _, n in sorted(proposals):
        if n not in measured:
            chosen.add(n)
            if len(chosen) == budget:
                break
    return sorted(chosen)


def _strict_winner(model, workers, backend):
    costs = _costs(model, workers)
    return (model["candidate"] == backend and backend in costs and
            all(costs[backend] < t for name, t in costs.items() if name != backend))


def propose(models, validation, workers, cache_bytes=()):
    """Coalesce consecutive accepted anchors per scope, never across a reject."""
    accepted = {(v["scope"], v["n"]): v["candidate"] for v in validation
                if v["reason"] == "accepted"}
    points = _ordered(models)
    spans = []
    for scope in ("api_out", "prepared_execute"):
        prev = None
        for m in points:
            n = m["n"]
            backend = accepted.get((scope, n))
            if backend is None:
                prev = None
                continue
            if (prev and spans[-1][3] == backend and n <= 2 * prev["n"] and
                    prev["baseline"] == m["baseline"] and
                    _strict_winner(prev, workers, backend) and _strict_winner(m, workers, backend) and
                    not _boundaries(prev, m, workers, cache_bytes) and
                    not _jump(prev, m, backend)):
                spans[-1] = (spans[-1][0], n, scope, backend)
            else:
                spans.append((n, n, scope, backend))
            prev = m
    return spans


def _anchors(interval, models):
    lo, hi, _, _ = interval
    if lo == hi:
        return [lo]
    return sorted({lo, hi} | {m["n"] for m in models if lo < m["n"] < hi})


def probes_for(interval, models=()):
    """Probe each nonempty gap, adding both quartiles for gaps >= 65536."""
    anchors = _anchors(interval, models)
    probes = []
    for left, right in zip(anchors, anchors[1:]):
        gap = right - left
        if gap > 1:
            fractions = (1, 2, 3) if gap >= 65536 else (2,)
            probes.extend(left + gap * i // 4 for i in fractions)
    return probes


def limit_records(records, models):
    """Reserve capacity for original anchors, then probes in table order."""
    excess = len(records) - MAX_RECORDS
    if excess <= 0:
        return records
    anchors = {m["n"] for m in models}
    promoted = [r for r in records if r[0] == r[1] and r[0] not in anchors]
    if len(promoted) < excess:
        raise ValueError("too many add profile anchors")
    dropped = set(promoted[-excess:])
    return [r for r in records if r not in dropped]


def split_failed(intervals, failed, models=(), checks=(), audit=None):
    """Retry failed spans as exact candidates, removing failed singletons."""
    failed = set(failed)
    if not failed:
        return intervals
    winners = None if audit is None else {
        (r["scope"], r["n"], r["selected"]) for r in audit if r["status"] == "accepted"}
    probes = {}
    for row in checks:
        lo, hi, scope, backend = row["lo"], row["hi"], row["scope"], row["candidate"]
        interval = (lo, hi, scope, backend)
        n = row["n"]
        if (interval in failed and lo < n < hi and row["reason"] == "accepted"
                and (winners is None or (scope, n, backend) in winners)):
            probes.setdefault(interval, set()).add(n)

    result = []
    for interval in intervals:
        lo, hi, scope, backend = interval
        if interval not in failed:
            result.append(interval)
        elif lo < hi:
            sizes = set(_anchors(interval, models))
            sizes.update(probes.get(interval, ()))
            result.extend((n, n, scope, backend) for n in sorted(sizes))
    return limit_records(result, models)


def cost_segments(final):
    """Piecewise linear objective cost within each approved record, for offline use.

    Use measured API times (including dispatch), even at interior probes.
    Never fit through a miss, combine scopes or extrapolate past an anchor.
    """
    samples = {}
    for row in final["rows"]:
        if row["status"] == "accepted":
            samples.setdefault(row["scope"], {})[row["n"]] = row
    segments = []
    positions = {scope: 0 for scope in samples}
    lengths = {s: sorted(points) for s, points in samples.items()}
    for lo, hi, scope, backend in final["intervals"]:
        points = lengths[scope]
        start = end = positions[scope]
        while end < len(points) and points[end] <= hi:
            end += 1
        anchors = points[start:end]
        positions[scope] = end
        if not anchors or anchors[0] != lo or anchors[-1] != hi:
            raise ValueError("missing audited interval endpoint")
        for left, right in zip(anchors, anchors[1:] or anchors):
            a, b = (samples[scope][n] for n in (left, right))
            if a["selected"] != backend or b["selected"] != backend:
                raise ValueError("backend changed within an interval")
            segment = dict(lo=left, hi=right, scope=scope, backend=backend)
            for key in ("plain_ns", "tuned_ns", "control_ns"):
                if a.get(key) is None or b.get(key) is None:
                    if key == "control_ns":
                        continue
                    raise ValueError("missing audited objective cost")
                slope = (b[key] - a[key]) / (right - left) if right > left else 0.0
                segment[key] = dict(at_lo=a[key], per_element=slope)
            segments.append(segment)
    return segments
