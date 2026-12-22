# SPDX-License-Identifier: Apache-2.0
"""Deterministic range planning and rollback tests, with no benchmark process."""

import unittest
from unittest.mock import patch

import ranges


API = "api_out"
PLAN = "prepared_execute"


def point(n, simd=10, native=20, openmp=None, baseline="native", validate=True):
    values = {"simd": simd, "native": native}
    if openmp is not None:
        values["openmp"] = openmp
    candidate = min((b for b in values if b != baseline), key=values.get)
    values["auto"] = values[baseline]
    return dict(n=n, baseline=baseline, candidate=candidate, validate=validate,
                costs={b: dict(median_ns=t) for b, t in values.items()})


def accepted(models, *scopes):
    return [dict(n=m["n"], candidate=m["candidate"], scope=scope, reason="accepted")
            for m in models for scope in scopes]


class Crossovers(unittest.TestCase):
    def test_explicit_winners_and_interpolation(self):
        # AUTO and the best alternative are different from the explicit winner.
        a = point(100, 10, 100, 12, "simd", False)
        b = point(180, 20, 100, 14, "simd")
        self.assertEqual(ranges.find_crossovers([b, a], 4), [
            dict(left_n=100, right_n=180, left_backend="simd",
                 right_backend="openmp", estimate=120.0)])
        self.assertEqual(ranges.find_crossovers([a, b], 1), [])
        self.assertEqual(ranges.next_probes([a, b], 4, 1), [120])
        self.assertEqual(ranges.next_probes([b, a], 4, 0), [])
        sizes = ranges.next_probes([b, a], 4, 9)
        self.assertEqual(sizes, sorted(set(sizes)))
        self.assertTrue(all(100 < n < 180 for n in sizes))
        self.assertLessEqual(len(sizes), 9)

    def test_missing_or_ineligible_backend(self):
        for a in (point(3), point(3, openmp=1)):
            models = [a, point(7, openmp=1)]
            self.assertIsNone(ranges.find_crossovers(models, 4)[0]["estimate"])
            self.assertEqual(ranges.next_probes(models, 4, 1), [5])
        self.assertEqual(ranges.next_probes([point(3), point(4, openmp=1)], 4, 4), [])

    def test_discovery_gate_and_discontinuity(self):
        models = [point(10, validate=False), point(14), point(20, simd=2)]
        self.assertEqual(ranges.next_probes(models, 1, 2), [12, 17])
        self.assertEqual(ranges.next_probes([point(12), point(14)], 1, 4), [])
        self.assertEqual(ranges.next_probes([], 1, 1), [])


class Proposals(unittest.TestCase):
    def test_independent_scope_and_rejected_or_missing_anchor(self):
        models = [point(n) for n in (12, 16, 20, 24)]
        rows = accepted(models, API, PLAN)
        bad = rows[2]
        self.assertEqual(bad["n"], 16)
        bad["reason"] = "holdout"
        expected = [(12, 12, API, "simd"), (20, 24, API, "simd"),
                    (12, 24, PLAN, "simd")]
        self.assertEqual(ranges.propose(models[::-1], rows, 1), expected)
        rows.remove(bad)
        self.assertEqual(ranges.propose(models, rows, 1), expected)

    def test_all_gaps_probed_and_failure_retains_measured_points(self):
        models = [point(n) for n in (12, 13, 16, 19, 24)]
        spans = ranges.propose(models, accepted(models, API, PLAN), 1)
        self.assertEqual(spans, [(12, 24, API, "simd"), (12, 24, PLAN, "simd")])
        self.assertEqual(ranges.probes_for(spans[0], models), [14, 17, 21])
        self.assertEqual(ranges.split_failed(spans, {spans[1]}, models),
                         [spans[0]] + [(m["n"], m["n"], PLAN, "simd") for m in models])
        self.assertEqual(ranges.probes_for((12, 12, API, "simd")), [])
        self.assertEqual(ranges.probes_for((12, 13, API, "simd")), [])
        wide = ranges.probes_for((500000, 1000000, API, "native"))
        self.assertGreater(len(wide), 1)
        self.assertIn(750000, wide)
        self.assertTrue(all(500000 < p < 1000000 for p in wide))

    def test_promotions_are_exact_and_match_the_failed_record(self):
        models = [point(n) for n in (12, 16, 20, 24)]
        spans = ranges.propose(models, accepted(models, API, PLAN), 1)

        def check(n, scope=API, backend="simd", hi=24, reason="accepted"):
            return dict(n=n, lo=12, hi=hi, scope=scope, candidate=backend, reason=reason)

        probes = [check(14), check(18, PLAN), check(18, backend="native"),
                  check(18, hi=20), check(18, reason="control"), check(22)]
        result = ranges.split_failed(spans, {spans[0]}, models, probes)
        self.assertEqual(result, [(n, n, API, "simd") for n in (12, 14, 16, 20, 22, 24)]
                         + [spans[1]])
        # Previously promoted points may consume space needed by original
        # anchors when another range is split in the next audit.
        with patch.object(ranges, "MAX_RECORDS", 9):
            self.assertEqual(ranges.split_failed(result, {spans[1]}, models, probes),
                             [(n, n, API, "simd") for n in (12, 14, 16, 20, 24)]
                             + [(n, n, PLAN, "simd") for n in (12, 16, 20, 24)])

    def test_boundaries_and_missing_winner_never_interpolate(self):
        # Keep measured decisions even when discovery alone cannot justify a span.
        for workers, models in (
                (1, [point(8), point(20)]),
                (1, [point(30), point(34)]),
                (4, [point(49150), point(49153)]),
                (8, [point(65532), point(65542)]),
                (1, [point(10), point(20, simd=2)]),
                (1, [point(10), point(12, native=100)]),
                (1, [point(10), point(12, native=9)]),
                (1, [point(10), point(12, native=10)]),
                (4, [point(12, openmp=1), point(16, openmp=1, baseline="simd")])):
            with self.subTest(models=models):
                actual = ranges.propose(models, accepted(models, API), workers)
                self.assertEqual(actual, [(m["n"], m["n"], API, m["candidate"])
                                          for m in models])

    def test_openmp_probes_follow_team_size(self):
        for workers, n in ((2, 49152), (6, 49152), (7, 57344), (8, 65536)):
            models = [point(n - 2), point(n + 2)]
            self.assertEqual(ranges.next_probes(models, workers, 2), [n - 1, n])
            self.assertEqual(ranges.next_probes(models, 1, 2), [])

    def test_known_working_set_boundary(self):
        sizes = ranges.cache_sizes({"caches": [
            dict(type="Instruction", size=32768), dict(type="Data", size=49152),
            dict(type="Unified", size=1048576), dict(type="Data", size=49152)]})
        self.assertEqual(sizes, [49152, 1048576])
        self.assertEqual(ranges.cache_sizes({}), [])
        for count in (4096, 16384):
            models = [point(n, 20, 40, 8, "simd") for n in (count - 32, count + 32)]
            rows = accepted(models, API)
            self.assertEqual(len(ranges.propose(models, rows, 4)), 1)
            self.assertEqual(len(ranges.propose(models, rows, 4, cache_bytes=sizes)), 2)
            self.assertTrue(ranges.next_probes(models, 4, 1, cache_bytes=sizes))


if __name__ == "__main__":
    unittest.main()
