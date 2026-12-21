# SPDX-License-Identifier: Apache-2.0
"""Deterministic checks for state extraction and matched add controls."""

import unittest

import state_cost as sc


class States(unittest.TestCase):
    def test_backend_specific_group_prediction(self):
        data = dict(discovery=520, first=180, steady=30, prepare=15)
        omp = sc.predict_burst("openmp", 8, **data)
        self.assertEqual((omp["prediction_source"], omp["predicted_ns"], omp["linear_ns"]),
                         ("openmp_group", 535, 405))
        for backend in ("native", "simd"):
            serial = sc.predict_burst(backend, 8, **data)
            self.assertEqual((serial["prediction_source"], serial["predicted_ns"],
                              serial["exact_group_ns"]), ("first_plus_steady", 405, 535))
        data.update(steady=None, prepare=0)
        self.assertEqual(sc.predict_burst("simd", 1, **data)["predicted_ns"], 180)
        self.assertIsNone(sc.predict_burst("simd", 8, **data)["predicted_ns"])
        data["first"] = None
        self.assertEqual(sc.predict_burst("openmp", 8, **data)["predicted_ns"], 520)
        data["prepare"] = None
        self.assertIsNone(sc.predict_burst("openmp", 8, **data)["predicted_ns"])

    def test_invalid_group_calibration(self):
        data = dict(backend="openmp", calls=2, discovery=40, first=30, steady=10, prepare=4)
        for invalid in (dict(backend="auto"), dict(calls=0), dict(calls=True),
                        dict(discovery=0), dict(first=-1), dict(steady=float("nan")),
                        dict(prepare=-1), dict(prepare=False), dict(prepare=float("inf")),
                        dict(discovery=1e308, prepare=1e308)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                sc.predict_burst(**{**data, **invalid})

    def test_batch_and_probe_times_are_distinct(self):
        counters = dict(first_call_ns=450, idle_call_ns=200, nested_call_ns=90,
                        nested_hit=0, nested_backend=2)
        reports = [dict(counters, run_type="iteration") for _ in range(7)]
        reports.append(dict(run_type="aggregate", first_call_ns=0))
        self.assertEqual(sc.read_probes(reports, 1000, True), counters)
        self.assertEqual(sc.costs([40, 30, 25, 16, 12, 10, 14], counters),
                         dict(initial=40, full=16, steady=13, first_call=450,
                              idle=200, nested=90))
        serial = dict(first_call_ns=45, idle_call_ns=25)
        self.assertEqual(sc.read_probes([serial] * 7, 1, False), serial)
        self.assertEqual(sc.read_probes([{}] * 7, 0, False), {})

    def test_invalid_probes(self):
        good = dict(first_call_ns=45, idle_call_ns=50, nested_call_ns=30,
                    nested_hit=0, nested_backend=1)
        for key, value in (("nested_hit", 1), ("nested_backend", 3), ("idle_call_ns", 0),
                           ("first_call_ns", float("nan")), ("nested_call_ns", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sc.read_probes([{**good, key: value}] * 7, 1, True)
        for rows, delay, nested in (([good] * 7, 0, False), ([good] * 7, 1, False),
                                    ([good] * 6, 1, True), ([{}] * 7, 1, False),
                                    ([good] * 6 + [dict(good, idle_call_ns=1)], 1, True)):
            with self.assertRaises(ValueError):
                sc.read_probes(rows, delay, nested)

    def test_one_burst_and_one_preparation_per_process(self):
        direct = dict(run_type="iteration", iterations=1, burst_ns=500)
        plan = dict(direct, burst_prepare_ns=35)
        for r, prep, expected in ((direct, False, 500), (plan, True, 535)):
            counters = sc.read_burst([r] * 7, prep)
            self.assertEqual(sc.costs([1] * 7, counters), {"burst": expected})
            with self.assertRaises(ValueError):
                sc.read_probes([r] * 7, 0, False)
            with self.assertRaises(ValueError):
                sc.read_burst([r] * 7, not prep)
        for invalid in (dict(plan, iterations=2), dict(plan, burst_ns=0),
                        dict(plan, burst_prepare_ns=float("nan")),
                        dict(plan, burst_ns=501), dict(plan, first_call_ns=12)):
            with self.assertRaises(ValueError):
                sc.read_burst([plan] * 6 + [invalid], True)
        with self.assertRaises(ValueError):
            sc.read_burst([direct] * 6, False)

    def test_invalid_costs_and_missing_states(self):
        for data in ([1] * 6, [1] * 6 + [None], [float("inf")] * 7, [True] * 7):
            with self.assertRaises(ValueError):
                sc.costs(data, {})
        samples = [dict(steady=1.0)] * 5
        for candidate in (samples[:-1], [dict(steady=0)] * 5, [dict(initial=3)] * 5):
            with self.assertRaises(ValueError):
                sc.assess(samples, candidate, None, "steady")
        with self.assertRaises(ValueError):
            sc.assess(samples, samples, None, "idle")

    def test_zero_is_allowed_only_for_auxiliary_times(self):
        self.assertEqual(sc.costs([0] * 7, dict(burst_ns=8, burst_prepare_ns=2)), {"burst": 10})
        for counters in ({}, dict(burst_ns=0, burst_prepare_ns=2),
                         dict(burst_ns=8, burst_prepare_ns=0)):
            with self.assertRaises(ValueError):
                sc.costs([0] + [1] * 6, counters)
        for t in (-1, None, float("inf"), float("nan"), False):
            with self.assertRaises(ValueError):
                sc.costs([t] + [1] * 6, dict(burst_ns=8))

    def test_matched_controls_decide_each_state_independently(self):
        plain = [dict(initial=100, steady=100, nested=100)] * 5
        candidate = [dict(initial=85, steady=60, nested=50)] * 5
        control = [dict(initial=80, steady=80, nested=80)] * 5
        report = sc.assess(plain, candidate, control, "steady")
        self.assertTrue(report["steady"]["passed"])
        self.assertEqual(report["steady"]["gate_ratios"], [0.75] * 5)
        self.assertFalse(report["initial"]["passed"])
        self.assertFalse(report["nested"]["passed"])
        solo = sc.assess(plain, candidate, None, "initial")["initial"]
        self.assertTrue(solo["passed"])
        self.assertEqual(solo["control_ratios"], [])
        self.assertIsNone(solo["control_ns"])

    def test_switching_reference_can_fail_even_if_each_alone_passes(self):
        plain = [dict(steady=t) for t in (84, 84, 100, 100, 100)]
        control = [dict(steady=t) for t in (100, 100, 84, 84, 100)]
        record = sc.assess(plain, [dict(steady=80)] * 5, control, "steady")["steady"]
        self.assertTrue(sc.accept(record["ratios"]))
        self.assertTrue(sc.accept(record["control_ratios"]))
        self.assertFalse(record["passed"])
        self.assertEqual(record["gate_ratios"], [80 / 84] * 4 + [0.8])


if __name__ == "__main__":
    unittest.main()
