# SPDX-License-Identifier: Apache-2.0
"""Deterministic checks for whole-expression gap proposals and pruning."""

import unittest

import expression_ranges as gaps
from expression_cost import AUTO

TEAM = ("fused", "openmp", 4)
SERIAL = ("fused", "simd", 1)


def anchor(choice=TEAM, score=50, baseline=100):
    return [(choice, score, baseline)]


class ExpressionRanges(unittest.TestCase):
    def test_adjacent_winners_by_tree_in_stable_score_order(self):
        # The materialized lowering wins exact ties, as in tune_expression.
        direct = ("direct", "openmp", 4)
        both = anchor(direct, 60) + anchor()
        tied = anchor(direct) + anchor()
        records = {(76801, 1032): both, (56, 1028): tied, (56, 1024): tied,
                   (76801, 1024): both, (56, 1032): both, (56, 1033): both,
                   (56, 1035): both}
        self.assertEqual(gaps.propose(records, 4), [
            (56, 1025, 1027, direct, (1026,)),
            (56, 1034, 1034, TEAM, (1034,)),
            (76801, 1025, 1031, TEAM, (1025, 1028, 1031))])

    def test_no_interpolation_through_misses_or_different_choices(self):
        for middle in ([], anchor(("prepared", "openmp", 4)),
                       anchor(("fused", "openmp", 2)), anchor(SERIAL)):
            with self.subTest(middle=middle):
                records = {(56, 1024): anchor(), (56, 1060): middle,
                           (56, 1200): anchor()}
                self.assertFalse(gaps.propose(records, 4))

    def test_short_lengths_width_and_auto_transitions(self):
        for cap, low, high in [(4, 1023, 1025), (4, 1024, 2049),
                               (4, 49150, 49152), (8, 65535, 65541)]:
            with self.subTest(cap=cap, low=low, high=high):
                self.assertFalse(gaps.propose({(56, low): anchor(), (56, high): anchor()}, cap))
        # The AUTO transition depends on the *cap*, not the chosen team.
        records = {(56, n): anchor() for n in (49150, 49152)}
        self.assertTrue(gaps.propose(records, 8))
        records = {(56, n): anchor(SERIAL) for n in (49150, 49152)}
        self.assertTrue(gaps.propose(records, 1))

    def test_mixed_trees_respect_both_auto_transitions(self):
        for cap, sine, arithmetic in ((2, 4096, 49152), (8, 8192, 65536)):
            def crosses(key, boundary):
                return {(key, n): anchor(SERIAL) for n in (boundary - 1, boundary + 1)}

            for key in (13441, 631169):
                self.assertFalse(gaps.propose(crosses(key, sine), cap))
                self.assertFalse(gaps.propose(crosses(key, arithmetic), cap))
                self.assertTrue(gaps.propose(crosses(key, sine), 1))
            for key in (56, 76801, 6359041):
                self.assertTrue(gaps.propose(crosses(key, sine), cap))
                self.assertFalse(gaps.propose(crosses(key, arithmetic), cap))

    def test_excessive_change_in_either_score_or_baseline(self):
        for score, baseline in ((30, 100), (90, 100), (50, 60), (50, 200)):
            records = {(52, 1024): anchor(), (52, 1036): anchor(TEAM, score, baseline)}
            self.assertFalse(gaps.propose(records, 4))
        # Linear growth with length is not a discontinuity.
        records = {(52, 1024): anchor(), (52, 2048): anchor(TEAM, 100, 200)}
        self.assertTrue(gaps.propose(records, 4))

    def test_all_probes_must_pass_paired_validation(self):
        plans = gaps.propose({(key, n): anchor() for key in (56, 228)
                              for n in (65536, 131072)}, 8)
        self.assertEqual(len(plans), 2)
        self.assertEqual(plans[0][-1], (65537, 81920, 98304, 114688, 131071))
        samples = {(key, n): {AUTO: [100] * 5, choice: [60] * 5}
                   for key, _, _, choice, probes in plans for n in probes}
        self.assertEqual(gaps.validate(plans, samples, .03), plans)
        self.assertFalse(gaps.validate(plans, samples, .5))
        # Median speedup alone masks a regression in a single seed.
        for n in plans[0][-1]:
            samples[56, n][TEAM][0] = 111
            self.assertEqual(gaps.validate(plans, samples, .03), plans[1:])
            samples[56, n][TEAM][0] = 60
        del samples[56, 98304][TEAM]
        with self.assertRaises(KeyError):
            gaps.validate(plans, samples, .03)

    def test_prune_shared_anchor_both_sides_without_affecting_another_tree(self):
        plans = gaps.propose({(key, n): anchor() for key in (56, 228)
                              for n in (1024, 1032, 1040)}, 4)
        self.assertEqual(len(plans), 4)
        self.assertEqual(gaps.audit_prune(plans, [(56, 1032)]), plans[2:])
        self.assertEqual(gaps.audit_prune(plans, [(56, 1028)]), plans[1:])
        self.assertEqual(gaps.audit_prune(plans, [(56, 1024), (56, 1040)]), plans[2:])
        self.assertEqual(gaps.audit_prune(plans, [(52, 1032)]), plans)

    def test_prepared_must_win_again_against_direct(self):
        prepared = ("prepared", "simd", 1)
        direct = ("direct", "simd", 1)
        plans = gaps.propose({(56, n): anchor(prepared) for n in (1024, 1026)}, 1)
        self.assertEqual(gaps.controls(prepared), [AUTO, prepared, direct])
        costs = {AUTO: [100] * 5, direct: [61] * 5, prepared: [60] * 5}
        self.assertFalse(gaps.validate(plans, {(56, 1025): costs}, .03))
        costs[direct] = [80] * 5
        self.assertEqual(gaps.validate(plans, {(56, 1025): costs}, .03), plans)

    def test_empty_or_truncated_probe_list_cannot_authorize_a_gap(self):
        for probes in ((), (1028,), (1024, 1028, 1032)):
            with self.assertRaises(ValueError):
                gaps.validate([(56, 1025, 1031, TEAM, probes)], {}, .03)


if __name__ == "__main__":
    unittest.main()
