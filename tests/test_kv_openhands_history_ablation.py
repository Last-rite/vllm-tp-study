import unittest

import numpy as np

from analysis.kv_openhands_history_ablation import inputs, matched_choice, summarize


class HistoryAblation(unittest.TestCase):
    def test_prior_text_and_geometry_are_excluded_from_origin_features(self):
        origin = dict(tokens=list(range(100)), start=24)
        target = dict(tokens=list(range(120)), start=34)
        other = dict(tokens=[250] * 145, start=50)
        first = inputs(16, origin, target, target, 0.25)
        changed = inputs(16, origin, other, target, 0.25)
        np.testing.assert_array_equal(first["origin"], changed["origin"])
        self.assertFalse(np.array_equal(first["previous"], changed["previous"]))
        flipped = inputs(16, origin, target, target, 0.75)
        np.testing.assert_array_equal(first["previous"], flipped["previous"])
        self.assertFalse(np.array_equal(first["feedback"], flipped["feedback"]))

    def test_lexical_tie_rule_respects_wait_and_fresh(self):
        self.assertEqual(matched_choice(2, 0, [3, 5], [0.1, 0.9]), 3)
        self.assertEqual(matched_choice(2, 0, [3.1, 5], [0.1, 0.9]), 1)
        self.assertEqual(matched_choice(2, 1, [0, 2], [0.1, 0.9]), 0)
        self.assertEqual(matched_choice(0, 1, [3, 3], [0.5, 0.5]), 3)

    def test_unpriced_switch_withholds_full_mean(self):
        rows = [
            dict(issue="known", saved_ms=1.5, kind="donor_switch"),
            dict(issue="missing", saved_ms=None, kind="fresh_to_verify"),
        ]
        result = summarize(rows)
        self.assertEqual(result["missing"], ["missing"])
        self.assertIsNone(result["all_issue_saving_ms"])
        self.assertEqual(result["missing_mean_needed_to_break_even_ms"], -1.5)
