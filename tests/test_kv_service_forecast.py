import unittest
import numpy as np
from analysis.kv_natural_high_forecast import score


class AlertMetricsTest(unittest.TestCase):
    def test_average_precision_groups_ties_before_evaluation(self):
        scores = np.array([.6, .6, .2, .1])
        label = np.array([True, False, True, False])
        a = score(scores, label, .5, .2)
        self.assertAlmostEqual(a['average_precision'], (.5 + 2/3) / 2)
        self.assertEqual(a['same_threshold']['tp'], 1)
        self.assertEqual(a['initial_top_five_pct']['fp'], 1)
        self.assertEqual(a, score(scores[[1,0,2,3]], label[[1,0,2,3]], .5, .2))

    def test_missing_positives_and_empty_alerts(self):
        a = score(np.array([.01, .03]), np.array([False, False]), .2, .02)
        self.assertIsNone(a['average_precision'])
        self.assertIsNone(a['same_threshold']['precision'])
        self.assertIsNone(a['same_threshold']['recall'])
        self.assertEqual(a['initial_top_five_pct']['fp'], 1)
