import unittest

import numpy as np
from analysis.kv_attention_ablation import choice, matched_threshold


class ThresholdTests(unittest.TestCase):
    def test_exact_and_tied_counts(self):
        # Strict exceeds can yield 0, 2 or 4; requesting 3 must yield 2.
        x = np.array([0., 0., 7., 7.])
        for wanted, actual in ((0, 0), (2, 2), (3, 2), (4, 4)):
            self.assertEqual(np.count_nonzero(x > matched_threshold(x, wanted)), actual)

    def test_metadata_gate_precedes_history(self):
        beta = np.r_[np.zeros(6), 1.]
        self.assertEqual(choice(np.zeros(6), [1., 0.], beta, False, 0), 0)
        self.assertEqual(choice(np.zeros(6), [1., 0.], beta, True, 0), 1)
        self.assertEqual(choice(np.zeros(6), [.5, .5], beta, True, 0), 0)
