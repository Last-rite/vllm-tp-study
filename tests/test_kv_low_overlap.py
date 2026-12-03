import unittest
import numpy as np
from analysis.kv_low_overlap_screen import observed_clock
from analysis.kv_low_overlap_decisions import differing_range, distance


class LowOverlapTests(unittest.TestCase):
    def test_matched_clocks_preserve_bursts_and_hit_offered_load(self):
        weights = np.array([0.25, 1.75, 0.75, 1.25])
        clocks = {q: observed_clock(weights, q) for q in (35, 70, 90)}
        for q, c in clocks.items():
            self.assertAlmostEqual(140 / (2 * np.diff(c).mean()), q / 100)
            np.testing.assert_allclose(c * q, clocks[70] * 70)

    def test_integer_reversal_bound_is_inclusive_in_both_directions(self):
        for n in (5, 17):
            for k in range(n + 1):
                self.assertEqual(differing_range(n, lambda v: v >= k), [k, n])
                self.assertEqual(differing_range(n, lambda v: v <= k), [0, k])
            self.assertIsNone(differing_range(n, lambda v: False))
            self.assertEqual(differing_range(n, lambda v: True), [0, n])

    def test_distance_to_reversal(self):
        self.assertEqual(
            [distance(x, [2, 4]) for x in (0, 2, 3, 4, 6)], [2, 0, 0, 0, 2]
        )
