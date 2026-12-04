import unittest
from unittest.mock import patch

import numpy as np

from analysis.kv_local_mode_transfer import fit, predict, vectors
from analysis.kv_sibling_opportunities import least_requests


class ExternalPlacementAndFeedback(unittest.TestCase):
    def test_count_placement_uses_first_rank_on_tied_counts(self):
        # Both replicas still own one unfinished 140 ms request; replica 1 frees sooner.
        self.assertEqual(least_requests([220, 101], 100), 0)
        self.assertEqual(least_requests([241, 101], 100), 1)
        self.assertEqual(least_requests([100, 99], 100), 0)

    def test_only_the_informed_fit_sees_the_completed_failed_fraction(self):
        origin = dict(tokens=list(range(100)), start=25)
        previous = dict(tokens=list(range(120)), start=30)
        current = dict(tokens=list(range(140)), start=35)
        row = dict(prefix=16, length=140, previous=dict(prefix=16, tokens=120))

        def prior(failed):
            return dict(control=dict(passed=True), failed=failed)

        with patch(
            "analysis.kv_local_mode_transfer.reconstruct",
            return_value=(origin, previous, current),
        ):
            lo = vectors(row, prior(0))
            hi = vectors(row, prior(2048))
            missing = vectors(row, dict(control=dict(passed=False)))
        np.testing.assert_array_equal(lo["text"], hi["text"])
        np.testing.assert_array_equal(lo["feedback"][:-1], hi["text"])
        np.testing.assert_array_equal(hi["feedback"][:-1], hi["text"])
        self.assertEqual((lo["feedback"][-1], hi["feedback"][-1]), (0, 1))
        self.assertIsNone(missing["feedback"])

    def test_constant_training_column_preserves_mean_time_and_sign(self):
        model = fit([(np.array([0.0, 7.0]), -8.0), (np.array([2.0, 7.0]), 8.0)])
        self.assertLess(predict(model, [0.0, 7.0]), 0.0)
        self.assertGreater(predict(model, [2.0, 7.0]), 0.0)
        self.assertAlmostEqual(predict(model, [1.0, 7.0]), 0.0)


if __name__ == "__main__":
    unittest.main()
