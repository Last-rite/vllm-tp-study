import itertools
import unittest
from analysis.kv_joint_finish import GRID, choose, options
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_cache_residency import Event


from analysis.kv_joint_finish_breakpoints import breakpoint, cost_difference
import numpy as np


class JointRoutingTests(unittest.TestCase):
    def test_wait_can_reverse_donor_choice_and_fresh_is_available(self):
        self.assertEqual(choose(0, [2, 5], 0), 3)
        self.assertEqual(choose(4, [2, 5], 0), 1)
        self.assertEqual(choose(-20, [2, -3], 1), 2)
        self.assertEqual(choose(0, [0, 0], 1), 2)

    def test_mirroring_preserves_policy_action(self):
        for gap, vs in itertools.product(GRID, ([None, 4], [-3, 5], [1, 1])):
            for parity in (0, 1):
                a = choose(gap, vs, parity)
                self.assertEqual(choose(-gap, vs[::-1], 1 - parity), a ^ 2)

    def test_corners_certify_the_only_action(self):
        for gap in GRID:
            for ranges in (
                ((-9, 3), (2, 18)),
                ((-11, -1), (-12, 1)),
                ((4, 9), (11, 14)),
            ):
                outer = {choose(gap, x, 0) for x in itertools.product(*ranges)}
                for a, b in itertools.product(
                    *(range(lo, hi + 1) for lo, hi in ranges)
                ):
                    self.assertIn(choose(gap, [a, b], 0), outer)

    def test_snapshot_ignores_wrong_generation_and_future_feedback(self):
        e = Event(
            "repo", "test", 128, (1, 2, 3, 4, 5, 6, 7, 8), "now", "tool", 40, True
        )
        c = Cluster(PRIMARY)
        for i, w in enumerate(c.workers):
            w.origins.cache["tool"] = ["origin" + str(i), None, 40]
            w.generation["tool"] = 2
            w.previous["tool"] = (2 if i else 1, "last" + str(i), 14.0, 1, True)
        ds, *_ = options(c, e, 3, 20.0)
        self.assertIsNone(ds[0])
        self.assertEqual(ds[1]["origin"], "origin1")
        with self.assertRaises(AssertionError):
            options(c, e, 3, 12.0)

    def test_measured_comparison_includes_queue_delay_and_uses_positive_savings(self):
        gains = [None, np.full(8, 12.0)]
        self.assertEqual(breakpoint([None, 12.0]), 12.0)
        self.assertTrue(np.allclose(cost_difference(0, 3, 4.0, gains), 8.0))
        self.assertTrue(np.allclose(cost_difference(3, 0, 4.0, gains), -8.0))
        self.assertTrue(np.allclose(cost_difference(1, 1, 5.0, [None, None]), 0.0))
        self.assertIsNone(cost_difference(0, 1, 0.0, [None, None]))

    def test_breakpoint_predicts_worker_for_both_signs(self):
        for left, right in [(4, 12), (5, -8), (-2, -3)]:
            threshold = breakpoint([left, right])
            self.assertEqual(choose(threshold - 0.001, [left, right], 0) // 2, 1)
            self.assertEqual(choose(threshold + 0.001, [left, right], 0) // 2, 0)
