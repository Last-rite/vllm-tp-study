import unittest
import numpy as np

from analysis.kv_cache_residency import Event
from analysis.kv_recurrence_replay import Cluster, PRIMARY, mixture, order_and_clock


def event(label, unit="unit", length=256):
    return Event(
        "repo",
        "test",
        length,
        tuple((label, j) for j in range(length // 16)),
        label,
        unit,
        128,
        True,
    )


class RecurrenceTests(unittest.TestCase):
    def test_sees_only_completed_origin_and_previous(self):
        cluster = Cluster(PRIMARY)
        cluster.dispatch(event("a"), 0, 0)
        self.assertFalse(cluster.dispatch(event("b"), 1, 100)["resident"])
        self.assertTrue(cluster.dispatch(event("c"), 2, 150)["bootstrap"])
        # Worker zero is verifying C. Dispatch can only see its completion at 290 ms.
        cluster.publish(289)
        self.assertFalse(cluster.workers[0].previous)
        result = cluster.dispatch(event("d"), 4, 290)
        self.assertEqual(result["prior"], ("a", "c", 290, 2))

    def test_generation_and_worker_must_match(self):
        cluster = Cluster(PRIMARY)
        cluster.dispatch(event("a"), 0, 0)
        cluster.dispatch(event("b"), 2, 150)
        w = cluster.workers[0]
        del w.origins.cache["unit"]
        w.origins.used = 0
        w.origins.admit(event("a"))
        w.generation["unit"] = 7
        cluster.publish(290)
        self.assertFalse(w.previous)
        self.assertFalse(cluster.workers[1].previous)

    def test_ordinary_exact_prefix_precedes_selective_verification(self):
        c = Cluster(PRIMARY)
        c.dispatch(event("a"), 0, 0)
        old = event("a")
        exact = Event(
            "repo", "test", 256, old.blocks[:-1] + (("b", 15),), "b", "unit", 128, True
        )
        v = c.dispatch(exact, 1, 200)
        self.assertEqual(v["prefix"], 240)
        self.assertFalse(v["bootstrap"])
        self.assertIsNone(v["prior"])

    def test_cold_control_has_no_history_after_repetition(self):
        c = Cluster(PRIMARY, record_history=False)
        for i, h in enumerate("abcde"):
            v = c.dispatch(event(h), i, 200 * i)
            self.assertFalse(v["bootstrap"])
            self.assertIsNone(v["prior"])

    def test_rates_are_nested_with_matched_clock_and_fixed_slot_count(self):
        tracks = [dict(ids=[f"{i}/{j}" for j in range(8)], unit=i) for i in range(3)]
        order, ts = order_and_clock(tracks, 2, 123)
        self.assertEqual(order, order_and_clock(tracks, 2, 123)[0])
        self.assertTrue(np.array_equal(ts, order_and_clock(tracks, 2, 123)[1]))
        self.assertAlmostEqual(np.diff(ts).mean(), 100)
        prev = set()
        for rate in (0, 10, 25, 50, 75, 100):
            v = mixture(tracks, 123, rate)
            changed = {k for k, a in v.items() if a == "changed"}
            self.assertEqual(len(v), 18)
            self.assertEqual(len(changed), int(18 * rate / 100 + 0.5))
            self.assertTrue(prev <= changed)
            prev = changed
