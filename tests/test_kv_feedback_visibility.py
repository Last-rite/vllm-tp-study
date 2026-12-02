import unittest
from analysis.kv_feedback_lag import LaggedState


class FeedbackVisibilityTests(unittest.TestCase):
    def test_needs_specified_number_of_later_arrivals(self):
        state = LaggedState(16384, "round_robin", 2, "history_only")
        entry = ["initial", None, 2, "abc"]
        state.origins[0][13] = entry
        state.ordinal = 10
        state.publish_observation(0, 13, entry, ("target", "session"))
        state.release(12)
        self.assertIsNone(entry[1])
        state.release(13)
        self.assertEqual(entry[1], ("target", "session"))

    def test_feedback_for_evicted_old_generation_cannot_update_readmission(self):
        state = LaggedState(16384, "round_robin", 2, "history_only")
        old = ["initial", None, 2, "abc"]
        fresh = old.copy()
        state.origins[0][13] = old
        state.ordinal = 10
        state.publish_observation(0, 13, old, ("target", "session"))
        state.origins[0][13] = fresh
        state.release(30)
        self.assertIsNone(fresh[1])
        self.assertEqual(state.progress['generation_expired'], 1)
