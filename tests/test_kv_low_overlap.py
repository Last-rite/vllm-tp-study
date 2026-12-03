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


class OpportunityReportTests(unittest.TestCase):
    def test_missing_history_and_missing_timings_do_not_contribute_a_zero(self):
        from analysis.kv_low_overlap_report import summarize

        counts = {"eligible": 10, "low": 5, "certified": 4}
        unknown = summarize([{"changed": None}], 100, counts, {})
        self.assertIsNone(unknown["gate_over_history_us_per_all_arrivals"])
        self.assertEqual(unknown["unknown"], 1)
        row = dict(
            id="request",
            changed=True,
            target="z",
            tag="segment",
            ordinal=6,
            repo="test",
            gap=1.0,
            actions={"history": 1, "metadata": 2, "gate": 2, "fresh": 2},
            ds=[{"origin": "o"}, None],
        )
        unpriced = summarize([row], 100, counts, {})
        self.assertIsNone(unpriced["gate_over_history_us_per_all_arrivals"])
        self.assertEqual(unpriced["worker_changes"], 1)
        unchanged = summarize([{"changed": False}], 100, counts, {})
        self.assertEqual(unchanged["gate_over_history_us_per_all_arrivals"], 0.0)

    def test_paired_differences_include_both_wait_and_service(self):
        from analysis.kv_low_overlap_report import summarize
        from analysis.kv_overnight_screen import fingerprint

        counts = {"eligible": 10, "low": 5, "certified": 4}
        row = dict(
            id="request",
            changed=True,
            target="z",
            tag="segment",
            ordinal=6,
            repo="test",
            gap=3.0,
            size=1032,
            actions={"history": 2, "metadata": 1, "gate": 1, "fresh": 0},
            ds=[{"origin": "o"}, None],
        )
        backend = dict(
            N=4096,
            n=1000,
            timing={"dense": [120] * 8, "anchor": [110] * 8},
            failed={"anchor": 250},
            quality={"anchor": {"same_top": True}},
        )
        s = summarize([row], 100, counts, {fingerprint("o", "z"): backend})
        self.assertEqual(
            s["changed_stratum_priced_sum_ms"],
            {"history": 13.0, "fresh": 10.0, "metadata": 0.0},
        )
        self.assertEqual(s["gate_over_history_us_per_all_arrivals"], 130.0)


class GapDiagnosticTests(unittest.TestCase):
    def test_idle_donor_and_equal_waits_do_not_help_an_unprofitable_route(self):
        from analysis.kv_low_overlap_gaps import examine
        from analysis.kv_trust_choices import choices

        d = dict(hist=-1, meta=-12, trust=False)
        r = dict(
            id="i",
            load=70,
            repo="x",
            target="z",
            ordinal=1,
            tag="s",
            ds=[d, None],
            gap=-45.0,
        )
        r["actions"] = choices(r["ds"], r["gap"], 1)
        a = examine(r)
        self.assertFalse(a["any_open_interval_change"])
        self.assertFalse(a["either_predicts_benefit"])

    def test_nonempty_interval_can_matter_even_when_current_gap_gives_agreement(self):
        from analysis.kv_low_overlap_gaps import examine
        from analysis.kv_trust_choices import choices

        d = dict(hist=10, meta=4, trust=False)
        r = dict(
            id="i",
            load=70,
            repo="x",
            target="z",
            ordinal=1,
            tag="s",
            ds=[None, d],
            gap=18.0,
        )
        r["actions"] = choices(r["ds"], r["gap"], 1)
        a = examine(r)
        self.assertTrue(a["any_worker_interval"])
        self.assertEqual(a["worker_breakpoints_ms"], [10, 4])
        self.assertEqual(a["distance_from_gap_to_worker_interval_ms"], 8)
