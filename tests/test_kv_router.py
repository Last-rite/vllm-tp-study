from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from analysis.kv_router_eval import (
    aligned_replica, demo_episode, fixture_report, linear_cost, read_request, replay,
)
from harness.kv_router import (
    Completion, FrozenLogit, History, Measurement, Prior, route,
)


FIXTURES = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIXTURES / name).read_text())


def arrival(request_id, at, *, split="fixture", generation="A-01"):
    d = demo_episode()
    d["request"].update(id=request_id, arrival_ms=at, split=split)
    d["workers"]["A"]["generation"] = generation
    return d


def completion(request_id, at, *, worker="A", score=0.1):
    d = demo_episode()["workers"][worker]
    start = d["spans"][0]["source_start"]
    return {"type": "completion", "request_id": request_id, "split": "fixture",
            "worker": worker, "generation": d["generation"], "ready_ms": at,
            "rows": [{"target": i+1, "source": start+i, "s": score, "e": 0.1}
                     for i in range(8)]}


class FixtureContract(unittest.TestCase):
    def setUp(self):
        self.fixture = load("kv_handoff.json")

    def test_canonical_predictions(self):
        record = fixture_report("decision", self.fixture)
        expected = self.fixture["expected"]
        self.assertEqual(record["selected_worker"], expected["selected_worker"])
        self.assertEqual(record["selected_generation"], expected["selected_generation"])
        for w in ("A", "B"):
            for key in ("estimated_active_rows", "estimated_ttft_ms"):
                self.assertAlmostEqual(record["workers"][w][key], expected[w][key], delta=1e-12)

    def test_can_route_with_all_outcomes_and_answers_removed(self):
        public = {k: self.fixture[k] for k in ("request", "pre_dispatch", "timing_stub")}
        self.assertEqual(fixture_report("decision", public), fixture_report("decision", self.fixture))

    def test_poison_both_outcomes_and_answer_key(self):
        before = fixture_report("decision", self.fixture)
        self.fixture["expected"] = {"selected_worker": "B"}
        sealed = self.fixture["sealed_offline_outcomes"]
        sealed["A"]["fresh_score"] = [1000] * 6
        sealed["B"]["fresh_score"] = [0] * 6
        after = fixture_report("decision", self.fixture)
        self.assertEqual(after, before)
        workers = fixture_report("executor", self.fixture)["workers"]
        self.assertEqual(workers["B"]["active_upper_rows"], [2, 7])
        self.assertEqual(workers["A"]["active_upper_rows"], list(range(8)))

    def test_executor_positions_and_causal_keys(self):
        report = fixture_report("executor", self.fixture)
        for w in ("A", "B"):
            self.assertEqual(report["workers"][w]["active_upper_rows"],
                             self.fixture["expected"][w]["actual_active_upper_rows"])
        self.assertEqual(report["workers"]["A"]["causal_keys"], self.fixture["expected"]["causal_keys_for_A"])
        self.assertEqual(report["live_feedback_generations"], ["A-03"])

    def test_verifier_alignment_and_inclusive_gate(self):
        workers = fixture_report("verifier", self.fixture)["workers"]
        self.assertEqual([r["pass_bit"] for r in workers["A"]["rows"]], [1]*6)
        self.assertEqual([r["pass_bit"] for r in workers["B"]["rows"]], [1, 0, 1, 1, 0, 1])
        self.assertEqual(workers["A"]["rows"][3], {"target": 4, "source": 7, "s": 1.0, "pass_bit": 1})
        for w in ("A", "B"):
            self.assertEqual([r["source"] for r in workers[w]["rows"]], self.fixture["pre_dispatch"][w]["source_rows"])

    def test_queue_can_select_b_and_only_b_can_publish(self):
        self.fixture["pre_dispatch"]["A"]["wait_ms"] = 1
        self.assertEqual(fixture_report("decision", self.fixture)["selected_worker"], "B")
        self.assertEqual(fixture_report("verifier", self.fixture)["live_feedback_generations"], ["B-09"])

    def test_injections_reject_nonfixture_and_late_priors(self):
        self.fixture["pre_dispatch"]["A"]["last_observation_ready_ms"] = 4
        with self.assertRaisesRegex(ValueError, "earlier"):
            fixture_report("decision", self.fixture)
        self.fixture["request"]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "synthetic"):
            fixture_report("decision", self.fixture)


class ReplayBoundary(unittest.TestCase):
    def setUp(self):
        self.config = load("kv_demo_config.json")

    def run_rows(self, *records):
        return list(replay(records, self.config))

    def test_empty_history_and_tie_break(self):
        d = arrival("starter", 0)
        d["workers"] = dict(reversed(d["workers"].items()))
        pred, = self.run_rows(d)
        self.assertEqual(pred["selected_worker"], "A")
        for w in pred["workers"].values():
            self.assertEqual(w["history_rows"], 0)
            self.assertEqual(w["estimated_active_rows"], 6)

    def test_wrong_future_would_flip_route_only_after_ready(self):
        def run(score):
            return self.run_rows(arrival("prime", 1), completion("prime", 8, score=score),
                                 arrival("early", 6), arrival("same-time", 8), arrival("later", 9))
        good, poisoned = run(0.1), run(100.)
        self.assertEqual(good[:3], poisoned[:3])
        self.assertEqual(good[2]["workers"]["A"]["history_rows"], 0)
        self.assertEqual(good[-1]["workers"]["A"]["history_rows"], 8)
        self.assertEqual(good[-1]["workers"]["B"]["history_rows"], 0)
        self.assertEqual(good[-1]["selected_worker"], "A")
        self.assertEqual(poisoned[-1]["selected_worker"], "B")

    def test_unselected_feedback_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dispatched request and donor"):
            self.run_rows(arrival("x", 3), completion("x", 4, worker="B"))

    def test_split_generation_residency_isolation(self):
        d = self.run_rows(arrival("x", 1), completion("x", 2),
                          arrival("replaced", 3, generation="A-02"),
                          arrival("evicted", 4, generation=None), arrival("held-out", 5, split="test"))
        for pred in d[1:]:
            self.assertEqual(pred["workers"]["A"]["history_rows"], 0)
        self.assertEqual(d[2]["workers"]["A"]["estimated_active_rows"], 10)

    def test_same_text_at_a_different_source_is_cold(self):
        d = arrival("different-source", 4)
        worker = d["workers"]["A"]
        worker["source_token_ids"] += list(range(20, 28))
        worker["spans"][0]["source_start"] = 9
        pred = self.run_rows(arrival("x", 1), completion("x", 2), d)[-1]
        self.assertEqual(pred["workers"]["A"]["history_rows"], 0)

    def test_latest_completed_source_row_even_if_registered_out_of_order(self):
        d = self.run_rows(arrival("first", 1), arrival("second", 2),
                          completion("first", 8, score=100), completion("second", 4, score=0.1),
                          arrival("between", 6), arrival("after", 9))
        self.assertEqual([p["selected_worker"] for p in d[-2:]], ["A", "B"])

    def test_rejects_delayed_input_that_would_omit_available_history(self):
        with self.assertRaisesRegex(ValueError, "late input"):
            self.run_rows(arrival("first", 1), arrival("second", 3), completion("first", 2))

    def test_duplicates_and_partial_feedback(self):
        d = arrival("x", 1)
        e = completion("x", 2)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.run_rows(d, d)
        with self.assertRaisesRegex(ValueError, "pending"):
            self.run_rows(d, e, e)
        e["rows"].pop()
        with self.assertRaisesRegex(ValueError, "alignment"):
            self.run_rows(d, e)

    def test_rejects_mismatched_donor_tokens(self):
        d = arrival("x", 4)
        d["workers"]["A"]["source_token_ids"][1] += 1
        with self.assertRaisesRegex(ValueError, "unequal token"):
            self.run_rows(d)

    def test_no_matches_prefix_clipped_before_anchor_and_final_row(self):
        d = arrival("x", 4)
        d["request"]["mandatory_fresh"] = [4, 9]
        d["workers"]["A"].update(exact_prefix_len=7, prefix_block_size=2)
        d["workers"]["B"]["spans"] = []
        a, b = self.run_rows(d)[0]["workers"].values()
        self.assertEqual((a["exact_prefix_len"], a["eligible_count"], a["estimated_active_rows"]), (4, 4, 4))
        self.assertEqual(b["estimated_active_rows"], 10)

    def test_full_prefix_blocks_only(self):
        d = arrival("x", 4)
        d["request"]["anchor_positions"] = [5]
        d["workers"]["A"].update(exact_prefix_len=9, prefix_block_size=4)
        a = self.run_rows(d)[0]["workers"]["A"]
        self.assertEqual(a["exact_prefix_len"], 4)
        self.assertEqual([r["target"] for r in a["predicted_rows"]], [4, 6, 7, 8])

    def test_real_replay_ignores_oracle_and_injected_fields(self):
        d = arrival("x", 1)
        clean = self.run_rows(d)
        d["sealed_offline_outcomes"] = {"A": {"fresh_score": [100]*8}}
        d["workers"]["B"]["injected_pass_probability"] = [1]*8
        d["request"]["answer"] = "route to B"
        self.assertEqual(self.run_rows(d), clean)

    def test_unaligned_failed_or_successful_feedback_is_never_partial(self):
        d = arrival("x", 4)
        req = read_request(d["request"])
        a = aligned_replica("A", d["workers"]["A"], req)
        decision = route(req, (a,), probability=lambda *args: .5, service_ms=linear_cost(self.config["timing_stub"]))
        measurements = tuple(Measurement(r.target, r.source, 2, .1) for r in a.matches)
        event = Completion(req.id, req.split, "A", a.generation, 5, measurements)
        history = History()
        invalid = replace(measurements[-1], mse=-1)
        with self.assertRaisesRegex(ValueError, "MSE"):
            history.record_selected(decision, replace(event, rows=measurements[:-1] + (invalid,)))
        later = replace(req, id="next", arrival_ms=6)
        self.assertTrue(all(m.prior is None for m in history.snapshot(later, a).matches))
        history.record_selected(decision, event)
        self.assertTrue(all(m.prior.row.score == 2 for m in history.snapshot(later, a).matches))
        self.assertTrue(all(m.prior is None for m in history.snapshot(replace(req, arrival_ms=6), a).matches))

    def test_explicit_frozen_logit_and_missing_question(self):
        d = arrival("next", 4)
        request = read_request(d["request"])
        replica = aligned_replica("A", d["workers"]["A"], request)
        row = replica.matches[0]
        prior = Prior("earlier", request.split, "A", replica.generation, 2,
                      Measurement(0, row.source, .5, .1), frozenset({100}))
        row = replace(row, prior=prior)
        model = FrozenLogit({}, {"u": 1, "r": 1, "ur": 1, "previous_m": 1,
                                 "missing_question": 2}, 1, .1)
        z = 1 + 2 * math.log(2) - .5
        self.assertAlmostEqual(model(request, "A", row), 1/(1+math.exp(-z)))
        z = math.log(2) - .5 + 2
        self.assertAlmostEqual(model(replace(request, question=None), "A", row), 1/(1+math.exp(-z)))
        self.assertEqual(model(request, "A", replace(row, prior=None)), .5)
        future = replace(prior, ready_ms=5)
        with self.assertRaisesRegex(ValueError, "pre-dispatch"):
            route(request, (replace(replica, matches=(replace(row, prior=future),)),),
                  probability=model, service_ms=linear_cost(self.config["timing_stub"]))


if __name__ == "__main__":
    unittest.main()
