import unittest

from analysis.kv_context_overlap import DOSES, intervene


class Overlap(unittest.TestCase):
    def test_the_only_modified_positions_are_in_the_assigned_span(self):
        def prompt(offset, question_token):
            return dict(tokens=list(range(offset, offset+40))+[9, 11, 12, question_token], start=41, question=[43])
        base = prompt(100, 81)
        ep = dict(target=base, length=2, primes=[prompt(200, 82), prompt(300, 83)])
        for owner, previous in enumerate(ep["primes"]):
            for k in DOSES:
                for side in ("near", "far"):
                    result, head, tail = intervene(ep, owner, side, k)
                    positions = range(40-k, 40) if side == "near" else range(k)
                    expected = base["tokens"].copy()
                    for i in positions:
                        expected[i] = previous["tokens"][i]
                    self.assertEqual(result, dict(tokens=expected, start=41, question=[43]))
                    self.assertEqual(tail if side == "near" else head, k)
        self.assertEqual(base, prompt(100, 81))

    def test_incidental_boundary_match_is_counted(self):
        base = dict(tokens=list(range(40))+[0, 42], start=41, question=[])
        previous = dict(base, tokens=[99]*19+[19]+[99]*20+[0,42])
        ep = dict(target=base, length=1, primes=[previous, previous])
        _, head, tail = intervene(ep, 0, "near", 20)
        self.assertEqual((head, tail), (0, 21))


class TraceOverlap(unittest.TestCase):
    def test_suffix_stops_at_first_different_passage(self):
        from analysis.kv_context_overlap_trace import matching_tokens
        self.assertEqual(matching_tokens([1, 2, 3], [4, 2, 3], {2:7, 3:5}), 12)

    def test_equal_timestamps_and_denominator(self):
        from analysis.kv_context_overlap_trace import length_counts
        def event(t, passage_ids):
            return {"timestamp":t, "hash_ids":{"passages_ids":passage_ids}}
        events = [event(1,[1,2]),event(1,[1,2]),event(2,[1,2]),event(3,[])]
        got = length_counts(events,{1:25,2:22})
        self.assertEqual({k:got[k] for k in ("seen","10","20","30","40","arrivals")},
                         {"seen":1, "10":1, "20":1,"30":0,"40":0,"arrivals":4})

    def test_context_is_recorded_on_worker_hit_after_admission(self):
        from analysis.kv_context_overlap_trace import replica_length_counts
        def stream(times):
            return [{"timestamp": t, "hash_ids":{"passages_ids":[1,2]}} for t in times]
        lengths = {1:40, 2:30}
        # Two admissions, two first local hits, then an opportunity on both replicas.
        counts = replica_length_counts(stream([1,2,3,4,5]), lengths, 70)
        self.assertEqual(counts["both_observed"], 1)
        self.assertEqual(counts["both_at_least_40"], 1)
        self.assertEqual(counts["either_at_least_40_equal_hits"], 1)
        # Last two arrivals see the same state when they share a timestamp.
        self.assertEqual(replica_length_counts(stream([1,2,3,4,4]), lengths, 70), {})
