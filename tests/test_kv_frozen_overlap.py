import unittest

try:
    from analysis.kv_frozen_overlap_inputs import targets
    from analysis.kv_frozen_overlap_report import capture, costs
except ImportError:
    targets = None


@unittest.skipIf(targets is None, "requires scientific Python environment")
class FrozenOverlapTest(unittest.TestCase):
    def test_unique_fresh_controls_and_full_replays(self):
        def prompt(start, q):
            return dict(tokens=list(range(start, start+40))+[90, 80, 70, 99, q], start=41, question=[44])
        ep = dict(target=prompt(100, 1), primes=[prompt(200, 2), prompt(300, 3)], length=2)
        variants = list(targets(ep))
        self.assertEqual(len({tuple(p["tokens"]) for _,p in variants}), 15)
        self.assertEqual(sum(c["owner"] is None for c,p in variants), 3)
        self.assertEqual(sum(c["replay"] for c,p in variants), 2)
        for c, p in variants:
            self.assertEqual(c["replay"], p in ep["primes"])
            if c["overlap"] == 20:
                self.assertEqual(p["tokens"][20:40], ep["primes"][c["owner"]]["tokens"][20:40])
                self.assertEqual(p["tokens"][:20], ep["target"]["tokens"][:20])

    def test_gap_and_fraction_are_different_quantities(self):
        a = costs([8, 12], {"metadata":1, "l1":0})
        b = costs([9, 9], {"metadata":0, "l1":1})
        self.assertEqual((a["gap"], a["saved"], a["l1_regret"]), (4, 4, 0))
        self.assertEqual(capture([a,b], "l1"), 1)
        self.assertEqual(capture([a,b], "metadata"), -1)
        self.assertIsNone(capture([b], "metadata"))
