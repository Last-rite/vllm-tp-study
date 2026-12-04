import unittest
from analysis.kv_trust_inputs import similarity
from analysis.kv_trust_choices import choices
from analysis.kv_trust_results import identical_rules


class ContextTrustTests(unittest.TestCase):
    @staticmethod
    def view(prefix, tool):
        return {"tokens": prefix + tool, "start": len(prefix)}

    def test_ignore_identical_tool_and_remote_prefix(self):
        x = self.view(list(range(600)), [1] * 300)
        y = self.view([999] * 88 + list(range(88, 600)), [200] * 600)
        self.assertEqual(similarity(x, y), 1.0)
        y = self.view(list(range(900, 1500)), [1] * 300)
        self.assertEqual(similarity(x, y), 0.0)
        self.assertEqual(similarity(self.view([1, 2], []), self.view([1, 2], [])), 0.0)

    def test_uses_order_in_preceding_tokens(self):
        self.assertEqual(
            similarity(self.view([1, 2, 3, 4], []), self.view([4, 3, 2, 1], [])), 0.0
        )

    def test_unknown_historical_count_is_not_an_action(self):
        d = dict(meta=3.0, extremes=[-8.0, 9.0], prior="p", trust=False)
        v = choices([d, None], 0.0, 0)
        self.assertIsNone(v["history"])
        self.assertEqual(v["gate"], v["metadata"])
        self.assertFalse(identical_rules([d, None], "gate", "history"))
        d["trust"] = True
        self.assertTrue(identical_rules([d, None], "gate", "history"))

    def test_mixed_gate_can_select_a_third_action(self):
        a = dict(meta=3.0, hist=-1.0, extremes=[-3.0, 6.0], trust=True)
        b = dict(meta=-3.0, hist=5.0, extremes=[-4.0, 6.0], trust=False)
        v = choices([a, b], 0.0, 0)
        self.assertEqual(v, dict(metadata=1, history=3, gate=0, fresh=0))
