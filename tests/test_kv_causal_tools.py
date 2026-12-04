import unittest

from analysis.kv_causal_tools import view_at


class PromptBoundary(unittest.TestCase):
    def test_dispatch_excludes_future_action(self):
        encode = lambda role, text: [ord(c) for c in text]
        history = [{"role":"meta","text":"skip"},{"role":"ai","text":"x"*1300},
                   {"role":"user","text":"y"*48}]
        first = view_at(history + [{"role":"ai","text":"first action"}], 2, encode)
        second = view_at(history + [{"role":"ai","text":"a different future"}], 2, encode)
        self.assertEqual(first, second)
        self.assertEqual(len(first["tokens"]), 1024)
        self.assertEqual(first["start"], 976)
        self.assertEqual(first["tokens"][first["start"]:], [ord("y")]*48)
        self.assertEqual(len(first["tokens"][first["start"]:-32]), 16)
