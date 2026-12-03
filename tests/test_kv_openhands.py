import unittest
import numpy as np
from analysis.kv_openhands_inputs import build, tool_labels
from analysis.kv_openhands_replay import Sidecar, make_turns


class OpenHandsReplay(unittest.TestCase):
    def test_assistant_output_is_only_visible_on_completion(self):
        def message(role, text, **kw):
            return dict(role=role, content=text, **kw)

        past = message(
            "assistant",
            "",
            tool_calls=[
                dict(
                    id="x",
                    function=dict(
                        name="str_replace_editor", arguments='{"command":"view"}'
                    ),
                )
            ],
        )
        row = dict(
            tools=[],
            messages=[
                message("user", "read file"),
                past,
                message("tool", "source", tool_call_id="x"),
                message("assistant", "answer"),
            ],
        )

        def enc(text):
            return list(text.encode())

        a, ta, _ = build(row, enc)
        row["messages"][-1]["content"] = "different answer"
        b, tb, _ = build(row, enc)
        self.assertEqual(ta[-1][0], tb[-1][0])
        np.testing.assert_array_equal(a[: ta[-1][0]], b[: tb[-1][0]])
        self.assertNotEqual(ta[-1][1], tb[-1][1])
        self.assertEqual(tool_labels(row["messages"]), ["no-tool", "editor.view"])

    def test_past_must_finish_and_current_span_must_extend_beyond_prefix(self):
        a = Sidecar(2048)
        unit = ("issue", b"shared")
        for w in range(2):
            a.finish(a.inspect((unit, bytes([w]), 256), [64, 64], w, w, w), w)
        pending = [
            a.inspect((unit, bytes([2 + w]), 256), [64, 64], w, 2 + w, w)
            for w in range(2)
        ]
        a.inspect((unit, b"target", 256), [128, 64], 0, 4, 3)
        self.assertEqual(a.count["ready"], 0)
        for w, v in enumerate(pending):
            a.finish(v, w)
        a.inspect((unit, b"target", 256), [128, 64], 0, 5, 3)
        self.assertEqual(a.count["dual"], 1)
        a.inspect((unit, b"other", 256), [272, 64], 1, 6, 4)
        self.assertEqual(a.count["dual"], 1)
        self.assertEqual(a.count["prefix_partial"], 1)

    def test_tail_clipping_preserves_only_the_still_visible_regions(self):
        ids = np.arange(6400, dtype="<u4")
        m = dict(id="trace", system=20, turns=[[6200, 6300, 400, 6150]])
        f = make_turns("issue", m, ids, "append", {})[0]
        t = make_turns("issue", m, ids, "tail4k", {})[0]
        self.assertIsNotNone(f.units[2])
        self.assertIsNone(t.units[2])
        self.assertEqual(t.units[3][0], f.units[3][0])
        self.assertEqual(t.e.length, 4096)
