import unittest

from analysis.kv_shared_paper_hardware import actions
from analysis.kv_shared_papers import event, view


class PaperTransfer(unittest.TestCase):
    def test_prefix_control_and_anchor(self):
        p = dict(
            paper="p",
            questions=[("q1", [20, 21]), ("q2", [23, 24])],
            body=list(range(4000, 12200)),
        )
        for n in (4096, 8192):
            for setting, expect_match in (
                ("document-first", True),
                ("question-first", False),
            ):
                blocks = {}
                views = [view(p, i, n, setting, [50], [51]) for i in range(2)]
                events = [event(v, p, n, blocks) for v in views]
                self.assertEqual(
                    events[0].blocks[0] == events[1].blocks[0], expect_match
                )
                self.assertEqual(views[0]["unit"], views[1]["unit"])
                self.assertLessEqual(views[0]["start"] + n - 256, n - 32)

    def test_veto_uses_chosen_workers_net_benefit(self):
        def donor(m, h):
            return dict(metadata=m, history=h, carry=h, gate=h)

        # Worker 1's queue erases most of the metadata advantage.
        result = actions(4, 0, [None, donor(6, -0.5)], 3)
        self.assertEqual(
            (result["metadata"], result["veto"], result["metadata_margin"]), (3, 0, 0)
        )
        # Justified modest reuse should survive a history-specific veto.
        result = actions(4, 0, [None, donor(6, 5)], 3)
        self.assertEqual((result["veto"], result["metadata_margin"]), (3, 0))
        # A large projected advantage is outside the narrow veto region.
        self.assertEqual(actions(0, 0, [donor(12, -9), None], 3)["veto"], 1)
