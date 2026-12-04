import unittest
import numpy as np
from analysis.kv_crossover_screen import splice, natural_rank, construction
from analysis.kv_crossover_outcomes import cost_panel
from analysis.kv_overnight_screen import fingerprint


class CrossoverTests(unittest.TestCase):
    def test_splicing_preserves_first_block_tool_position_and_bytes(self):
        a = dict(tokens=list(range(2048)) + [30, 31, 33], start=2048, unit="u")
        b = dict(tokens=list(range(4096, 6144)) + [30, 31, 33], start=2048, unit="u")
        result = splice(a, b)
        self.assertEqual(result["tokens"][:1024], a["tokens"][:1024])
        self.assertEqual(result["tokens"][1024:2048], b["tokens"][1024:2048])
        self.assertEqual(result["tokens"][2048:], a["tokens"][2048:])
        self.assertEqual(result["start"], 2048)
        self.assertEqual(a["tokens"][1024], 1024)

    def test_selection_prioritizes_predicted_opposite_signs(self):
        def row(x, y):
            return dict(id=str(x), ds=[{"meta": x}, {"meta": y}])

        self.assertLess(natural_rank(row(1, -1)), natural_rank(row(3, 2)))
        self.assertLess(natural_rank(row(4, -1)), natural_rank(row(1, -1)))

    def test_paired_opposite_donor_signs_can_be_outweighed_by_wait(self):
        r = dict(target="f", ordinal=0, ds=[{"origin": "a"}, {"origin": "b"}])
        bank = {
            fingerprint(o, "f"): dict(
                timing={
                    "dense": list(np.repeat(100.0, 8)),
                    "anchor": list(np.repeat(t, 8)),
                },
                n=10,
                failed={"anchor": 4},
                quality={"anchor": {"same_top": True}},
            )
            for o, t in [("a", 96.0), ("b", 105.0)]
        }
        a = {"metadata": 2, "history": 2, "fresh": 2}
        obs = cost_panel(r, bank, a, -8.0)
        self.assertTrue(obs["consistent_crossover"])
        self.assertEqual(obs["savings_ms"]["best_over_fresh"], 0.0)
        self.assertEqual(
            cost_panel(r, bank, a, 0.0)["savings_ms"]["best_over_fresh"], 4.0
        )

    def test_control_requires_four_chronological_distinct_first_blocks(self):
        views = {
            str(i): dict(start=1200, tokens=[i] * 1200 + [1] * 1500, unit="u")
            for i in range(4)
        }
        t = [(i, str(i)) for i in range(4)]
        s = construction("s", "r", "u", t, views)
        self.assertEqual(s["base"], ["0", "1", "2", "3"])
        views["3"]["tokens"][:16] = views["1"]["tokens"][:16]
        self.assertIsNone(construction("s", "r", "u", t, views))

    def test_slurm_receipts_follow_the_experiment_manifest(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from analysis import kv_low_overlap_screen as runner

        with TemporaryDirectory() as d:
            seal = Path(d) / "probe.json"
            seal.write_text('{"rows":[{}]}')
            with (
                patch.object(runner, "submit") as submit,
                patch.object(runner, "collect") as collect,
            ):
                runner.collect_or_submit("example", seal, "result.json", "submit")
                runner.collect_or_submit("example", seal, "result.json", "collect")
            self.assertEqual(submit.call_args.kwargs["publication"], seal.parent)
            self.assertEqual(collect.call_args.kwargs["publication"], seal.parent)
