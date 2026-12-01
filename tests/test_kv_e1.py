"""CPU E1 contracts with tiny synthetic arrays; no checkpoint or network."""
import json
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from analysis.kv_e1_oracle import evaluate, freeze
except ImportError:
    np = None


def episode(i, split):
    p = {"tokens": [i, 1, 2, 3, 4, 9], "start": 1, "question": [5]}
    return {"family": f"family{i}", "request": str(i), "split": split, "length": 4,
            "donors": [dict(p, question=[]) for _ in range(2)], "primes": [p,p], "target": p}


@unittest.skipIf(np is None, "E1 fitting requires numpy and scikit-learn")
class OracleBoundary(unittest.TestCase):
    def test_seal_and_counterfactuals(self):
        episodes = [episode(i,s) for i,s in enumerate(("train","train","validation","test"))]
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            path = out / "episodes.jsonl"
            path.write_text("".join(json.dumps(ep)+"\n" for ep in episodes))
            scores = np.ones((2,4,3))
            scores[1,:,0] = 3.
            for ep in episodes:
                data = {"prior": scores}
                if ep["split"] == "train":
                    data["outcome"] = scores
                np.savez(out / (ep["request"] + ".prepare.npz"), **data)
            freeze(path, episodes, out)
            pred = (out / "predictions.jsonl").read_bytes()
            for ep in episodes[2:]:
                np.savez(out / (ep["request"] + ".reveal.npz"), outcome=scores)
            first = evaluate(path, episodes, out)["test"]
            self.assertEqual(first["paired"][0]["active_A_B"], [2,6])
            np.savez(out / "3.reveal.npz", outcome=scores[::-1])
            second = evaluate(path, episodes, out)["test"]
            self.assertEqual(second["paired"][0]["active_A_B"], [6,2])
            self.assertEqual(first["paired"][0]["choice"], second["paired"][0]["choice"])
            self.assertEqual((out / "predictions.jsonl").read_bytes(), pred)
            with self.assertRaisesRegex(ValueError,"already revealed"):
                freeze(path, episodes, out)
            (out / "predictions.jsonl").write_bytes(pred+b" ")
            with self.assertRaisesRegex(ValueError,"changed inputs"):
                evaluate(path, episodes, out)
