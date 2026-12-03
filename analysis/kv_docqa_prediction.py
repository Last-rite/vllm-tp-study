"""Evaluate the incremental prediction value of feedback across unseen guides and later turns."""

from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_docqa_inputs import PUB, WORK, SIZES
from analysis.kv_cache_residency import read
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows, fingerprint
from analysis.kv_openhands_history_ablation import inputs


def ridge(train_x, y, test_x):
    center = np.mean(train_x, axis=0)
    scale = np.std(train_x, axis=0)
    scale[scale < 1e-8] = 1
    x = (train_x - center) / scale
    mu = y.mean()
    beta = np.linalg.solve(x.T @ x + 10 * np.eye(x.shape[1]), x.T @ (y - mu))
    return np.clip(mu + (test_x - center) / scale @ beta, 0, 1)


def main():
    frame = read(PUB / "frame.json")["rows"]
    ids = private_rows(WORK / "tokens.json.gz")
    pairs = read(PUB / "history-eval.json")["rows"]
    bound = sum(r["source"] == "Doc2Dial" for r in frame)
    result = {}
    for n in SIZES:
        data = []
        for ob in pairs:
            if ob["n"] != n:
                continue
            i = ob["i"]
            r = frame[i]
            w = r["placement"]
            o, p = r["sizes"][str(n)]["workers"][w]
            assert o < p < i and r["source"] == "Doc2Dial"
            orig = dict(tokens=ids[o][: frame[o]["start"] + n], start=frame[o]["start"])
            last = dict(tokens=ids[p], start=frame[p]["start"])
            z = dict(tokens=ids[i], start=r["start"])
            x = inputs(n, orig, last, z, ob["carry"])["previous"]
            assert np.array_equal(x, inputs(n, orig, last, z, 0.0)["previous"])
            x = np.r_[
                x,
                r["pre"][w],
                r["length"] - r["pre"][w],
                frame[p]["pre"][w],
                frame[p]["length"] - frame[p]["pre"][w],
            ]
            data.append(
                (
                    i,
                    r["doc"],
                    int(fingerprint("docqa-ridge-guide-v1", r["doc"])[:8], 16) % 5,
                    min(4, 5 * i // bound),
                    x,
                    ob["carry"],
                    ob["truth"],
                )
            )
        out = []
        for window in range(1, 5):
            for fold in range(5):
                tr = [r for r in data if r[2] != fold and r[3] < window]
                te = [r for r in data if r[2] == fold and r[3] == window]
                if len(tr) < 30 or not te:
                    continue
                assert max(v[0] for v in tr) < min(v[0] for v in te)
                assert not {v[1] for v in tr} & {v[1] for v in te}
                preds = []
                for hist in [False, True]:

                    def matrix(rows):
                        return np.stack(
                            [np.r_[r[4], r[5]] if hist else r[4] for r in rows]
                        )

                    preds.append(
                        ridge(matrix(tr), np.array([r[6] for r in tr]), matrix(te))
                    )
                for r, a, b in zip(te, *preds, strict=True):
                    out.append(
                        dict(
                            i=r[0],
                            doc=r[1],
                            truth=r[6],
                            text=float(a),
                            feedback=float(b),
                            carry=r[5],
                        )
                    )
        assert len({r["i"] for r in out}) == len(out)
        bydoc = defaultdict(list)
        for r in out:
            bydoc[r["doc"]].append(
                abs(r["truth"] - r["text"]) - abs(r["truth"] - r["feedback"])
            )
        g = np.array([(len(v), sum(v)) for v in bydoc.values()])
        if len(g):
            idx = np.random.default_rng(1907).integers(len(g), size=(5000, len(g)))
            ci = np.quantile(g[idx, 1].sum(1) / g[idx, 0].sum(1), [0.025, 0.975])
            result[n] = dict(
                test_pairs=len(out),
                guides=len(bydoc),
                mae_fraction={
                    k: mean(abs(r["truth"] - r[k]) for r in out)
                    for k in ["text", "feedback", "carry"]
                },
                guide_bootstrap_ci_saved_fraction=ci.tolist(),
                predictions=out,
            )
        else:
            result[n] = dict(test_pairs=0)
    keep(PUB / "prediction.json", result)


if __name__ == "__main__":
    main()
