"""Apply the four previously frozen policies using only already completed feedback."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_docqa_inputs import PUB, WORK, SIZES
from analysis.kv_docqa_run import make
from analysis.kv_scale_frame import PILOT
from analysis.kv_cache_residency import read, digest
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_shared_paper_hardware import actions
from analysis.kv_trust_inputs import GATE, similarity
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import fingerprint, private_rows

ARMS = ("A_star", "A_plus", "B", "C")


def prepare():
    frame = read(PUB / "frame.json")
    rows = frame["rows"]
    upstream = read(PUB / "upstream.json")
    assert upstream["frame"] == digest(PUB / "frame.json")
    assert digest(PUB / "past-raw.json") == read(PUB / "past-cost.json")["raw"]
    measured = {}
    for c in read(PUB / "past-raw.json")["cards"]:
        for r in c["rows"]:
            k = r["i"], r["n"]
            assert k not in measured and 0 <= r["failed"] <= k[1]
            measured[k] = r
    # Reveal each observation only after that dispatch has been sealed.
    completed = {}
    base = read(PILOT / "decisions.json")
    assert base["fits"] == digest(LOCK) and frame["tokens"] == digest(
        WORK / "tokens.json.gz"
    )
    models = read(LOCK)["models"]
    threshold = read(GATE)["threshold"]
    ids = private_rows(WORK / "tokens.json.gz")
    sums = Counter()
    seen = Counter()
    signal = []
    result = []
    for r, nt in zip(rows, upstream["workers"], strict=True):
        i = r["i"]
        pre = r["pre"]
        assert pre[nt] == max(pre)
        z = dict(tokens=ids[i], start=r["start"])
        gap = float(
            np.dot(
                base["ordinary_beta"],
                np.subtract(
                    ordinary_features(len(ids[i]), pre[1]),
                    ordinary_features(len(ids[i]), pre[0]),
                ),
            )
        )
        for n in SIZES:
            wi = r["sizes"][str(n)]["workers"]
            ds = []
            sims = []
            w = r["placement"]
            for j, (o, prev) in enumerate(wi):
                if o is None:
                    ds.append(None)
                    sims.append(0.0)
                    continue
                assert o < i
                lo = rows[o]["start"]
                orig = dict(start=lo, tokens=ids[o][: lo + n])
                assert orig["tokens"][lo:] == ids[i][r["start"] : r["start"] + n]
                hist = None
                if prev is not None:
                    assert (
                        o < prev < i
                        and (prev, n) in completed
                        and rows[prev]["placement"] == j
                    )
                    assert rows[prev]["sizes"][str(n)]["workers"][j][0] == o
                    last = dict(
                        tokens=ids[prev],
                        start=rows[prev]["start"],
                        prefix=rows[prev]["pre"][j],
                    )
                    hist = completed[prev, n]
                else:
                    last = dict(**orig, prefix=0)
                failed = (
                    hist["failed"] / n if hist and hist.get("control", True) else None
                )
                x = inputs(n, orig, last, z, failed or 0.0)["previous"]
                feat = np.r_[
                    x,
                    pre[j],
                    len(ids[i]) - pre[j],
                    last["prefix"],
                    len(last["tokens"]) - last["prefix"],
                ]
                text = predict(models["text"], feat)
                h = (
                    predict(models["feedback"], np.r_[feat, failed])
                    if failed is not None
                    else text
                )
                assert np.isfinite([text, h]).all()
                ds.append(
                    dict(
                        metadata=text,
                        history=h,
                        gate=text,
                        carry=text,
                        past=1 - failed if failed is not None else 0.0,
                        similarity=similarity(last, z) if failed is not None else -1.0,
                    )
                )
                sims.append(similarity(orig, z))
            a = ranking(
                actions(gap, nt, ds, base["margin_ms"]), ds, sims, gap, threshold
            )
            selected = ds[nt]
            choices = dict(
                A_star=2 * nt + int(selected is not None),
                A_plus=2 * nt + int(selected is not None and selected["metadata"] > 0),
                B=a["context_only"],
                C=a["selective_history"],
            )
            grp = "".join(
                str(int(choices[x] != choices[y])) for x, y in zip(ARMS, ARMS[1:])
            )
            nets = [
                v["metadata"] - max(g, 0.0) if v else None
                for v, g in zip(ds, [-gap, gap])
            ]
            net = nets[choices["B"] // 2] if choices["B"] % 2 else None
            tied = (
                all(v is not None and v > 0 for v in nets)
                and abs(nets[0] - nets[1]) <= 1e-9
            )
            result.append(
                dict(
                    i=i,
                    n=n,
                    choices=choices,
                    group=grp,
                    source=r["source"],
                    marginal=net is not None and 0 < net <= base["margin_ms"],
                    positive_tie=tied,
                )
            )
            # No own or future measurement was available to dispatch above.
            if wi[w][0] is not None:
                ob = measured[i, n]
                assert ob["w"] == w
                completed[i, n] = ob
                k = r["source"], n
                if ob.get("control", True):
                    real = ob["failed"] / n
                    prev = wi[w][1]
                    if prev is not None and completed[prev, n].get("control", True):
                        pred = completed[prev, n]["failed"] / n
                        assert seen[k] > 0
                        signal.append(
                            dict(
                                i=i,
                                n=n,
                                source=k[0],
                                truth=real,
                                carry=pred,
                                mean=sums[k] / seen[k],
                                cross_session=r["session"] != rows[prev]["session"],
                            )
                        )
                    sums[k] += real
                    seen[k] += 1
    assert set(completed) == set(measured)
    keep(
        PUB / "decisions.json",
        dict(
            past=digest(PUB / "past-raw.json"),
            upstream=digest(PUB / "upstream.json"),
            model=digest(LOCK),
            rows=result,
        ),
    )
    keep(PUB / "history-eval.json", dict(rows=signal))
    strata = defaultdict(list)
    for r in result:
        strata[r["source"], r["n"], r["group"]].append(r)
    panel = []
    counts = {}
    for (src, n, g), pool in sorted(strata.items()):
        selected = sorted(
            pool, key=lambda r: fingerprint("docqa-panel-v1", src, n, r["i"])
        )[: 96 if g != "000" else 80]
        counts[f"{src}/{n}/{g}"] = [len(pool), len(selected)]
        for s in selected:
            r = rows[s["i"]]
            panel.append(
                dict(
                    **s,
                    pre=r["pre"],
                    orig=[o for o, _ in r["sizes"][str(n)]["workers"]],
                )
            )
    panel.sort(key=lambda r: fingerprint("docqa-timing-order-v1", r["i"], r["n"]))
    keep(
        PUB / "panel.json",
        dict(decisions=digest(PUB / "decisions.json"), strata=counts, tasks=panel),
    )
    print(counts, "GPU tasks", len(panel), flush=True)
    make("service", panel, PUB / "panel.json")


if __name__ == "__main__":
    prepare()
