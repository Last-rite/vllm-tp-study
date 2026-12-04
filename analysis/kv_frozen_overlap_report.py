"""Estimate paired worker gaps and savings on the frozen overlap crossover."""
from collections import defaultdict

import numpy as np

from analysis.kv_context_overlap import write
from analysis.kv_frozen_overlap import OUT, digest, load, read_scores, setup, verify_seal
from analysis.kv_history_report import paired


def costs(active, chosen):
    a, b = active
    oracle, random = min(a, b), (a+b)/2
    meta, l1 = (active[chosen[arm]] for arm in ("metadata", "l1"))
    return dict(oracle=oracle, random=random, gap=abs(a-b), metadata=meta, l1=l1,
                metadata_regret=meta-oracle, l1_regret=l1-oracle, saved=meta-l1)


def capture(families, arm):
    """Ratio of pooled savings to pooled opportunity with equal article weights."""
    num = sum(r["random"]-r[arm] for r in families)
    den = sum(r["random"]-r["oracle"] for r in families)
    return num/den if den else None


def capture_interval(families, arm):
    """Resample paired article contributions before forming each pooled ratio."""
    savings = np.array([r["random"] - r[arm] for r in families])
    opportunity = np.array([r["random"] - r["oracle"] for r in families])
    sample = np.random.default_rng(20261202).integers(len(families), size=(10000, len(families)))
    den = opportunity[sample].sum(axis=1)
    supported = den > 0
    ratios = savings[sample].sum(axis=1)[supported] / den[supported]
    return dict(family_bootstrap_95=np.percentile(ratios, [2.5, 97.5]).tolist() if ratios.size else None,
                defined_resamples=int(ratios.size))


def report():
    eps, fit = setup()
    verify_seal()
    binding = digest(OUT/"seal.json")
    locked = load("choices.json")
    by_family = defaultdict(list)
    for row in locked:
        by_family[row["family"]].append(row)
    assert set(by_family) == {ep["family"] for ep in eps}
    observed, cells = [], defaultdict(dict)
    for ep in eps:
        rows = by_family[ep["family"]]
        keys = {r["token_id"] for r in rows}
        assert len(keys) == len(rows) == 15
        scores = read_scores(OUT/"observations"/(ep["request"]+".npz"), binding, keys, ep["length"])
        groups = defaultdict(list)
        for row in rows:
            s = scores[row["token_id"]]
            active = (row["tokens"] - (s <= fit["tau"]).sum(axis=1)).tolist()
            observed.append(dict(**row, active=active))
            groups[(row["overlap"], row["relation"])].append(costs(active, row["chosen"]))
        expected = {(0, "new"): 1, (0, "repeat"): 2}
        expected.update({(k, rel): 2 for k in (20, 40) for rel in ("new", "same", "opposite")})
        assert {key:len(v) for key,v in groups.items()} == expected
        for (k, rel), measures in groups.items():
            cells[f"{k}_{rel}"][ep["family"]] = {m:float(np.mean([r[m] for r in measures])) for m in measures[0]}
    summaries = {}
    for name, families in cells.items():
        vals = list(families.values())
        summaries[name] = dict(estimates={m:paired([r[m] for r in vals]) for m in vals[0]},
                               fraction_captured={a:capture(vals, a) for a in ("metadata", "l1")},
                               fraction_intervals={a:capture_interval(vals, a) for a in ("metadata", "l1")},
                               families=families)
    contrasts = {}
    for rel in ("new", "opposite", "same"):
        fresh = cells["0_new" if rel == "new" else "0_repeat"]
        for k in (20, 40):
            cond = cells[f"{k}_{rel}"]
            contrasts[f"{k}_{rel}_minus_fresh"] = {m:paired([v[m]-fresh[f][m] for f,v in cond.items()])
                                                   for m in ("gap", "saved", "metadata_regret", "l1_regret")}
    return dict(cells=summaries, contrasts=contrasts, measurements=observed)


if __name__ == "__main__":
    write(OUT/"report.json", report())
    print("Frozen-overlap report complete.", flush=True)
