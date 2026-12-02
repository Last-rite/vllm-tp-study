"""Matched pre-dispatch policies using historical verifier scores and drift."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import (
    DATA, OUT as BASE, SPLITS, difference, digest, inputs, ridge, staged_rows, verify_raw,
)

OUT = Path("results/kv/verifier_margin")
META = list(range(6))
COLUMNS = {
    "metadata": META, "l1": META+[6], "failed": META+[7], "margin": META+[8],
    "margin_l1": META+[8,6], "margin_mse": META+[8,9],
}


def score_history(scores, tau):
    """Return the failed fraction and the mean historical distance from threshold."""
    return np.array([(scores > tau).mean(), np.clip(scores/tau-1, -1, 20).mean()])


def design(ep, priors, tau, scales):
    request = ep["request"]
    meta_l1 = difference(ep, priors["mean_abs_drift"], scales["l1"])
    extra = []
    for w in (0, 1):
        key = (request, w)
        failed, margin = score_history(priors["s"][key], tau)
        mse = np.log1p(priors["e"][key]/scales["mse"]).mean()
        extra.append(np.array([failed, margin, mse]))
    return np.r_[meta_l1, extra[0]-extra[1]]


def freeze(repo, name):
    paths, eps = inputs(repo, name)
    parent = BASE/(name+"-lock.json")
    base = json.loads(parent.read_text())
    assert base["inputs"] == {p.name:digest(p) for p in paths}
    train = [e for e in eps if e["split"] == "train"]
    priors = {key:staged_rows(paths[1], eps, "prime", SPLITS, prime_field=key)
              for key in ("s", "mean_abs_drift", "e")}
    tau = base["fit"]["tau"]
    train_mse = np.concatenate([priors["e"][e["request"],w] for e in train for w in (0,1)])
    scales = {"l1":base["fit"]["scale"], "mse":float(np.median(train_mse[train_mse > 0]))}
    target = staged_rows(paths[1], eps, "paired_target", ("train",))
    x = np.stack([design(e, priors, tau, scales) for e in train])
    y = np.array([int((target[e["request"],0] > tau).sum()) - int((target[e["request"],1] > tau).sum())
                  for e in train])
    families = Counter(e["family"] for e in train)
    weights = np.array([len(train)/(len(families)*families[e["family"]]) for e in train])
    fits = {arm:ridge(x[:,cols],y,weights) for arm,cols in COLUMNS.items()}
    for arm,old in (("metadata","metadata"), ("l1","history")):
        np.testing.assert_allclose(fits[arm],base["fit"][old],rtol=1e-10,atol=1e-10)
    baseline = {r["request"]:r for r in base["choices"]}
    choices = []
    for ep in eps:
        if ep["split"] == "train":
            continue
        r = baseline[ep["request"]]
        features = design(ep,priors,tau,scales)
        choices_always = {arm:int(features[cols] @ fits[arm] > 0) for arm,cols in COLUMNS.items()}
        assert (choices_always["metadata"], choices_always["l1"]) == (r["metadata"], r["history"])
        choices.append(dict(request=ep["request"], family=ep["family"], split=ep["split"],
                            close=r["low"], always=choices_always,
                            gated={k:(w if r["low"] else r["metadata"]) for k,w in choices_always.items()}))
    return dict(base=digest(parent), protocol=digest(OUT/"protocol.md"), tau=tau, scales=scales,
                cut=base["fit"]["cut"], fits={k:c.tolist() for k,c in fits.items()}, choices=choices)


def summarize(rows):
    families = defaultdict(list)
    switches = Counter()
    counts = Counter()
    for row,c in rows:
        meta = c[row["always"]["metadata"]]
        active = {mode:{k:c[w] for k,w in row[mode].items()} for mode in ("gated","always")}
        effects = {f"{mode}_{arm}_vs_metadata":meta-v for mode,arms in active.items() for arm,v in arms.items()}
        g = active["gated"]
        effects.update(margin_vs_l1=g["l1"]-g["margin"], margin_vs_failed=g["failed"]-g["margin"],
                       l1_given_margin=g["margin"]-g["margin_l1"], mse_given_margin=g["margin"]-g["margin_mse"],
                       gating_effect=active["always"]["margin"]-g["margin"],
                       margin_vs_random=sum(c)/2-g["margin"], oracle_headroom=meta-min(c))
        families[row["family"]].append(effects)
        counts["requests"] += 1
        counts["eligible"] += int(row["close"])
        choices = row["gated"]
        counts["margin_l1_disagree"] += choices["margin"] != choices["l1"]
        counts["gate_changes_margin"] += choices["margin"] != row["always"]["margin"]
        if choices["margin"] != choices["metadata"]:
            delta = meta-g["margin"]
            switches["win" if delta>0 else "loss" if delta<0 else "tie"] += 1
    avg = {f:{k:float(np.mean([r[k] for r in group])) for k in group[0]} for f,group in families.items()}
    return dict(counts=dict(counts), switches=dict(switches), families=avg,
                effects={k:paired([v[k] for v in avg.values()]) for k in next(iter(avg.values()))})


def evaluate(repo, name, lock):
    parent = BASE/(name+"-lock.json")
    assert digest(parent)==lock["base"] and digest(OUT/"protocol.md")==lock["protocol"]
    verify_raw(repo,name,json.loads(parent.read_text()))
    data = {r["request"]:r for r in json.loads((BASE/(name+"-results.json")).read_text())["measured"]}
    assert len(data)==len(lock["choices"])==len({r["request"] for r in lock["choices"]})
    groups = defaultdict(list)
    for r in lock["choices"]:
        actual = data[r["request"]]
        assert (r["family"],r["split"],r["close"])==(actual["family"],actual["split"],actual["low"])
        assert r["gated"]["l1"] == actual["selective"]
        for key in ("all", "eligible" if r["close"] else "ineligible"):
            groups[r["split"]+"_"+key].append((r,actual["costs"]))
    return dict(lock=digest(OUT/(name+"-lock.json")), groups={k:summarize(v) for k,v in groups.items()})


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","audit","evaluate"))
    p.add_argument("repo",type=Path)
    args=p.parse_args()
    for name in DATA:
        path=OUT/(name+"-lock.json")
        if args.stage=="freeze":
            assert not path.exists()
            write(path,freeze(args.repo,name))
        elif args.stage=="audit":
            assert freeze(args.repo,name)==json.loads(path.read_text())
        else:
            write(OUT/(name+"-report.json"),evaluate(args.repo,name,json.loads(path.read_text())))
        print(args.stage,name,flush=True)
