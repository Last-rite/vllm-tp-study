"""Compare additive positional drift features and a fixed metadata-closeness rule."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import (
    DATA, OUT as BASE, SPLITS, context_features, digest, inputs, ridge, staged_rows, verify_raw,
)

OUT = Path("results/kv/position_history")
SHUFFLES = tuple(f"shuffle_{i}" for i in range(16))


def row_terms(values, order=None):
    """A row permutation changes only the two position-weighted summaries."""
    basis = np.column_stack((values, np.maximum(0., values-np.log(2.))))
    n = len(values)
    pos = np.linspace(-1., 1., n) if n > 1 else np.zeros(1)
    head = (np.arange(n) < 8).astype(float)
    weights = np.column_stack((pos, head-head.mean()))
    assigned = basis if order is None else basis[order]
    return basis.mean(axis=0), (weights.T @ assigned).ravel()/n


def designs(ep, prior, scale):
    by_worker = []
    for w in (0, 1):
        meta = []
        for source in (ep["donors"][w], ep["primes"][w]):
            meta.extend(context_features(ep["target"],source))
        dissimilarity = 1-meta[4]
        values = np.log1p(prior[ep["request"], w]/scale)
        dist, pos = row_terms(values)
        base = np.r_[meta, dist, dist*dissimilarity]
        donor = {"distribution":base, "aligned":np.r_[base, pos, pos*dissimilarity]}
        identity = hashlib.sha256(ep["request"].encode() + values.astype("<f8").tobytes()).digest()
        for i,name in enumerate(SHUFFLES):
            rng = np.random.default_rng([int.from_bytes(identity[:8],"little"),i])
            _, pos = row_terms(values,rng.permutation(len(values)))
            donor[name] = np.r_[base, pos, pos*dissimilarity]
        by_worker.append(donor)
    a,b = by_worker
    return {arm:a[arm]-b[arm] for arm in a}


def freeze(repo,name):
    prev_file = BASE/(name+"-lock.json")
    prev = json.loads(prev_file.read_text())
    paths, eps = inputs(repo,name)
    assert prev["inputs"] == {p.name:digest(p) for p in paths}
    prime = staged_rows(paths[1],eps,"prime",SPLITS)
    labels = staged_rows(paths[1],eps,"paired_target",("train",))
    train = [e for e in eps if e["split"]=="train"]
    fit = prev["fit"]
    counts = Counter(e["family"] for e in train)
    weight = np.array([len(train)/(len(counts)*counts[e["family"]]) for e in train])
    y = np.array([int((labels[e["request"],0]>fit["tau"]).sum())-
                  int((labels[e["request"],1]>fit["tau"]).sum()) for e in train])
    train_rows = [designs(e,prime,fit["scale"]) for e in train]
    coef = {arm:ridge(np.stack([r[arm] for r in train_rows]),y,weight) for arm in train_rows[0]}
    baseline = {r["request"]:r for r in prev["choices"]}
    choices = []
    for e in eps:
        if e["split"]=="train":
            continue
        r = baseline[e["request"]]
        view = designs(e,prime,fit["scale"])
        picks = {arm:int(x @ coef[arm]>0) for arm,x in view.items()}
        # Verify that the public features reproduce the archived closeness score.
        assert np.isclose(view["aligned"][:6] @ fit["metadata"],r["metadata_gap"])
        choices.append(dict(request=e["request"],split=e["split"],family=e["family"],low=r["low"],
                            metadata=r["metadata"],mean=r["history"],mean_close=r["selective"],
                            aligned_close=picks["aligned"] if r["low"] else r["metadata"], **picks))
    return dict(protocol=digest(OUT/"protocol.md"), previous_lock=digest(prev_file),
                coefficients={arm:c.tolist() for arm,c in coef.items()},choices=choices)


def evaluate(repo,name,lock):
    assert lock["protocol"]==digest(OUT/"protocol.md")
    base_file = BASE/(name+"-lock.json")
    assert digest(base_file)==lock["previous_lock"]
    verify_raw(repo,name,json.loads(base_file.read_text()))
    actual = {r["request"]:r for r in json.loads((BASE/(name+"-results.json")).read_text())["measured"]}
    summary = {}
    for sp in ("validation","test"):
        families = defaultdict(list)
        changes = Counter()
        for r in lock["choices"]:
            if r["split"]!=sp:
                continue
            original = actual[r["request"]]
            assert (original["family"],original["split"])==(r["family"],r["split"])
            a = original["costs"]
            policies = ("metadata","mean","mean_close","distribution","aligned","aligned_close")
            cost = {arm:a[r[arm]] for arm in policies}
            cost["shuffle"] = float(np.mean([a[r[k]] for k in SHUFFLES]))
            cost["random"] = sum(a)/2
            measures = {arm:cost["metadata"]-v for arm,v in cost.items()}
            measures.update(alignment_over_shuffle=cost["shuffle"]-cost["aligned"],
                            alignment_over_distribution=cost["distribution"]-cost["aligned"],
                            closeness_effect=cost["aligned"]-cost["aligned_close"])
            # Retrospective bounds, averaged over all requests including those outside the gate.
            opportunity = cost["metadata"] - min(a)
            measures.update(oracle_over_metadata=opportunity,
                            oracle_within_gate=opportunity if r["low"] else 0,
                            favorable_switch_savings=max(0, measures["aligned"]),
                            adverse_switch_cost=max(0, -measures["aligned"]))
            families[r["family"]].append(measures)
            changes["requests"] += 1
            changes["permitted"] += r["low"]
            if r["aligned"] != r["aligned_close"]:
                changes["changed"] += 1
                delta = measures["closeness_effect"]
                changes["better" if delta>0 else "worse" if delta<0 else "tie"] += 1
        per_family = {f:{k:float(np.mean([v[k] for v in group])) for k in group[0]}
                      for f,group in families.items()}
        summary[sp] = dict(families=per_family, gate_counts=dict(changes),
                           effects={k:paired([v[k] for v in per_family.values()])
                                    for k in next(iter(per_family.values()))})
    return dict(lock=digest(OUT/(name+"-lock.json")),summary=summary)


if __name__=="__main__":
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
