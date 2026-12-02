"""Fit and replay the conditional-history policy on archived H100 probe measurements."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow.parquet as pq

from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest

REV = "c160addf782983527fe2e47ac22d242efd8b57ee"
DATA = {"N42": "h100_n42/full", "N44": "swe_h100"}
OUT = Path("results/kv/nano5_history_gate")
SPLITS = ("train", "validation", "test")


def inputs(repo, name):
    paths = [repo/"results/kv"/DATA[name]/f for f in ("episodes.jsonl.gz", "observations.parquet")]
    for path in paths:
        ref = REV + ":" + str(path.relative_to(repo))
        def git(*args):
            return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()
        assert git("hash-object", str(path.resolve())) == git("rev-parse", ref)
    with gzip.open(paths[0], "rt") as f:
        episodes = [json.loads(line) for line in f]
    assert len({e["request"] for e in episodes}) == len(episodes)
    families = {s:{e["family"] for e in episodes if e["split"] == s} for s in SPLITS}
    assert all(families.values()) and sum(map(len, families.values())) == len(set.union(*families.values()))
    return paths, episodes


def staged_rows(path, eps, stage, splits, *, prime_field="mean_abs_drift"):
    lookup = {e["request"]:e for e in eps if e["split"] in splits}
    if prime_field not in ("mean_abs_drift", "s", "e"):
        raise ValueError(f"Unsupported historical measurement: {prime_field}")
    field = prime_field if stage == "prime" else "s"
    columns = ["episode","request","family","split","generation","worker","source","target","logical_ready_tick",field]
    table = pq.read_table(path, columns=columns, filters=[("stage","=",stage),("split","in",list(splits))])
    df = table.to_pandas().sort_values(["episode","worker","target"])
    result = {}
    for (req,worker), group in df.groupby(["episode","worker"], sort=False):
        e = lookup[req]
        w = "AB".index(worker)
        prime = stage == "prime"
        p = e["primes"][w] if prime else e["target"]
        index = np.arange(e["length"])
        assert np.array_equal(group.target, p["start"]+index)
        assert np.array_equal(group.source, e["donors"][w]["start"]+index)
        for col, expected in (("logical_ready_tick",(1+2*w) if prime else 5),
                              ("family",e["family"]), ("split",e["split"]), ("generation",req+"-"+worker),
                              ("request",e["question_ids"][w] if prime else req)):
            assert (group[col] == expected).all()
        values = group[field].to_numpy(dtype=float)
        assert np.isfinite(values).all() and (values >= 0).all()
        result[req,w] = values
    assert len(result) == 2*len(lookup)
    return result


def context_features(target, source):
    left = target["tokens"][max(0,target["start"]-512):target["start"]]
    right = source["tokens"][max(0,source["start"]-512):source["start"]]
    suffix = 0
    for a,b in zip(reversed(left), reversed(right)):
        if a != b:
            break
        suffix += 1
    union = set(left) | set(right)
    similarity = len(set(left) & set(right))/len(union) if union else 1.
    return [abs(target["start"]-source["start"]), similarity, suffix/512]


def difference(e, prior, scale):
    features = []
    for w in (0,1):
        row = []
        for source in (e["donors"][w], e["primes"][w]):
            row.extend(context_features(e["target"], source))
        row.append(float(np.log1p(prior[e["request"],w]/scale).mean()))
        features.append(np.array(row))
    return features[0]-features[1]


def ridge(x, y, weights):
    rms = np.sqrt(np.average(x*x, axis=0, weights=weights))
    rms[rms == 0] = 1.
    z = x/rms
    return np.linalg.solve(z.T @ (weights[:,None]*z)+np.eye(z.shape[1]), z.T @ (weights*y))/rms


def freeze(repo, name):
    paths, eps = inputs(repo,name)
    priors = staged_rows(paths[1],eps,"prime",SPLITS)
    train = [e for e in eps if e["split"] == "train"]
    labels = staged_rows(paths[1],eps,"paired_target",("train",))
    scores = np.concatenate(list(labels.values()))
    tau = float(np.median(scores[scores > 0]))
    l1 = np.concatenate([priors[e["request"],w] for e in train for w in (0,1)])
    scale = float(np.median(l1[l1 > 0]))
    x = np.stack([difference(e,priors,scale) for e in train])
    y = np.array([int((labels[e["request"],0]>tau).sum())-int((labels[e["request"],1]>tau).sum()) for e in train])
    counts = Counter(e["family"] for e in train)
    weights = np.array([len(train)/(len(counts)*counts[e["family"]]) for e in train])
    meta = ridge(x[:,:-1],y,weights)
    aug = ridge(x,y,weights)
    gaps = np.abs(x[:,:-1]@meta)
    order = np.argsort(gaps)
    cut = float(gaps[order[np.searchsorted(np.cumsum(weights[order]),weights.sum()/2)]])
    choices = []
    for e in eps:
        if e["split"] == "train":
            continue
        feat = difference(e,priors,scale)
        m,h = float(feat[:-1]@meta),float(feat@aug)
        low = abs(m)<=cut
        choices.append(dict(family=e["family"],request=e["request"],split=e["split"],metadata_gap=m,
                            augmented_gap=h,low=low,metadata=int(m>0),history=int(h>0),
                            selective=int((h if low else m)>0)))
    return dict(source=REV, inputs={p.name:digest(p) for p in paths}, protocol=digest(OUT/"protocol.md"),
                fit=dict(tau=tau,scale=scale,metadata=meta.tolist(),history=aug.tolist(),cut=cut),
                choices=choices)


def summarize(rows):
    families = defaultdict(list)
    switches = Counter()
    for r in rows:
        a,b = r["costs"]
        by = {arm:r["costs"][r[arm]] for arm in ("metadata","history","selective")}
        if r["metadata"] != r["selective"]:
            delta = by["metadata"]-by["selective"]
            switches["win" if delta>0 else "loss" if delta<0 else "tie"] += 1
        families[r["family"]].append(dict(saving=by["metadata"]-by["selective"],
                    random_saving=(a+b)/2-by["selective"],always_saving=by["metadata"]-by["history"],
                    vs_always=by["history"]-by["selective"],capacity=by["metadata"]-min(a,b),
                    regret=by["selective"]-min(a,b),gap=abs(a-b)))
    family = {f:{m:float(np.mean([v[m] for v in group])) for m in group[0]} for f,group in families.items()}
    return dict(n=len(rows),families=len(family),switches=dict(switches),
                estimates={m:paired([v[m] for v in family.values()]) for m in next(iter(family.values()))})


def evaluate(repo,name,locked):
    paths,eps = inputs(repo,name)
    assert locked["inputs"] == {p.name:digest(p) for p in paths}
    label = staged_rows(paths[1],eps,"paired_target",("validation","test"))
    tau=locked["fit"]["tau"]
    rows=[dict(r,costs=[int((label[r["request"],w]>tau).sum()) for w in (0,1)]) for r in locked["choices"]]
    splits = {}
    for sp in ("validation","test"):
        all_rows=[r for r in rows if r["split"]==sp]
        splits[sp]=dict(all=summarize(all_rows))
        for low in (False,True):
            group=[r for r in all_rows if r["low"]==low]
            if group:
                splits[sp]["low" if low else "high"]=summarize(group)
    return dict(splits=splits,measured=rows)


def verify_raw(repo, name, locked):
    """Check exported target costs against the original H100 NPZ, independently of Parquet."""
    _, episodes = inputs(repo, name)
    source = "h100" if name == "N42" else "swe_h100"
    raw = repo/"results/raw"/f"kvroute_{source}_qwen3-8b.npz"
    result = json.loads((OUT/(name+"-results.json")).read_text())
    assert result["lock_sha256"] == digest(OUT/(name+"-lock.json"))
    with np.load(raw) as arrays:
        indices = np.unique(arrays["episode"])
        assert len(indices) == len(episodes)
        lookup = {e["request"]:e.get("n42_episode", idx) for idx,e in zip(indices,episodes,strict=True)}
        counts = {}
        for w in (0,1):
            selected = arrays["pair"] == 2+w
            ids = arrays["episode"][selected]
            counts[w] = np.bincount(ids[arrays["s"][selected] > locked["fit"]["tau"]],
                                    minlength=int(indices.max())+1)
    assert len(result["measured"]) == len(locked["choices"])
    for measured, decision in zip(result["measured"], locked["choices"], strict=True):
        idx = lookup[decision["request"]]
        assert measured == dict(decision, costs=[int(counts[w][idx]) for w in (0,1)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","audit","evaluate","verify"))
    parser.add_argument("repo",type=Path)
    args=parser.parse_args()
    for name in DATA:
        path=OUT/(name+"-lock.json")
        if args.stage=="freeze":
            assert not path.exists()
            write(path,freeze(args.repo,name))
        else:
            locked=json.loads(path.read_text())
            assert locked["protocol"]==digest(OUT/"protocol.md")
            if args.stage=="audit":
                assert locked==freeze(args.repo,name)
            elif args.stage=="verify":
                verify_raw(args.repo,name,locked)
            else:
                write(OUT/(name+"-results.json"),dict(lock_sha256=digest(path),**evaluate(args.repo,name,locked)))
        print(args.stage,name,flush=True)
