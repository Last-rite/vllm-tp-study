"""Retrospective repository-held-out replay of pre-dispatch SWE context reliability."""
import argparse
import hashlib
import json
from statistics import median
from timeit import repeat

import numpy as np

from analysis.kv_absolute_rows import active_counts, forecasts, make_entries
from analysis.kv_causal_tools import OUT as EARLY, WORK as EARLY_WORK, features, read_gzip
from analysis.kv_context_overlap import write
from analysis.kv_fresh_policy import OUT as FRESH, WORK as FRESH_WORK, calibration, digest, time_choice

OUT = EARLY.parent / "context_reliability"
LOCK = OUT / "inputs.json"


def read(path):
    return json.loads(path.read_text())


def freeze():
    old = read(EARLY / "input-manifest.json")
    lock = read(FRESH / "lock.json")
    roster = EARLY_WORK / "roster.json.gz"
    episodes = FRESH_WORK / "episodes.json.gz"
    source = [roster, episodes, EARLY / "scores.npz", FRESH / "priors.npz", FRESH / "grid-samples.json"]
    hashes = [read(EARLY / "cohort.json")["roster_sha"], read(FRESH / "cohort.json")["episodes"],
              old["scores"], lock["prior_scores"], lock["table"]]
    assert list(map(digest, source)) == hashes
    fit = old["fit"]
    dev, cal = calibration()
    assert cal["accepted"] and cal == lock["calibration"]
    data = read_gzip(roster)
    fresh = read_gzip(episodes)
    records = []
    with np.load(source[2]) as labels:
        train = make_entries(data["train"], "train", labels, fit["tau"])
    for cohort, tasks, scores in (("early", data["test"], source[2]), ("fresh", fresh, source[3])):
        with np.load(scores) as labels:
            test = make_entries(tasks, "test", labels, fit["tau"])
        predictions = {e["task"]: {} for e in tasks}
        for arm, centers, offsets in forecasts(train, test):
            for row, center in zip(test, centers, strict=True):
                counts = active_counts(row, center, offsets)
                supported = row["n"] == 1024 and min(counts) >= min(dev) and max(counts) <= max(dev)
                ms = float(np.mean([dev[k] for k in counts])) if supported else None
                predictions[row["task"]].setdefault(arm, []).append(ms)
        for i, e in enumerate(tasks):
            a, b = test[2*i:2*i+2]
            assert (a["w"], b["w"]) == ("A", "B") and a["task"] == b["task"] == e["task"]
            p = predictions[e["task"]]
            covered = all(ms is not None for arm in p.values() for ms in arm)
            meta_features = features(e)
            gap = float(meta_features @ fit["metadata"])
            prior = [r["feats"][-1] for r in (a,b)]
            histgap = float(np.r_[meta_features, prior[0]-prior[1]] @ fit["history"])
            ref = int(gap > 0)
            close = int((histgap if abs(gap) <= fit["cut"] else gap) > 0)
            pos = e["positions"]
            assert len(pos) == 7 and pos == sorted(set(pos))
            row = dict(task=e["task"], repo=e["task"].rsplit("-",1)[0], cohort=cohort, ref=ref,
                       close=close, covered=covered, eligible=a["eligible"], prior=prior,
                       q=[r["feats"][4] for r in (a,b)], age=np.log1p([pos[6]-pos[j] for j in (4,5)]).tolist(),
                       forecasts=p, base=time_choice(p["metadata"],ref,covered,True))
            if cohort == "fresh":
                frozen = lock["roster"][i]
                assert frozen["task"] == e["task"] and row["covered"] == frozen["covered"]
                for arm, ms in p.items():
                    assert ms == [frozen["predictions"][arm][w]["ms"] for w in "AB"]
                    assert time_choice(ms,ref,covered,True) == frozen["choices"][arm]
            else:
                original = old["roster"][i]
                assert (original["request"], original["metadata"], original["history"]) == (e["task"],ref,close)
            records.append(row)
    assert len(records) == len({r["task"] for r in records}) == 56
    return dict(protocol=digest(OUT/"protocol.md"), source=hashes, rows=records)


def gap(x):
    return x[0]-x[1]


def inputs(r):
    return np.array([gap(r["q"]), gap(r["age"])])


def adjustments(r):
    delta = np.subtract(r["forecasts"]["carry"], r["forecasts"]["metadata"])
    return np.array([gap(delta), gap(delta * r["q"])])


def fit_model(rows, measured):
    usable = [r for r in rows if r["covered"]]
    x = np.stack([inputs(r) for r in usable])
    y = np.array([gap(measured[r["task"]]["ms"]) - gap(r["forecasts"]["metadata"]) for r in usable])
    scale = np.sqrt(np.mean(x*x, axis=0))
    scale[scale == 0] = 1
    z = x / scale
    beta = np.linalg.solve(z.T @ z + np.eye(2), z.T @ y) / scale
    h = np.stack([adjustments(r) for r in usable])
    alpha = np.clip(h.T @ (y-x@beta) / (np.sum(h*h, axis=0)+1), 0, 1)
    return dict(beta=beta.tolist(), alpha=alpha.tolist(), training=len(usable))


def choose(d, ref):
    return time_choice([float(d),0.], ref, True, True)


def predict(r, model):
    names = ("metadata","matched","constant","weighted","carry","fitted_history")
    routes = dict.fromkeys(names,r["base"])
    gaps = dict.fromkeys(names)
    if r["covered"]:
        raw = gap(r["forecasts"]["metadata"])
        corrected = raw + inputs(r) @ model["beta"]
        h = adjustments(r) * model["alpha"]
        values = (raw,corrected,corrected+h[0],corrected+h[1],gap(r["forecasts"]["carry"]),
                  gap(r["forecasts"]["history"]))
        gaps = dict(zip(names,map(float,values),strict=True))
        routes = {name:choose(d,r["ref"]) for name,d in gaps.items()}
    assert routes["metadata"] == r["base"]
    routes["close"] = r["close"]
    return routes,gaps


def labels():
    result = {}
    for directory in (EARLY, FRESH):
        for r in read(directory / "summary.json")["tasks"]:
            ms = r["ms"] if directory == FRESH else [r["service_A_ms"],r["service_B_ms"]]
            assert r["passed"] and min(ms)>0 and r["task"] not in result
            result[r["task"]] = dict(ms=ms,active=r["active"])
    return result


def split_eval(train, test, measured):
    assert {r["repo"] for r in train}.isdisjoint(r["repo"] for r in test)
    model = fit_model(train, measured)
    out = []
    for r in test:
        routes, gaps = predict(r, model)
        t = measured[r["task"]]
        out.append(dict(task=r["task"],repo=r["repo"],cohort=r["cohort"],eligible=r["eligible"],
                        covered=r["covered"],routes=routes,gaps=gaps,ms=t["ms"],active=t["active"]))
    return model, out


def intervals(values, repos):
    a = np.array(values)
    names = sorted(set(repos))
    groups = [a[np.array(repos)==name] for name in names]
    rng = np.random.default_rng(20261203)
    picks = rng.integers(len(names), size=(10000,len(names)))
    group_means = np.array([g.sum() for g in groups])[picks].sum(1)/np.array([len(g) for g in groups])[picks].sum(1)
    task_means = a[rng.integers(len(a),size=(10000,len(a)))].mean(1)
    return dict(repo_ci=np.quantile(group_means,[.025,.975]).tolist(),
                task_ci=np.quantile(task_means,[.025,.975]).tolist(),
                loo_min=float(((a.sum()-a)/(len(a)-1)).min()))


def compare(rows, base, new):
    gains = []
    changes = 0
    for r in rows:
        b, n = (r["routes"][k] for k in (base,new))
        changes += b != n
        gains.append(r["ms"][b]-r["ms"][n])
    return dict(n=len(rows),changed=changes,wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),
                saved_ms=float(np.mean(gains)),won_ms=sum(max(v,0) for v in gains),lost_ms=-sum(min(v,0) for v in gains),
                **intervals(gains,[r["repo"] for r in rows]))


def evaluate(lock):
    rows, measured = lock["rows"], labels()
    assert {r["task"] for r in rows} == set(measured)
    repos = sorted({r["repo"] for r in rows},key=lambda s:hashlib.sha256(s.encode()).digest())
    parts = {s:i%5 for i,s in enumerate(repos)}
    pooled, models = [], []
    for i in range(5):
        model, test = split_eval([r for r in rows if parts[r["repo"]] != i],
                                 [r for r in rows if parts[r["repo"]] == i], measured)
        models.append(dict(fold=i,**model))
        pooled.extend(test)
    transfers = {}
    for target in ("early","fresh"):
        test = [r for r in rows if r["cohort"]==target]
        used = {r["repo"] for r in test}
        train = [r for r in rows if r["cohort"]!=target and r["repo"] not in used]
        model, out = split_eval(train,test,measured)
        transfers[target] = dict(model=model,training_tasks=len(train),primary=compare(out,"matched","weighted"),
                                 vs_raw=compare(out,"metadata","weighted"))
    metrics = {k:compare(pooled,k,"weighted") for k in pooled[0]["routes"] if k!="weighted"}
    subsets = {k:compare([r for r in pooled if (r["eligible"]>=256)==v],"matched","weighted")
               for k,v in (("long",True),("short",False))}
    covered = [r for r in pooled if r["covered"]]
    mae = {k:float(np.mean([abs(r["gaps"][k]-gap(r["ms"])) for r in covered])) for k in covered[0]["gaps"]}
    diagnostic = []
    for r in rows:
        actual = (np.array(measured[r["task"]]["active"])-(1024-r["eligible"]))/r["eligible"]
        assert np.min(actual)>=0 and np.max(actual)<=1
        if gap(r["q"])!=0:
            higher = int(r["q"][1]>r["q"][0])
            err = abs(actual-r["prior"])
            # Integer failed-row counts avoid artificial ties from subtracting floats.
            counts = np.rint(err*r["eligible"]).astype(int)
            diagnostic.append((counts[1-higher]-counts[higher])/r["eligible"])
    diag = dict(compared=len(diagnostic),ties_q=len(rows)-len(diagnostic),
                higher_q_more_accurate=int(np.count_nonzero(np.array(diagnostic)>0)),
                higher_q_less_accurate=int(np.count_nonzero(np.array(diagnostic)<0)),
                equal_error=int(np.count_nonzero(np.array(diagnostic)==0)),mean_fraction_error_saved=float(np.mean(diagnostic)))
    return dict(inputs=digest(LOCK),repository_folds=parts,models=models,covered=len(covered),transfers=transfers,
                vs_weighted=metrics,signed_gap_mae_ms=mae,by_length=subsets,similarity_check=diag,rows=pooled)


def bench():
    from analysis.kv_nano5_history_gate import context_features
    tasks = read_gzip(EARLY_WORK/"roster.json.gz")["test"] + read_gzip(FRESH_WORK/"episodes.json.gz")
    def extract():
        for e in tasks:
            for w in "AB":
                context_features(e["views"]["Z"],e["views"][w+"2"])
    records = [r for r in read(LOCK)["rows"] if r["covered"]]
    def mix():
        for r in records:
            q = r["q"]
            m,c = r["forecasts"]["metadata"],r["forecasts"]["carry"]
            _ = .5*(q[0]*(c[0]-m[0])-q[1]*(c[1]-m[1]))
    def cost(f,n,loops):
        return median(repeat(f,number=loops,repeat=9))*1e6/(loops*n)
    return dict(prefix_pair_us=cost(extract,len(tasks),10),history_mix_us=cost(mix,len(records),500))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","evaluate","audit","bench"))
    stage = p.parse_args().stage
    if stage=="freeze":
        assert not LOCK.exists()
        write(LOCK,freeze())
    elif stage=="evaluate":
        write(OUT/"summary.json",evaluate(read(LOCK)))
    elif stage=="bench":
        print(json.dumps(bench()))
    else:
        assert freeze()==read(LOCK) and evaluate(read(LOCK))==read(OUT/"summary.json")
