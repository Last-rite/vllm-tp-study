"""Evaluate how precisely dispatch metadata and history locate a request on an H100 timing curve."""
import argparse
import hashlib
import json

import numpy as np

from analysis.kv_causal_tools import OUT as CAUSAL, WORK, read_gzip
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_nano5_history_gate import context_features, ridge, digest
from analysis.kv_service_calibration import OUT, GAPS


def make_entries(tasks, split, labels, tau):
    rows=[]
    for e in tasks:
        t=e["task"]
        z=e["views"]["Z"]
        n=len(z["tokens"])
        eligible=e["length"]-32
        for w in "AB":
            latest=float(np.mean(labels[t+"/prior"+w]>tau))
            feats=[]
            for role in (w,w+"2"):
                feats.extend(context_features(z,e["views"][role]))
            feats.extend([eligible/n,latest])
            row=dict(task=t,w=w,n=n,eligible=eligible,feats=feats)
            if split=="train":
                row["y"]=float(np.mean(labels[t+"/target"+w]>tau))
            else:
                assert t+"/target"+w not in labels
            rows.append(row)
    return rows


def forecasts(train,test):
    seen=sorted({r["task"] for r in train},key=lambda t:hashlib.sha256(t.encode()).digest())
    assert not set(seen) & {r["task"] for r in test}
    groups={t:i%5 for i,t in enumerate(seen)}
    folds=np.array([groups[r["task"]] for r in train])
    x=np.array([r["feats"] for r in train]); y=np.array([r["y"] for r in train])
    xt=np.array([r["feats"] for r in test])
    for arm in ("metadata","history","carry"):
        def predict(tr, dest):
            if arm=="carry":
                return dest[:,-1]
            count=x.shape[1]-(arm=="metadata")
            sub=x[tr,:count]
            mu=sub.mean(0)
            intercept=y[tr].mean()
            coef=ridge(sub-mu,y[tr]-intercept,np.ones(tr.sum()))
            return (dest[:,:count]-mu)@coef+intercept
        oof=np.empty_like(y)
        for fold in range(5):
            valid=folds==fold
            oof[valid]=predict(~valid,x[valid])
        offsets=y-oof
        centers=predict(np.ones(len(x),dtype=bool),xt)
        yield arm, centers, offsets


def active_counts(e,center,offsets):
    fractions=np.clip(center+offsets,0,1)
    return e["n"]-e["eligible"]+np.rint(e["eligible"]*fractions).astype(int)


def freeze():
    roster=WORK/"roster.json.gz"
    previous=json.loads((CAUSAL/"input-manifest.json").read_text())
    assert digest(roster)==json.loads((CAUSAL/"cohort.json").read_text())["roster_sha"]
    assert digest(CAUSAL/"scores.npz")==previous["scores"]
    labels=np.load(CAUSAL/"scores.npz")
    tau=previous["fit"]["tau"]
    entries={s:make_entries(tasks,s,labels,tau) for s,tasks in read_gzip(roster).items()}
    labels.close()
    train=entries["train"]
    test=entries["test"]
    predictions=[{k:r[k] for k in ("task","w","n","eligible")} for r in test]
    for arm,centers,offsets in forecasts(train,test):
        for e,c in zip(predictions,centers,strict=True):
            counts=active_counts(e,c,offsets)
            grid={e["n"]-gap+d for gap in GAPS for d in range(-2,3)}
            assert e["n"]==1024
            lo,hi=np.quantile(counts,[.1,.9],method="inverted_cdf")
            e[arm]=dict(mean=float(counts.mean()),low=int(lo),high=int(hi),
                        grid_probability=float(np.mean(np.isin(counts,sorted(grid)))),
                        direct_count=int(e["n"]-e["eligible"]+np.rint(e["eligible"]*np.clip(c,0,1))))
    return dict(protocol=digest(OUT/"count-protocol.md"),source=previous["scores"],train_tasks=len({r["task"] for r in train}),predictions=predictions)


def evaluate():
    lock=json.loads((OUT/"count-lock.json").read_text())
    actual={r["task"]:r["active"] for r in json.loads((CAUSAL/"summary.json").read_text())["tasks"]}
    p=lock["predictions"]
    assert len(p)==2*len(actual) and len({(e["task"],e["w"]) for e in p})==len(p)
    truth=np.array([actual[e["task"]]["AB".index(e["w"])] for e in p])
    grid=np.array([1024-gap+i for gap in GAPS for i in range(-2,3)])
    stats={}
    errs={}
    for arm in ("metadata","history","carry"):
        pred=[e[arm] for e in p]
        err=np.abs(truth-np.array([v["mean"] for v in pred]))
        errs[arm]=err
        stats[arm]=dict(mae=float(err.mean()),within_one=int((err<=1).sum()),median_abs=float(np.median(err)),
                        covered=sum(int(v["low"]<=t<=v["high"]) for v,t in zip(pred,truth,strict=True)),
                        mean_width=float(np.mean([v["high"]-v["low"] for v in pred])),
                        mean_grid_probability=float(np.mean([v["grid_probability"] for v in pred])),
                        direct_mae=float(np.mean(np.abs(truth-np.array([v["direct_count"] for v in pred])))))
    tasks=sorted(actual)
    gains=[float(np.mean([errs["metadata"][i]-errs["history"][i] for i,r in enumerate(p) if r["task"]==t])) for t in tasks]
    return dict(lock=digest(OUT/"count-lock.json"),donors=len(p),tasks=len(tasks),metrics=stats,
                history_error_reduction=paired(gains),actual_donors_on_grid=int(np.isin(truth,grid).sum()),
                actual_tasks_both_on_grid=sum(bool(np.all(np.isin(a,grid))) for a in actual.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","evaluate","audit"))
    stage=p.parse_args().stage
    dest=OUT/"count-lock.json"
    if stage=="freeze":
        assert not dest.exists()
        write(dest,freeze())
    elif stage=="audit":
        assert freeze()==json.loads(dest.read_text())
    else:
        result=evaluate()
        write(OUT/"count-summary.json",result)
        print(json.dumps(result,indent=2))
