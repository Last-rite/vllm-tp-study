"""Combine a training-only service table with historical forecasts before fresh paired measurements."""
import argparse
import json
from statistics import median
import random

import numpy as np

from analysis.kv_absolute_rows import active_counts, forecasts, make_entries
from analysis.kv_causal_tools import OUT as OLD, WORK as SOURCE, features, read_gzip, save_gzip, digest
from analysis.kv_context_overlap import write
from analysis.kv_fresh_inputs import OUT, WORK, timed_case


def calibration():
    c=json.loads((OUT/"grid-input.json").read_text())
    g=json.loads((OUT/"grid-samples.json").read_text())["groups"]
    assert len(g)==2
    clocks=[]
    for i,grp in enumerate(g):
        counts=list(range(c["minimum"],1025)) if i==0 else c["validation_counts"]
        assert grp["task"]==c["tasks"][i] and grp["worker"]=="AB"[i] and grp["n"]==1024
        samples=grp["samples"]
        assert len(samples)==len(counts)*3 and all(t>0 for _,_,t in samples)
        for rep in range(3):
            expected=counts.copy()
            random.Random(8649+1024+rep//2).shuffle(expected)
            if rep%2: expected.reverse()
            assert [k for r,k,t in samples if r==rep]==expected
        clocks.append({k:median(t for _,j,t in samples if j==k) for k in counts})
    dev,val=clocks
    ks=sorted(val)
    delta=np.diff([val[k] for k in ks])
    lookup=np.diff([dev[k] for k in ks])
    line=float(np.polyfit(list(dev),list(dev.values()),1)[0])*np.diff(ks)
    err=float(np.mean(abs(delta-lookup)))
    linear=float(np.mean(abs(delta-line)))
    return dev,dict(minimum=c["minimum"],points=len(dev),validation_points=len(val),lookup_mae=err,
                    linear_mae=linear,accepted=err<min(.4,linear))


def time_choice(ms,reference,covered,accepted):
    other=1-reference
    if covered and accepted and ms[reference]-ms[other]>=.1:
        return other
    return reference


def freeze():
    co=json.loads((OUT/"cohort.json").read_text())
    prev=json.loads((OLD/"input-manifest.json").read_text())
    assert digest(WORK/"episodes.json.gz")==co["episodes"] and digest(WORK/"probe.json.gz")==co["probe"]
    assert digest(SOURCE/"roster.json.gz")==json.loads((OLD/"cohort.json").read_text())["roster_sha"]
    assert digest(OLD/"scores.npz")==prev["scores"]
    fit=prev["fit"]; tau=fit["tau"]
    dev,cal=calibration()
    fresh=read_gzip(WORK/"episodes.json.gz")
    with np.load(OLD/"scores.npz") as train_scores:
        train=make_entries(read_gzip(SOURCE/"roster.json.gz")["train"],"train",train_scores,tau)
    with np.load(OUT/"priors.npz") as scores:
        assert set(scores.files)=={e["task"]+"/prior"+w for e in fresh for w in "AB"}
        test=make_entries(fresh,"test",scores,tau)
        preds={e["task"]:{} for e in fresh}
        for arm,centers,residuals in forecasts(train,test):
            for r,center in zip(test,centers,strict=True):
                counts=active_counts(r,center,residuals)
                supported=r["n"]==1024 and int(min(counts))>=min(dev) and int(max(counts))<=max(dev)
                ms=float(np.mean([dev[int(k)] for k in counts])) if supported else None
                pred=preds[r["task"]].setdefault(arm,{})
                pred[r["w"]]=dict(rows=float(counts.mean()),ms=ms,range=[int(min(counts)),int(max(counts))])
        roster=[]; batches=[]
        for start in range(0,len(fresh),8):
            cases=[]; controls=[]
            for e in fresh[start:start+8]:
                t=e["task"]
                m=int(float(features(e)@fit["metadata"])>0)
                pp=preds[t]
                covered=all(d["ms"] is not None for arm in pp.values() for d in arm.values())
                choices={"legacy_metadata":m}
                for arm,donors in pp.items():
                    ms=[donors[w]["ms"] for w in "AB"]
                    choices[arm]=time_choice(ms,m,covered,cal["accepted"])
                direct=[int((scores[t+"/prior"+w]>tau).sum()) for w in "AB"]
                choices["direct_carry"]=m if direct[0]==direct[1] else int(direct[0]>direct[1])
                case=timed_case(e)
                if not cases:
                    for w in "AB":
                        controls.append(dict(task=t,worker=w,**e["views"][w+"2"],donor=case["donors"][w],
                                             scores=scores[t+"/prior"+w].tolist()))
                cases.append(case)
                roster.append(dict(task=t,eligible=e["length"]-32,predictions=pp,covered=covered,choices=choices,
                                   direct_rows=[len(case["tokens"])-e["length"]+32+d for d in direct]))
            fname=f"batch{start//8+1}.json.gz"
            save_gzip(WORK/fname,dict(tau=tau,cases=cases,prior_controls=controls))
            batches.append(dict(name=fname,sha=digest(WORK/fname),tasks=[c["request"] for c in cases]))
    return dict(cohort=digest(OUT/"cohort.json"),protocol=digest(OUT/"protocol.md"),prior_scores=digest(OUT/"priors.npz"),
                table=digest(OUT/"grid-samples.json"),calibration=cal,roster=roster,batches=batches)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","audit"))
    stage=p.parse_args().stage
    lock=OUT/"lock.json"
    result=freeze()
    if stage=="freeze":
        assert not lock.exists()
        write(lock,result)
    else:
        assert json.loads(lock.read_text())==result
    print(result["calibration"])
    print("Requests",len(result["roster"]),"covered",sum(r["covered"] for r in result["roster"]))
