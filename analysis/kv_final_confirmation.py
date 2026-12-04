"""Final-shard independent confirmation with an exact-repeat/recency competitor."""
import argparse
from pathlib import Path

import numpy as np

from analysis.kv_causal_tools import save_gzip
from analysis.kv_fresh_policy import time_choice
from analysis.kv_fresh_inputs import timed_case
from analysis.kv_mask_replay import OUT as MASK
from analysis.kv_replication_series import (DISC, REP, NEW, ROOT, read, digest, unique, matches, representatives,
                                          save_inputs, save_check, read_gzip, lock_history, calibration, train_data)

OUT=ROOT/"exact_policy_confirmation"
WORK=Path("../kv-confirm-policy-work")


def cohort():
    previous=[row for d in (DISC,REP,NEW) for row in read(d/"cohort.json")["roster"]]
    rows,inv=representatives(WORK,9,previous)
    assert not {r["task"] for r in previous}&{r["task"] for r in rows}
    assert not {r["unit"] for r in previous}&{r["unit"] for r in rows}
    exact=[r for r in rows if any(matches(r))]
    inv.update(ambiguous_tasks=len(rows),single=sum(sum(matches(r))==1 for r in rows),
               both=sum(all(matches(r)) for r in rows),excluded_cohorts=[digest(d/"cohort.json") for d in (DISC,REP,NEW)])
    selected=unique(exact,24)
    return save_inputs(WORK,OUT,selected,inv)


def freeze():
    lock=lock_history(OUT/"h100-priors.npz","h100",OUT,WORK)
    curve,_=calibration()
    mask=read(MASK/"summary.json")
    lock["executor_result"]=digest(MASK/"summary.json")
    lock["replay_enabled"]=mask["passes"]
    lock["discount_ms"]=mask["mean_saved"]["mean"] if mask["passes"] else 0.
    es=read_gzip(WORK/"episodes.json.gz")
    for e,r in zip(es,lock["rows"],strict=True):
        obs=matches(e)
        assert any(obs) and e["task"]==r["task"]
        r["matches"]=obs
        ch=r["choices"]
        est=[curve[1024-r["eligible"]+r["failed"][i]]-lock["discount_ms"] if is_exact else r["forecasts"]["metadata"][i]
             for i,is_exact in enumerate(obs)]
        ch.update(exact=time_choice(est,ch["metadata"],True,True),newer=1,repeat_recent=int(obs[1]))
        r["forecasts"]["exact"]=est
    lock["candidate"]="exact"
    lock["primary_competitor"]="repeat_recent"
    lock["selected"]=[r["task"] for r in lock["rows"]]
    lock["overrides"]=sum(r["choices"]["exact"]!=r["choices"]["repeat_recent"] for r in lock["rows"])
    lock["qualifies"]=len(es)>=8 and lock["overrides"]>=4
    _,fit=train_data()
    lock["tau"]=fit["tau"]
    lock["batches"]=[]
    if lock["qualifies"]:
        # The disjoint bitmap benchmark selected normal execution for this confirmation.
        assert not lock["replay_enabled"]
        with np.load(OUT/"h100-priors.npz") as scores:
            for offset in range(0,len(es),8):
                group=es[offset:offset+8]
                cases=list(map(timed_case,group))
                e=group[0]
                controls=[dict(task=e["task"],worker=w,**e["views"][w+"2"],donor=cases[0]["donors"][w],
                               scores=scores[e["task"]+"/prior"+w].tolist()) for w in "AB"]
                name=f"batch{offset//8+1}"
                path=WORK/(name+".json.gz")
                save_gzip(path,dict(tau=fit["tau"],cases=cases,prior_controls=controls))
                lock["batches"].append(dict(name=name,sha=digest(path),tasks=[e["task"] for e in group]))
    return lock


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("cohort","freeze"))
    s=p.parse_args().stage
    result=cohort() if s=="cohort" else freeze()
    save_check(OUT/("cohort.json" if s=="cohort" else "lock.json"),result)
    print({k:v for k,v in result.items() if k in ("ambiguous_tasks","single","both","qualifies","overrides","replay_enabled")})
