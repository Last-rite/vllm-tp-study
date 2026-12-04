"""Separate the replication and fresh exact-prompt mechanism study before revealing targets."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from analysis.kv_causal_tools import save_gzip
from analysis.kv_fresh_inputs import timed_case
from analysis.kv_natural_ambiguity import (OUT as DISC, calibration, digest, h, lock_history, read, read_gzip,
                                         representatives, save_check, save_inputs, train_data)
from analysis.kv_fresh_policy import time_choice

ROOT=DISC.parent
REP=ROOT/"ambiguity_replication"
NEW=ROOT/"exact_history_transfer"
RW=Path("../kv-replication-work")
NW=Path("../kv-exact-transfer-work")


def matches(e):
    v=e["views"]
    assert e["positions"]==sorted(set(e["positions"])) and len(e["positions"])==5
    return [v[k+"2"]==v["Z"] for k in "AB"]


def unique(rows,limit):
    repos,units=set(),set()
    found=[]
    for r in rows:
        if r["repo"] in repos or r["unit"] in units:
            continue
        found.append(r)
        repos.add(r["repo"])
        units.add(r["unit"])
        if len(found)==limit:
            break
    return found


def cohort(out,work):
    disc=read(DISC/"cohort.json")
    if out==REP:
        rows,inventory=representatives()
        old=rows[:48]
        assert [{k:v for k,v in r.items() if k!="views"} for r in old]==disc["roster"]
        assert len(rows)==150 and inventory["funnel"]==disc["funnel"]
        selected=rows[48:]
        inventory["discovery"]=digest(DISC/"cohort.json")
    else:
        rep=read(REP/"cohort.json")
        blocked=disc["roster"]+rep["roster"]
        rows,inventory=representatives(work,6,blocked)
        assert not {r["task"] for r in rows}&{r["task"] for r in blocked}
        assert not {r["unit"] for r in rows}&{r["unit"] for r in blocked}
        selected=[]
        inventory["strata"]={}
        for n in range(3):
            members=[r for r in rows if sum(matches(r))==n]
            chosen=unique(members,16)
            selected.extend(chosen)
            inventory["strata"][str(n)]=dict(available=len(members),selected=len(chosen))
        selected.sort(key=lambda r:h(r["task"]))
        inventory["replication"]=digest(REP/"cohort.json")
    save_check(out/"cohort.json",save_inputs(work,out,selected,inventory))
    print(len(selected),"selected",inventory.get("strata",{}))


def exact_decisions(observed, eligible, failed, costs, meta, curve):
    ms=[curve[1024-eligible+k] if matched else v for matched,k,v in zip(observed,failed,costs,strict=True)]
    exact=time_choice(ms,meta,True,True)
    preference=int(observed[1]) if sum(observed)==1 else meta
    return ms,exact,preference


def freeze(out,work):
    scores=out/"h100-priors.npz"
    base=lock_history(scores,"h100",out,work)
    es=read_gzip(work/"episodes.json.gz")
    table,_=calibration()
    for e,r in zip(es,base["rows"],strict=True):
        assert r["task"]==e["task"]
        obs=matches(e)
        r["matches"]=obs
        ms,exact,pref=exact_decisions(obs,r["eligible"],r["failed"],r["forecasts"]["metadata"],r["choices"]["metadata"],table)
        r["forecasts"]["exact"]=ms
        r["choices"].update(exact=exact,repeat_preference=pref,newer=1)
    candidate="carry" if out==REP else "exact"
    if out==NEW:
        selected=unique([r for r in base["rows"] if any(r["matches"])],12)
        base["selected"]=[r["task"] for r in selected]
        base["overrides"]=sum(r["choices"]["exact"]!=r["choices"]["metadata"] for r in selected)
        base["qualifies"]=len(selected)>=6 and base["overrides"]>=4
    base["candidate"]=candidate
    _,fit=train_data()
    base["tau"]=fit["tau"]
    if base["qualifies"]:
        by={e["task"]:e for e in es}
        cases=[]
        controls=[]
        with np.load(scores) as arrays:
            for t in base["selected"]:
                e=by[t]
                case=timed_case(e)
                cases.append(case)
                if len(cases)==1:
                    for w in "AB":
                        controls.append(dict(task=t,worker=w,**e["views"][w+"2"],donor=case["donors"][w],
                                             scores=arrays[t+"/prior"+w].tolist()))
        save_gzip(work/"batch1.json.gz",dict(tau=fit["tau"],cases=cases,prior_controls=controls))
        base["batch_sha"]=digest(work/"batch1.json.gz")
    if out==NEW:
        records=[dict(task=e["task"],length=e["length"]-32,split="train",views=e["views"]) for e in es]
        # The existing measurement harness calls its all-five-view mode "train".
        # The scorer below treats the resulting target arrays solely as held-out outcomes.
        save_gzip(work/"reveal.json.gz",records)
        base["reveal_input"]=digest(work/"reveal.json.gz")
    save_check(out/"lock.json",base)
    print("cohort",len(es),"joint",sum(r["joint"] for r in base["rows"]),"timing roster",len(base["selected"]),
          "switches",base["overrides"],"qualifies",base["qualifies"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("replication","exact"))
    p.add_argument("stage",choices=("cohort","freeze"))
    a=p.parse_args()
    out,work=(REP,RW) if a.study=="replication" else (NEW,NW)
    (cohort if a.stage=="cohort" else freeze)(out,work)
