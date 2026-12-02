"""Evaluate fixed one- and two-observation policies after completed H100 acquisition."""
import json
from pathlib import Path

import numpy as np

from analysis.kv_chronological_history import OUT
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired


def summarize(folder):
    controls=json.loads((folder/"controls.json").read_text())
    assert controls["passed"] and controls["agreement"]>=.99 and len(controls["pairs"])==16
    choices=json.loads((folder/"choices.json").read_text())
    outcomes=json.loads((folder/"outcomes.json").read_text())
    tasks=json.loads((OUT/"pilot-manifest.json").read_text())["tasks"]
    assert len(set(tasks))==len(tasks)==40
    assert [r["task"] for r in choices]==[r["task"] for r in outcomes]==tasks
    measures=[]
    counts=dict(tasks=len(tasks),close=0,agree=0,close_and_agree=0,latest_switches=0,
                averaged_switches=0,reliable_switches=0,reliable_vs_latest_changes=0)
    for r,o in zip(choices,outcomes,strict=True):
        c=o["cost"]
        cost={arm:c[r[arm]] for arm in ("metadata","latest","averaged","reliable")}
        counts["close"]+=r["close"]
        counts["agree"]+=r["agreement"]
        counts["close_and_agree"]+=r["close"] and r["agreement"]
        for arm in ("latest","averaged","reliable"):
            counts[arm+"_switches"]+=r[arm]!=r["metadata"]
            assert r["close"] or r[arm]==r["metadata"]
        assert r["agreement"] or r["reliable"]==r["metadata"]
        counts["reliable_vs_latest_changes"]+=r["reliable"]!=r["latest"]
        measures.append(dict(reliable_vs_latest=cost["latest"]-cost["reliable"],
                             reliable_vs_meta=cost["metadata"]-cost["reliable"],
                             averaged_vs_meta=cost["metadata"]-cost["averaged"],
                             latest_vs_meta=cost["metadata"]-cost["latest"],
                             reliable_vs_random=sum(c)/2-cost["reliable"],
                             available=cost["metadata"]-min(c),worker_gap=abs(c[0]-c[1])))
    return dict(counts=counts,estimates={k:paired([m[k] for m in measures]) for k in measures[0]},
                signs={k:{s:int((np.sign([m[k] for m in measures])==sign).sum())
                          for s,sign in (("better",1),("tie",0),("worse",-1))} for k in measures[0]})


if __name__=="__main__":
    write(OUT/"pilot-results.json",summarize(OUT/"measured"))
