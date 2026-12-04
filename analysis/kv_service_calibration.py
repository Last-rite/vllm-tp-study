"""Prepare disjoint development prompts and score transfer of active-count timing curves."""
import argparse
import json
import random
from statistics import median

import numpy as np
from pathlib import Path

from analysis.kv_causal_tools import read_gzip, save_gzip
from analysis.kv_context_overlap import write
from analysis.kv_history_sweep import digest

OUT = Path("results/kv/service_calibration")
WORK = Path("../kv-service-calibration-work")
LENGTHS = (512,768,1024)
GAPS = (192,128,64)


def prepare():
    source = Path("../kv-tool-timing-work/roster.json.gz")
    manifest = json.loads(Path("results/kv/causal_tool_timing/cohort.json").read_text())
    assert digest(source) == manifest["roster_sha"]
    chosen = [e for e in read_gzip(source)["train"] if 288<=e["length"]<=480 and
              all(len(e["views"][w]["tokens"])>=1024 for w in ("A","B","Z"))][:2]
    assert len(chosen)==2
    cases = []
    for index,(e,w) in enumerate(zip(chosen,"AB",strict=True)):
        for n in LENGTHS:
            start = n-e["length"]
            target, donor = (e["views"][s]["tokens"][-n:] for s in ("Z",w))
            assert target[start:]==donor[start:] and len(target)==len(donor)==n
            case = dict(request=e["task"],worker=w,split=("development","validation")[index],
                        tokens=target,matched=list(range(start,n-32)),anchors=list(range(n-32,n)),
                        mandatory=list(range(n-32,n)),donors={w:dict(tokens=donor,start=start)})
            assert n-len(case["matched"])<=n-max(GAPS)-2
            cases.append(case)
    save_gzip(WORK/"cases.json.gz",cases)
    write(OUT/"inputs.json",dict(source_sha=digest(source),cases_sha=digest(WORK/"cases.json.gz"),
                                 protocol_sha=digest(OUT/"protocol.md"),tasks=[e["task"] for e in chosen]))
    print("Frozen tasks:",[e["task"] for e in chosen])


def summarize():
    raw = json.loads((OUT/"samples.json").read_text())
    manifest = json.loads((OUT/"inputs.json").read_text())
    per_task = {}
    for group in raw["groups"]:
        split, n = group["split"], group["n"]
        assert group["task"] == manifest["tasks"][int(split=="validation")]
        assert group["worker"] == ("A" if split=="development" else "B")
        counts = [n-gap+off for gap in GAPS for off in range(-2,3)]
        blocks = group["samples"]
        assert len(blocks)==6*len(counts) and (split,n) not in per_task
        for rep in range(6):
            order = counts.copy()
            random.Random(8649+n+rep//2).shuffle(order)
            if rep%2:
                order.reverse()
            assert [k for r,k,ms in blocks if r==rep] == order
        assert all(ms>0 for _,_,ms in blocks)
        per_task[split,n] = {k:median(ms for _,c,ms in blocks if c==k) for k in counts}
    assert len(per_task)==6
    contrasts = []
    for n in LENGTHS:
        dev,val = (per_task[s,n] for s in ("development","validation"))
        slope = float(np.polyfit(list(dev),list(dev.values()),1)[0])
        for gap in GAPS:
            center = n-gap
            for k in range(center-1,center+3):
                y = val[k]-val[k-1]
                lookup = dev[k]-dev[k-1]
                contrasts.append(dict(n=n,k=k,center=center,observed=y,lookup=lookup,line=slope,
                                      lookup_error=abs(y-lookup),line_error=abs(y-slope)))
    errors = {str(n):{m:float(np.mean([c[m+"_error"] for c in contrasts if n=="all" or c["n"]==n]))
                      for m in ("lookup","line")} for n in (*LENGTHS,"all")}
    return dict(job=raw["job"],gpu=raw["gpu"],contrasts=contrasts,mae_ms=errors)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","report"))
    if p.parse_args().stage=="prepare":
        prepare()
    else:
        result=summarize()
        write(OUT/"summary.json",result)
        print(result["mae_ms"])
