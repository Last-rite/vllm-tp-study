"""Freeze a dense development time grid and an independent chronological SWE test roster."""
import gzip
import json
from pathlib import Path

from analysis.kv_causal_tools import (OUT as OLD, OLD as PILOT, WORK as SOURCE, LATEST,
                                      N44, read_gzip, save_gzip, select, digest)
from analysis.kv_context_overlap import write

OUT=Path("results/kv/fresh_time_routing")
WORK=Path("../kv-fresh-time-work")


def timed_case(e,w=None):
    z=e["views"]["Z"]
    n=len(z["tokens"])
    end=n-32
    donors={a:dict(e["views"][a],generation=e["task"]+"-"+a) for a in (w or "AB")}
    return dict(request=e["task"],group="fresh_chronological",tokens=z["tokens"],matched=list(range(z["start"],end)),
                mandatory=list(range(end,n)),anchors=list(range(end,n)),donors=donors)


def calibration():
    cohort=json.loads((OLD/"cohort.json").read_text())
    assert digest(SOURCE/"roster.json.gz")==cohort["roster_sha"]
    train=read_gzip(SOURCE/"roster.json.gz")["train"]
    eligible=sorted((e for e in train if all(len(e["views"][s]["tokens"])==1024 for s in ("A","B","Z"))),
                    key=lambda e:(-e["length"],e["task"]))[:2]
    low=1024-min(e["length"]-32 for e in eligible)
    dev=list(range(low,1025))
    val=sorted({low,1024,*range(low,1025,8),*(k for k in dev if k%32 in (0,1,31))})
    cases=[]
    for e,w,g,split in zip(eligible,"AB",(dev,val),("development","validation"),strict=True):
        cases.append(dict(timed_case(e,w),worker=w,split=split,grid=g,repetitions=3))
    save_gzip(WORK/"grid.json.gz",cases)
    write(OUT/"grid-input.json",dict(inputs=digest(WORK/"grid.json.gz"),minimum=low,
          tasks=[e["task"] for e in eligible],validation_counts=val))
    print("Development/validation grid sizes",len(dev),len(val))


def roster():
    prev=json.loads((OLD/"cohort.json").read_text())
    pilot=json.loads((PILOT/"report.json").read_text())["roster"]
    previous=prev["train"]+prev["test"]+pilot
    blocked={e["task"] for e in previous}
    used={e["unit"] for e in previous}
    with gzip.open(N44,"rt") as f:
        blocked.update(json.loads(line)["family"] for line in f)
    tasks=select(2,32,blocked,used)
    if len(tasks)<32:
        tasks.extend(select(3,32-len(tasks),blocked|{e["task"] for e in tasks},used))
    assert tasks and len({e["task"] for e in tasks})==len({e["unit"] for e in tasks})==len(tasks)
    assert not blocked & {e["task"] for e in tasks}
    assert not {e["unit"] for e in previous}&{e["unit"] for e in tasks}
    probe=[]
    for e in tasks:
        views=e["views"]
        unit=views["Z"]["tokens"][views["Z"]["start"]:]
        assert all(v["tokens"][v["start"]:]==unit for v in views.values())
        assert len({tuple(v["tokens"][:v["start"]]) for v in views.values()})==7
        assert len(unit)==e["length"] and e["positions"]==sorted(set(e["positions"]))
        probe.append(dict(task=e["task"],split="test",length=len(unit)-32,views={s:views[s] for s in LATEST}))
    save_gzip(WORK/"probe.json.gz",probe)
    save_gzip(WORK/"episodes.json.gz",tasks)
    write(OUT/"cohort.json",dict(probe=digest(WORK/"probe.json.gz"),episodes=digest(WORK/"episodes.json.gz"),
          protocol=digest(OUT/"protocol.md"),roster=[{k:v for k,v in e.items() if k!="views"} for e in tasks]))
    print("Frozen new tasks",len(tasks))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["grid","roster"])
    {"grid":calibration,"roster":roster}[p.parse_args().stage]()
