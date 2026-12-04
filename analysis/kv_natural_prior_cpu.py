"""Local, historical-views-only replication of the five-block failure-fraction probe."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from analysis.kv_e1_probe import Probe
from analysis.kv_natural_ambiguity import EARLY, MATCHED, OUT, WORK, digest, read, read_gzip, save_check

ASSETS=Path("../kv-e1-inputs")


def measure(probe,e):
    views=e["views"]
    assert e["split"]=="test" and set(views)=={"A","B","A2","B2"}
    cache={}
    def signature(v):
        key=(v["start"],tuple(v["tokens"]))
        if key not in cache:
            n=len(v["tokens"])
            assert v["start"]+e["length"]==n-32
            cache[key]=probe.signature(dict(v,question=list(range(n-32,n))),e["length"])
        return cache[key]
    scores={}
    for w in "AB":
        donor,_=signature(views[w])
        recent,att=signature(views[w+"2"])
        n,kv,_=recent.shape
        heads=att.shape[1]
        grouped=att.T.contiguous().reshape(kv,heads//kv,n).sum(1)
        scores[e["task"]+"/prior"+w]=((recent-donor).abs().sum(-1).T.mul(grouped).sum(0)/heads).numpy()
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("control","natural"))
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.stage=="control":
        path=Path("../kv-matched-tool-work/probe.json.gz")
        assert digest(path)==read(MATCHED/"cohort.json")["probe"]
        es=[e for e in read_gzip(path) if e["task"].endswith("/changed_B")]
        assert len(es)==6
    else:
        path=WORK/"probe.json.gz"
        assert digest(path)==read(OUT/"cohort.json")["probe"]
        es=read_gzip(path)
    probe=Probe(ASSETS)
    scores={}
    for i,e in enumerate(es):
        t=time.monotonic()
        scores.update(measure(probe,e))
        print(args.stage,i+1,len(es),e["task"],round(time.monotonic()-t,2),flush=True)
    if args.stage=="natural":
        dest=OUT/"cpu-priors.npz"
        if dest.exists():
            with np.load(dest) as prev:
                assert set(scores)==set(prev.files) and all(np.array_equal(v,prev[k]) for k,v in scores.items())
        else:
            np.savez_compressed(dest,**scores)
        return
    tau=read(EARLY/"input-manifest.json")["fit"]["tau"]
    rows=[]
    with np.load(MATCHED/"priors.npz") as ref:
        for e in es:
            counts=[]
            flags=0
            for w in "AB":
                k=e["task"]+"/prior"+w
                a=scores[k]>tau
                b=ref[k]>tau
                counts.append([int(a.sum()),int(b.sum())])
                flags+=int(np.count_nonzero(a!=b))
            rows.append(dict(task=e["task"],eligible=e["length"],counts_cpu_h100=counts,flags_differ=flags))
    save_check(OUT/"cpu-control.json",dict(rows=rows,torch=str(torch.__version__),cpu_threads=torch.get_num_threads(),
                                           historical_probe=digest(path),reference_scores=digest(MATCHED/"priors.npz")))
    print(rows)


if __name__=="__main__":
    main()
