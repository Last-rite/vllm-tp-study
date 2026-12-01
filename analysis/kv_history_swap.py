"""Within-family follow-up: switch the recurring prefix owner; keep the trained policies fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from analysis.kv_e1_probe import Probe, measure
from analysis.kv_history_sweep import digest, jsonlines, decision_record, SCENARIOS
from analysis.kv_history_report import paired


def target(ep, owner):
    base=ep["target"]
    context=ep["primes"][owner]
    start=context["start"]
    return dict(base,start=start,tokens=context["tokens"][:start]+base["tokens"][base["start"]:])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("assets","fresh","raw","out"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    fit=json.loads((a.out/"fits.json").read_text())
    eps=jsonlines(a.fresh)
    choices=[]
    for ep in eps:
        owner=1-"AB".index(ep["recurrent_prime_worker"])
        with np.load(a.raw/(ep["request"]+".prepare.npz")) as shard:
            rec=decision_record(ep,target(ep,owner),shard["prior"],fit,SCENARIOS["both"],[])
        choices.append({"family":ep["family"],"request":ep["request"],"owner":owner,"opposite":1-owner,**rec})
    cpath=a.out/"swap_choices.json"
    cpath.write_text(json.dumps(choices,sort_keys=True)+"\n")
    seal=digest(cpath)
    torch.set_num_threads(4)
    probe=Probe(a.assets)
    rows=[]
    for ep,c in zip(eps,choices,strict=True):
        prm=target(ep,c["owner"])
        f,attn=probe.signature(prm,ep["length"])
        with np.load(a.raw/(ep["request"]+".prepare.npz")) as shard:
            ds=torch.from_numpy(shard["donor"])
        scores=np.stack([measure(f,d,attn) for d in ds])
        active=(len(prm["tokens"])-(scores[:,:,0]<=fit["tau"]).sum(1)).tolist()
        rows.append(dict(c,active=active))
    if digest(cpath)!=seal:
        raise ValueError("swap choices changed")
    first=json.loads((a.out/"report.json").read_text())
    original={r["family"]:r for r in first["families"] if r["scenario"]=="both" and r["variant"]=="recurrent_new"}
    savings_dual=[]
    for r in rows:
        b=original[r["family"]]
        gain1=b["active"][b["public"]]-b["active"][b["selected"]]
        gain2=r["active"][r["chosen"]["public"]]-r["active"][r["chosen"][fit["selected"]]]
        savings_dual.append((gain1+gain2)/2)
    report={"choices_sha256":seal,"paired":rows,"both_assignments_family_savings":paired(savings_dual)}
    (a.out/"swap.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
