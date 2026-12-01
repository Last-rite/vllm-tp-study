"""Join sealed choices with measured outcomes. Summaries are paired by independent family."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from analysis.kv_history_sweep import digest, jsonlines


def paired(values):
    x=np.array(values,dtype=float)
    boot=np.random.default_rng(20261202).choice(x,(10000,len(x)),replace=True).mean(1)
    return {"mean":float(x.mean()),"family_bootstrap_95":np.percentile(boot,[2.5,97.5]).tolist()}


def summarize(families,original=None):
    all_costs=np.array([f["active"] for f in families])
    base=np.array([f["public"] for f in families])
    chosen=np.array([f["selected"] for f in families])
    idx=np.arange(len(families))
    gain=all_costs[idx,base]-all_costs[idx,chosen]
    oracle=all_costs.min(1)
    result={"families":len(families),"baseline_rows":float(all_costs[idx,base].mean()),
            "selected_rows":float(all_costs[idx,chosen].mean()),
            "baseline_excess":float((all_costs[idx,base]-oracle).mean()),
            "selected_excess":float((all_costs[idx,chosen]-oracle).mean()),
            "mean_donor_gap":float(np.abs(all_costs[:,0]-all_costs[:,1]).mean()),
            "savings":paired(gain),"wins_ties_losses":[int((gain>0).sum()),int((gain==0).sum()),int((gain<0).sum())]}
    if original is not None:
        ref=dict(original)
        result["savings_change_vs_novel_new_both"]=paired([g-ref[f["family"]] for f,g in zip(families,gain,strict=True)])
    return result


def report(out):
    seal=json.loads((out/"seal.json").read_text())
    if digest(out/"predictions.jsonl")!=seal["predictions"] or digest(out/"fits.json")!=seal["fits"]:
        raise ValueError("frozen inputs changed")
    fit=json.loads((out/"fits.json").read_text())
    rows=jsonlines(out/"predictions.jsonl")
    groups=defaultdict(list)
    byarm=defaultdict(lambda: defaultdict(list))
    effects=defaultdict(dict)
    rawrows=[]
    for r in rows:
        with np.load(out/"observations"/f'{r["request"]}.targets.npz') as data:
            if str(data["seal"])!=digest(out/"seal.json"):
                raise ValueError("score shard does not match this freeze")
            scores=data[r["variant"]][:,:,0]
        for sc,rec in r["scenarios"].items():
            k=rec["counts"]
            active=[r["tokens"]-int((ss[:n]<=seal["tau"]).sum()) for ss,n in zip(scores,k,strict=True)]
            choices=rec["chosen"]
            win=choices[seal["selected"]]
            base=choices["public"]
            result={"family":r["family"],"request":r["request"],"variant":r["variant"],"scenario":sc,
                    "active":active,"public":base,"selected":win}
            key=r["variant"]+"/"+sc
            rawrows.append(result)
            groups[key].append(result)
            effects[key][r["family"]]=active[base]-active[win]
            if sc=="both":
                for arm,c in choices.items():
                    byarm[arm][r["variant"]].append(active[c]-min(active))
    ref=effects["novel_new/both"]
    settings={key:summarize(fams,ref.items()) for key,fams in groups.items()}
    ranking=[]
    for val in fit["ranking"]:
        arm=val["arm"]
        ranking.append(dict(val, fresh_excess={variant:float(np.mean(x)) for variant,x in byarm[arm].items()}))
    # Average a family's two orientations before any interval on a condition.
    balanced={}
    for variant in byarm["public"]:
        for name,left,right in (("one_history","A_only","B_only"),("90pct","A90","B90"),("75pct","A75","B75")):
            a,b=(effects[variant+"/"+side] for side in (left,right))
            balanced[variant+"/"+name]=paired([(a[f]+b[f])/2 for f in a])
    return {"primary_arm":seal["selected"],"settings":settings,"balanced":balanced,
            "families":rawrows},ranking


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result,ranking=report(a.out)
    (a.out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (a.out/"sweep.json").write_text(json.dumps(ranking,indent=2,allow_nan=False)+"\n")
