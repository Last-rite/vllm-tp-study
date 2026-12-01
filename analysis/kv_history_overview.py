"""Create the family-level source for the summary and its request-setting plot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.kv_history_report import paired
from analysis.kv_history_sweep import jsonlines


def overview(out):
    report=json.loads((out/"report.json").read_text())
    ranks=json.loads((out/"sweep.json").read_text())
    pre=json.loads((out/"predispatch.json").read_text())
    primary=[r for r in report["families"] if (r["variant"],r["scenario"])==("novel_new","both")]
    slices={}
    for key,threshold in pre["thresholds"].items():
        sides={}
        for comparator in ("above","at_or_below"):
            use=[r for r in primary if (pre["fresh"][r["family"]][key]>threshold)==(comparator=="above")]
            gain=[r["active"][r["public"]]-r["active"][r["selected"]] for r in use]
            sides[comparator]={"n":len(use),"savings":paired(gain) if gain else None}
        slices[key]={"cutoff":threshold,"groups":sides}
    reference=report["settings"]["novel_new/both"]["baseline_excess"]
    fresh=np.array([r["fresh_excess"]["novel_new"] for r in ranks])
    preds=jsonlines(out/"predictions.jsonl")
    choice_sets=defaultdict(set)
    for r in ranks:
        for variant in ("novel_new","recurrent_new","extended_new"):
            choice_sets[variant].add(tuple(row["scenarios"]["both"]["chosen"][r["arm"]]
                                     for row in preds if row["variant"]==variant))
    # Direct paired change within each family for the two crossed request factors.
    effects=defaultdict(dict)
    for r in report["families"]:
        if r["scenario"]=="both":
            effects[r["variant"]][r["family"]]=r["active"][r["public"]]-r["active"][r["selected"]]
    def contrast(pairs):
        values=[np.mean([effects[a][f]-effects[b][f] for a,b in pairs]) for f in effects["novel_new"]]
        return paired(values)
    contrasts={c+"_vs_novel":contrast([(c+"_"+q,"novel_"+q) for q in ("new","repeat")])
               for c in ("recurrent","extended")}
    contrasts["repeat_vs_new"]=contrast([(p+"_repeat",p+"_new") for p in ("novel","recurrent","extended")])
    arms = ("public","cold","bit/none","margin/none","logscore/none","l1/none",
            "mse/none","concentration/none","neighbors/none","l1+mse/none","margin+mse/q")
    actual = {(r["family"],r["variant"]):r["active"] for r in report["families"] if r["scenario"]=="both"}
    arm_examples = {}
    for arm in arms:
        arm_examples[arm] = {}
        for variant in effects:
            gains=[]
            for row in preds:
                if row["variant"]!=variant:
                    continue
                active=actual[row["family"],variant]
                choice=row["scenarios"]["both"]["chosen"]
                gains.append(active[choice["public"]]-active[choice[arm]])
            arm_examples[arm][variant]=paired(gains)
    question_controls={}
    tau=json.loads((out/"seal.json").read_text())["tau"]
    for prefix in ("novel","recurrent","extended"):
        changed=total=0
        max_mse_delta=max_l1_delta=0.
        for shard in sorted((out/"observations").glob("*.targets.npz")):
            with np.load(shard) as data:
                new,repeat=data[prefix+"_new"],data[prefix+"_repeat"]
                max_mse_delta=max(max_mse_delta, float(np.abs(new[:,:,1]-repeat[:,:,1]).max()))
                max_l1_delta=max(max_l1_delta, float(np.abs(new[:,:,2]-repeat[:,:,2]).max()))
                changed+=int(((new[:,:,0]<=tau)!=(repeat[:,:,0]<=tau)).sum())
                total+=new[:,:,0].size
        question_controls[prefix]={"max_mse_delta":max_mse_delta,"max_l1_delta":max_l1_delta,
                                  "gate_flips":changed,"eligible_donor_rows":total}
    return {"descriptive_comparators":arm_examples,"question_controls":question_controls,"prior_slices":slices,"paired_factor_contrasts":contrasts,
            "models_beating_tying_losing_to_public_on_primary":[int((fresh<reference).sum()),
                          int((fresh==reference).sum()),int((fresh>reference).sum())],
            "different_eight_family_choice_patterns":{k:len(v) for k,v in choice_sets.items()},
            "validation_tied_minimum":sum(r["val_excess"]==ranks[0]["val_excess"] for r in ranks)}


def plot(out):
    report=json.loads((out/"report.json").read_text())
    fig,ax=plt.subplots(figsize=(7,3.7),layout="constrained")
    for idx,(prefix,label) in enumerate((("novel","New prefix"),("recurrent","Earlier verifier prefix"),
                                         ("extended","128 extra prefix tokens"))):
        for q,offset,color,marker in (("new",-.1,"#135681","o"),("repeat",.1,"#a24019","D")):
            r=report["settings"][prefix+"_"+q+"/both"]["savings"]
            y=idx+offset
            ax.plot(r["family_bootstrap_95"],[y,y],color=color)
            ax.scatter(r["mean"],y,color=color,marker=marker,
                       label=("New question" if q=="new" else "Repeated question") if idx==0 else None)
    ax.set_yticks(range(3),["New prefix","Earlier verifier prefix","128 extra prefix tokens"])
    ax.invert_yaxis()
    ax.axvline(0,color="#777777",linewidth=1,linestyle="--")
    ax.set_xlabel("Active rows saved per request versus metadata (mean and 95% interval)")
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.20),ncol=2)
    ax.spines[["top","right"]].set_visible(False)
    fig.savefig(out/"request_settings.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    (a.out/"overview.json").write_text(json.dumps(overview(a.out),indent=2)+"\n")
    plot(a.out)
