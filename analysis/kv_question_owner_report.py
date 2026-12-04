"""Paired article-level costs and worker preferences for the question-owner crossover."""
from collections import defaultdict
import json

import numpy as np

from analysis.kv_history_report import paired
from analysis.kv_question_owner import OUT, digest, verify_seal, write


def summarize(rows,n):
    groups=defaultdict(list)
    for r in rows:
        groups[r["family"]].append(r)
    assert len({len(v) for v in groups.values()})==1
    family={}
    for fam,rr in groups.items():
        cost={m:float(np.mean([r["active"][r["chosen"][m]] for r in rr])) for m in rr[0]["chosen"]}
        result={"oracle":float(np.mean([min(r["active"]) for r in rr]))}
        for curriculum in ("new_only","mixed"):
            base,extra=(f"{curriculum}_{a}_{n}" for a in ("exact","exact_l1"))
            result[curriculum+"_meta"]=cost[base]
            result[curriculum+"_l1"]=cost[extra]
            result[curriculum+"_gain"]=cost[base]-cost[extra]
        for arm in ("meta","l1"):
            result["saved_"+arm]=result["new_only_"+arm]-result["mixed_"+arm]
        result["gain_change"]=result["mixed_gain"]-result["new_only_gain"]
        family[fam]=result
    estimates={name:paired([v[name] for v in family.values()]) for name in next(iter(family.values()))}
    repeats=[r for r in rows if r["relation"]!="new"]
    preferences={}
    for curriculum in ("new_only","mixed"):
        for arm in ("exact","exact_l1"):
            key=f"{curriculum}_{arm}_{n}"
            preferences[key]=sum(r["chosen"][key]==(r["owner"] if r["relation"]=="same" else 1-r["owner"]) for r in repeats)
    changes = {"switched": 0, "fewer_rows": 0, "more_rows": 0, "equal_cost_switches": 0}
    for r in rows:
        before = r["chosen"][f"new_only_exact_l1_{n}"]
        after = r["chosen"][f"mixed_exact_l1_{n}"]
        if before != after:
            changes["switched"] += 1
            saving = r["active"][before] - r["active"][after]
            key = "fewer_rows" if saving > 0 else "more_rows" if saving < 0 else "equal_cost_switches"
            changes[key] += 1
    return dict(family=family,estimates=estimates,to_question_owner=preferences,repeats=len(repeats),
                l1_training_choice_changes=changes)


def report():
    seal=json.loads((OUT/"seal.json").read_text())
    verify_seal(seal)
    tau=json.loads((OUT/"fits.json").read_text())["tau"]
    rows=json.loads((OUT/"choices.json").read_text())
    split = json.loads((OUT/"split.json").read_text())
    families = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    assert len(families) == 16 and set(families) == set(split["holdout"])
    assert not set(families).intersection(split["train"])
    expected = {(owner, relation) for owner in (0, 1) for relation in ("new", "same", "opposite")}
    for cases in families.values():
        assert len(cases) == 6 and {(r["owner"], r["relation"]) for r in cases} == expected
    for r in rows:
        with np.load(OUT/"observations"/(r["request"]+".npz")) as data:
            assert str(data["binding"])==digest(OUT/"seal.json")
            s=data[r["token_id"]]
            assert s.shape[0]==2 and np.isfinite(s).all()
            r["active"]=(r["tokens"]-(s<=tau).sum(1)).tolist()
    groups={}
    for n in (8,16):
        by_rel={rel:summarize([r for r in rows if r["relation"]==rel],n) for rel in ("new","same","opposite")}
        by_rel["repeated"]=summarize([r for r in rows if r["relation"]!="new"],n)
        same=by_rel["same"]["family"]
        opp=by_rel["opposite"]["family"]
        by_rel["same_minus_opposite_training_effect"]=paired([s["saved_l1"]-opp[f]["saved_l1"] for f,s in same.items()])
        groups[n]=by_rel
    return dict(results=groups,measurements=rows)


if __name__=="__main__":
    write(OUT/"report.json",report())
