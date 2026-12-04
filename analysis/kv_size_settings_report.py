"""Summarize the crossed input settings and condition differences paired by article."""
from collections import defaultdict
import json
import numpy as np

from analysis.kv_context_overlap import DOSES, write
from analysis.kv_history_report import paired
from analysis.kv_history_sweep import digest
from analysis.kv_size_input_settings import OUT, ORIGINAL
from analysis.kv_training_size_inputs import SIZES
from analysis.kv_training_size_report import summarize


def statistics(cells, terms):
    """Linear contrast of within-article L1 savings across specified conditions."""
    stats = {}
    for n in SIZES:
        first = cells[terms[0][0]]["sizes"][n]["family_gains"]
        values = []
        for family in first:
            values.append(sum(weight*cells[cell]["sizes"][n]["family_gains"][family] for cell,weight in terms))
        stats[n] = paired(values)
    return stats


def analyze(rows):
    cells = {}
    contrasts = {}
    for q in ("new","repeat"):
        standard = [r for r in rows if r["question"]==q and r["kind"]=="standard"]
        extended = [r for r in rows if r["question"]==q and r["kind"]=="extended"]
        assert (len(standard),len(extended))==(160,16)
        cells[q+"_all"]=summarize(standard)
        cells[q+"_extended"]=summarize(extended)
        for k in DOSES:
            key = f"{q}_{k}"
            group = [r for r in standard if r["k"]==k]
            assert len(group)==32
            cells[key]=summarize(group)
            for side in ("near","far"):
                cells[key+"_"+side]=summarize([r for r in group if r["side"]==side])
            contrasts[key+"_near_minus_far"]=statistics(cells,[(key+"_near",1),(key+"_far",-1)])
        for name,condition in (("full",q+"_40"),("extended",q+"_extended")):
            contrasts[q+"_"+name+"_minus_novel"]=statistics(cells,[(condition,1),(q+"_0",-1)])
    for key in ("all","extended",*map(str,DOSES)):
        contrasts["repeat_minus_new_"+key]=statistics(cells,[("repeat_"+key,1),("new_"+key,-1)])
    contrasts["recurrence_by_question"]=statistics(cells,[("repeat_40",1),("repeat_0",-1),("new_40",-1),("new_0",1)])
    return dict(cells=cells,paired_changes=contrasts,measurements=rows)


def report():
    seal=json.loads((OUT/"seal.json").read_text())
    inputs=seal["inputs"]
    assert digest(ORIGINAL/"fits.json")==inputs["fits"] and digest(ORIGINAL/"seal.json")==inputs["old_seal"]
    assert digest(OUT/"choices.json")==seal["choices"] and digest(OUT/"protocol.md")==inputs["protocol"]
    tau=json.loads((ORIGINAL/"fits.json").read_text())["tau"]
    rows=json.loads((OUT/"choices.json").read_text())
    families=defaultdict(list)
    for r in rows:
        families[r["request"]].append(r)
    assert len(families)==16
    gate_counts=defaultdict(lambda: [0,0,0,0,0])
    for req,rr in families.items():
        gates={}
        for archive, folder, seal_path in ((True,ORIGINAL,ORIGINAL/"seal.json"),(False,OUT,OUT/"seal.json")):
            with np.load(folder/"observations"/(req+".npz")) as data:
                assert str(data["seal"])==digest(seal_path)
                entries=[r for r in rr if r["archived"]==archive]
                assert {r["token_id"] for r in entries}==set(data.files)-{"seal"}
                for r in entries:
                    gate=data[r["token_id"]]<=tau
                    gates[r["token_id"]]=gate
                    r["active"]=(r["tokens"]-gate.sum(1)).tolist()
        by_prompt={(r["kind"],r["k"],r["side"],r["question"]):r for r in rr}
        for kind,k,side,q in by_prompt:
            if q!="new" or (side=="far" and k in (0,40)):
                continue
            new=by_prompt[kind,k,side,"new"]
            repeat=by_prompt[kind,k,side,"repeat"]
            a,b=gates[new["token_id"]],gates[repeat["token_id"]]
            label="extended" if kind=="extended" else str(k)
            counts=gate_counts[label]
            counts[0]+=int((a!=b).sum())
            counts[1]+=a.size
            diff_a=new["active"][0]-new["active"][1]
            diff_b=repeat["active"][0]-repeat["active"][1]
            counts[2]+=int(diff_a*diff_b<0)
            counts[3]+=int((diff_a==0)!=(diff_b==0))
            counts[4]+=1
    result=analyze(rows)
    owner={r["request"]:r["owner"] for r in json.loads((ORIGINAL/"choices.json").read_text())}
    repeated={r["token_id"]:r for r in rows if r["question"]=="repeat"}.values()
    result["repeated_question_placements"]={}
    for n in SIZES:
        a,b=f"exact_{n}",f"exact_l1_{n}"
        result["repeated_question_placements"][n]=dict(
            distinct=len(repeated), different=sum(r["chosen"][a]!=r["chosen"][b] for r in repeated),
            metadata_to_question_owner=sum(r["chosen"][a]==1-owner[r["request"]] for r in repeated),
            l1_to_question_owner=sum(r["chosen"][b]==1-owner[r["request"]] for r in repeated))
    result["changing_only_question"]={label:dict(zip(
        ("gate_flips","donor_rows","strict_best_donor_reversals","tie_transitions","prompt_pairs"),counts,strict=True))
        for label,counts in gate_counts.items()}
    return result


if __name__=="__main__":
    result=report()
    old=json.loads((ORIGINAL/"report.json").read_text())
    for k in DOSES:
        for n in SIZES:
            assert result["cells"][f"new_{k}"]["sizes"][n]==old["by_dose"][str(k)]["sizes"][str(n)]
    write(OUT/"report.json",result)
