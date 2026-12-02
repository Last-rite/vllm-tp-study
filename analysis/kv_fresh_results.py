"""Audit completed single-H100 paired shards and evaluate precommitted worker placements."""
import argparse
from collections import Counter
from statistics import mean, median
import json

from analysis.kv_causal_tool_report import audit, export
from analysis.kv_causal_tools import read_gzip, digest
from analysis.kv_context_overlap import write
from analysis.kv_fresh_inputs import OUT, WORK
from analysis.kv_history_report import paired
from analysis.kv_paired_report import timing


def batch_rows(lock,b):
    name=b["name"].split(".")[0]
    ev=read_gzip(OUT/(name+"-evidence.json.gz"))
    sha={k:h for h,k in (line.split() for line in ev["input_sha256"])}
    assert sha["cases.json.gz"]==b["sha"]
    assert ev["complete"]==dict(requests=len(b["tasks"])+1,fixture_passed=True)
    assert set(ev["cases"])=={str(i) for i in range(len(b["tasks"])+1)}
    assert audit(ev["cases"]["0"]["checks"])
    assert len(ev["prior_controls"])==2 and all(c["equal_flags"] and c["task"]==b["tasks"][0] for c in ev["prior_controls"])
    by_id={r["task"]:r for r in lock["roster"]}
    rows=[]
    for i,task in enumerate(b["tasks"],1):
        case=ev["cases"][str(i)]; c=case["checks"]; r=by_id[task]
        assert task==c["request"] and c["group"]=="fresh_chronological"
        ok=audit(c,r["eligible"])
        assert ok==(case["times"] is not None)
        out=dict(task=task,job=ev["job"]["job"],passed=ok,covered=r["covered"],choices=r["choices"])
        rows.append(out)
        if not ok: continue
        meta,carry=(r["choices"][a] for a in ("metadata","carry"))
        timing_stats=timing(case["times"],meta,carry)
        d=c["workers"]
        service=[timing_stats["service_"+w+"_ms"] for w in "AB"]
        diff=[]
        for rep in range(8):
            v={q["donor"]:q["ms"] for q in case["times"] if q["rep"]==rep and q["pair"]=="AB"}
            diff.append(v["A"]-v["B"])
        out.update(ms=service,active=[len(d[w]["active"]) for w in "AB"],
                   stable_donor=(mean(diff[:4])*mean(diff[4:])>0),
                   aa_abs=timing_stats["aa_median_absolute_ms"],oracle_ms=timing_stats["crossfit_oracle_saved_ms"],
                   dense_greedy=[d[w]["greedy_matches_dense"] for w in "AB"],
                   dense_first=[d[w]["first_matches_dense"] for w in "AB"],
                   ref_greedy=[d[w]["greedy_match"] for w in "AB"],
                   max_error=max(q["max_logit_error"] for q in d.values()),
                   predicted={a:[r["predictions"][a][w]["rows"] for w in "AB"] for a in r["predictions"]},
                   direct_rows=r["direct_rows"])
    return rows


def contrast(rows,a,b):
    gains=[]; wins=ties=losses=switches=0
    for r in rows:
        x,y=(r["choices"][arm] for arm in (a,b))
        g=r["ms"][x]-r["ms"][y]
        gains.append(g)
        if x!=y:
            switches+=1
            wins+=int(g>0); losses+=int(g<0); ties+=int(g==0)
    reduced=[(sum(gains)-g)/(len(gains)-1) for g in gains] if len(gains)>1 else gains
    return dict(saved_ms=paired(gains),switches=switches,wins=wins,ties=ties,losses=losses,
                leave_one_out=[min(reduced),max(reduced)])


def summarize():
    lock=json.loads((OUT/"lock.json").read_text())
    rows=[r for b in lock["batches"] for r in batch_rows(lock,b)]
    assert [r["task"] for r in rows]==[r["task"] for r in lock["roster"]]
    timed=[r for r in rows if r["passed"]]
    assert len(timed)>1 and len({r["task"] for r in rows})==len(rows)
    arms=list(rows[0]["choices"]); base="metadata"
    summary={}
    for a in arms:
        inds=[r["choices"][a] for r in timed]
        summary[a]=dict(ms=mean(r["ms"][i] for r,i in zip(timed,inds)),
                        rows=mean(r["active"][i] for r,i in zip(timed,inds)),
                        faster_donor=sum(r["ms"][i]<r["ms"][1-i] for r,i in zip(timed,inds)),
                        dense_first=sum(r["dense_first"][i] for r,i in zip(timed,inds)),
                        dense_greedy=sum(r["dense_greedy"][i] for r,i in zip(timed,inds)))
        if a in ("carry","metadata","history","direct_carry"):
            errs=[abs(p-y) for r in timed for p,y in zip(r["direct_rows"] if a=="direct_carry" else r["predicted"][a],r["active"])]
            summary[a]["mae"]=mean(errs)
    comparisons={b+"_minus_"+a:contrast(timed,b,a) for b,a in
                 [(base,"carry"),(base,"history"),("legacy_metadata","carry"),("legacy_metadata","direct_carry"),
                  ("carry","history"),("direct_carry","carry"),("legacy_metadata",base)]}
    return dict(lock=digest(OUT/"lock.json"),attempted=len(rows),timed=len(timed),covered=sum(r["covered"] for r in rows),
                policies=summary,comparisons=comparisons,aa_noise_ms=mean(r["aa_abs"] for r in timed),
                split_oracle_ms=paired([r["oracle_ms"] for r in timed]),stable_donor_tasks=sum(r["stable_donor"] for r in timed),
                median_donor_gap_ms=median(abs(r["ms"][0]-r["ms"][1]) for r in timed),
                max_ref_error=max(r["max_error"] for r in timed),
                ref_greedy_matches=sum(sum(r["ref_greedy"]) for r in timed),tasks=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int)
    args=p.parse_args()
    if args.batch:
        name=f"batch{args.batch}"
        src=WORK/name
        job=(src/"job").read_text().strip()
        export(job,base=src,output=OUT/(name+"-evidence.json.gz"))
        lock=json.loads((OUT/"lock.json").read_text())
        rows=batch_rows(lock,lock["batches"][args.batch-1])
        print(name,"requests",len(rows),"timed",sum(r["passed"] for r in rows))
    else:
        report=summarize()
        write(OUT/"summary.json",report)
        print(json.dumps({k:v for k,v in report.items() if k!="tasks"},indent=2))
