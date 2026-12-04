"""Audit the final policy lock, then pool the independently measured placement pairs."""
import argparse
from statistics import mean, median

import numpy as np

from analysis.kv_causal_tool_report import export
from analysis.kv_final_confirmation import OUT,WORK,MASK
from analysis.kv_fresh_policy import time_choice
from analysis.kv_fresh_results import contrast
from analysis.kv_replication_results import hashes, timed
from analysis.kv_replication_series import DISC,digest,read,save_check,calibration


def results(should_export=False):
    lock=read(OUT/"lock.json")
    cohort=read(OUT/"cohort.json")
    sample=lock["rows"]
    assert lock["cohort"]==digest(OUT/"cohort.json") and cohort["protocol"]==digest(OUT/"protocol.md")
    assert digest(OUT/"h100-priors.npz")==lock["scores"]==hashes(OUT/"probe-output-sha256")["h100-priors.npz"]
    h=hashes(OUT/"probe-input-sha256")
    base=hashes(DISC/"probe-input-sha256")
    assert h["probe.json.gz"]==cohort["probe"] and all(h[k]==base[k] for k in base if k!="probe.json.gz")
    assert lock["executor_result"]==digest(MASK/"summary.json") and not lock["replay_enabled"]
    assert lock["discount_ms"]==0 and not read(MASK/"summary.json")["passes"]
    assert len({r["repo"] for r in sample})==len({r["unit"] for r in sample})==len(sample)
    curve,_=calibration()
    with np.load(OUT/"h100-priors.npz") as prior:
        assert set(prior.files)=={r["task"]+"/prior"+w for r in sample for w in "AB"}
        for c,r in zip(cohort["roster"],sample,strict=True):
            assert c["task"]==r["task"] and any(r["matches"])
            failed=[int((prior[r["task"]+"/prior"+w]>lock["tau"]).sum()) for w in "AB"]
            assert r["failed"]==failed
            ms=[curve[1024-r["eligible"]+failed[i]] if z else c["metadata_ms"][i] for i,z in enumerate(r["matches"])]
            ch=r["choices"]
            assert np.allclose(r["forecasts"]["exact"],ms,rtol=0,atol=1e-10)
            assert ch["exact"]==time_choice(ms,ch["metadata"],True,True)
            assert ch["repeat_recent"]==int(r["matches"][1])
    switches=sum(r["choices"]["repeat_recent"]!=r["choices"]["exact"] for r in sample)
    assert lock["overrides"]==switches and lock["qualifies"]==(len(sample)>=8 and switches>=4)
    report=dict(lock=digest(OUT/"lock.json"),families=len(sample),switches=switches,timed=lock["qualifies"])
    if not report["timed"]:
        return report
    rows=[]
    for b in lock["batches"]:
        src=WORK/b["name"]
        if should_export:
            export((src/"job").read_text().strip(),base=src,output=OUT/(b["name"]+"-evidence.json.gz"))
        part=timed(OUT,dict(lock,selected=b["tasks"],batch_sha=b["sha"]),b["name"])
        rows.extend(part["rows"])
    assert [r["task"] for r in rows]==lock["selected"]
    comp={k:contrast(rows,k,"exact") for k in rows[0]["choices"] if k!="exact"}
    primary=comp["repeat_recent"]
    noise=mean(r["aa_ms"] for r in rows)
    strata={}
    for i in (1,2):
        rs=[r for r in rows if r["exact_matches"]==i]
        if rs:
            strata[str(i)]=dict(n=len(rs),vs_primary=contrast(rs,"repeat_recent","exact"),vs_metadata=contrast(rs,"metadata","exact"))
    diagnostic={}
    by={r["task"]:r for r in sample}
    for r in rows:
        observed=r["ms"][0]-r["ms"][1]
        c=by[r["task"]]
        r["measured_gap_ms"]=observed
        r["lookup_gap_at_true_counts_ms"]=curve[r["active"][0]]-curve[r["active"][1]]
        r["estimated_gap_ms"]={k:ms[0]-ms[1] for k,ms in c["forecasts"].items()}
    for number in (1,2):
        subset=[r for r in rows if r["exact_matches"]==number]
        if subset:
            diagnostic[str(number)]=dict(n=len(subset),median_absolute_gap_ms=median(abs(r["measured_gap_ms"]) for r in subset),
                gap_mae_ms={k:mean(abs(r["estimated_gap_ms"][k]-r["measured_gap_ms"]) for r in subset)
                            for k in ("metadata","carry","exact")},
                realized_count_curve_gap_mae_ms=mean(abs(r["lookup_gap_at_true_counts_ms"]-r["measured_gap_ms"]) for r in subset))
    report["gap_diagnostic"]=diagnostic
    report.update(rows=rows,strata=strata,vs_candidate=comp,primary=primary,noise_ms=noise,
                  passes=primary["saved_ms"]["family_bootstrap_95"][0]>noise and primary["leave_one_out"][0]>0,
                  arm_ms={k:mean(r["ms"][r["choices"][k]] for r in rows) for k in rows[0]["choices"]},
                  ref_matches=sum(sum(r["matched_ref"]) for r in rows),dense_first=sum(sum(r["dense_first"]) for r in rows),
                  dense_continuation=sum(sum(r["dense_greedy"]) for r in rows),max_ref_error=max(r["max_ref_error"] for r in rows))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",action="store_true")
    a=p.parse_args()
    r=results(a.export)
    save_check(OUT/"summary.json",r)
    print({k:r[k] for k in ("families","switches","timed","primary","noise_ms","passes") if k in r})
