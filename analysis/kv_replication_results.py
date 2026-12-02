"""Audit replicated decisions, independently timed routes, and post-lock target masks."""
import argparse
from collections import defaultdict
from statistics import mean, median

import numpy as np

from analysis.kv_causal_tool_report import audit, export
from analysis.kv_fresh_results import contrast
from analysis.kv_history_report import paired
from analysis.kv_paired_report import timing
from analysis.kv_replication_series import (DISC, REP, NEW, RW, NW, calibration, digest, exact_decisions,
                                          read, read_gzip, save_check, unique)


def hashes(path):
    return {n:s for s,n in map(str.split,path.read_text().splitlines())}


def locked(out):
    lock=read(out/"lock.json")
    cohort=read(out/"cohort.json")
    assert digest(out/"cohort.json")==lock["cohort"] and digest(out/"protocol.md")==cohort["protocol"]
    assert lock["scores"]==digest(out/"h100-priors.npz")==hashes(out/"probe-output-sha256")["h100-priors.npz"]
    hh=hashes(out/"probe-input-sha256")
    baseline=hashes(DISC/"probe-input-sha256")
    assert hh.keys()==baseline.keys() and all(v==baseline[k] for k,v in hh.items() if k!="probe.json.gz")
    assert hh["probe.json.gz"]==cohort["probe"]
    curve,_=calibration()
    rows=lock["rows"]
    with np.load(out/"h100-priors.npz") as arr:
        assert set(arr.files)=={r["task"]+"/prior"+w for r in rows for w in "AB"}
        for r,c in zip(rows,cohort["roster"],strict=True):
            assert r["task"]==c["task"] and abs(c["suffix"][0]-c["suffix"][1])<=16
            assert np.allclose(r["forecasts"]["metadata"],c["metadata_ms"],atol=1e-10,rtol=0)
            assert abs(np.diff(c["metadata_ms"])[0])<=.5
            failed=[int((arr[r["task"]+"/prior"+w]>lock["tau"]).sum()) for w in "AB"]
            assert r["failed"]==failed and r["joint"]==(10*abs(failed[0]-failed[1])>=r["eligible"])
            costs,ex,pref=exact_decisions(r["matches"],r["eligible"],failed,c["metadata_ms"],r["choices"]["metadata"],curve)
            assert np.allclose(costs,r["forecasts"]["exact"],rtol=0,atol=1e-10) and (ex,pref,1)==tuple(r["choices"][k] for k in ("exact","repeat_preference","newer"))
    selected=unique([r for r in rows if (r["joint"] if out==REP else any(r["matches"]))],12)
    assert [r["task"] for r in selected]==lock["selected"]
    switches=sum(r["choices"][lock["candidate"]]!=r["choices"]["metadata"] for r in selected)
    assert switches==lock["overrides"] and lock["qualifies"]==(len(selected)>=6 and switches>=4)
    return lock


def timed(out,lock,batch_name="batch1"):
    ev=read_gzip(out/(batch_name+"-evidence.json.gz"))
    inp={n:s for s,n in map(str.split,ev["input_sha256"])}
    ref=hashes(DISC.parent/"fresh_time_routing"/"batch1-input-sha256")
    assert inp.keys()==ref.keys() and all(v==ref[k] for k,v in inp.items() if k!="cases.json.gz")
    assert inp["cases.json.gz"]==lock["batch_sha"] and "H100" in ev["job"]["gpu"] and ev["job"]["tau"]==lock["tau"]
    assert audit(ev["cases"]["0"]["checks"]) and ev["complete"]==dict(fixture_passed=True,requests=len(lock["selected"])+1)
    assert len(ev["prior_controls"])==2 and all(c["equal_flags"] and c["task"]==lock["selected"][0] for c in ev["prior_controls"])
    by={r["task"]:r for r in lock["rows"]}
    rows=[]
    for i,t in enumerate(lock["selected"],1):
        r=by[t]
        raw=ev["cases"][str(i)]
        c=raw["checks"]
        assert c["request"]==t and audit(c,r["eligible"])
        workers=c["workers"]
        ch=r["choices"]
        ts=timing(raw["times"],ch["metadata"],ch[lock["candidate"]])
        ms=[ts["service_A_ms"],ts["service_B_ms"]]
        active=[len(workers[w]["active"]) for w in "AB"]
        for observed,n,k in zip(r["matches"],active,r["failed"],strict=True):
            if observed:
                assert n==1024-r["eligible"]+k
        rows.append(dict(task=t,choices=ch,exact_matches=sum(r["matches"]),ms=ms,active=active,
                         aa_ms=ts["aa_median_absolute_ms"],oracle_ms=ts["crossfit_oracle_saved_ms"],
                         matched_ref=[workers[w]["greedy_match"] for w in "AB"],
                         dense_first=[workers[w]["first_matches_dense"] for w in "AB"],
                         dense_greedy=[workers[w]["greedy_matches_dense"] for w in "AB"],
                         max_ref_error=max(workers[w]["max_logit_error"] for w in "AB")))
    gains={k:contrast(rows,"metadata",k) for k in rows[0]["choices"] if k!="metadata"}
    arms={k:mean(r["ms"][r["choices"][k]] for r in rows) for k in rows[0]["choices"]}
    candidate=lock["candidate"]
    primary=gains[candidate]
    noise=mean(r["aa_ms"] for r in rows)
    slices={}
    for n in range(3):
        sub=[r for r in rows if r["exact_matches"]==n]
        if sub:
            slices[str(n)]=dict(n=len(sub),candidate=contrast(sub,"metadata",candidate))
    return dict(rows=rows,arms=arms,vs_metadata=gains,vs_candidate={k:contrast(rows,k,candidate) for k in arms if k!=candidate},
                slices=slices,aa_ms=noise,oracle_ms=paired([r["oracle_ms"] for r in rows]),
                passes=primary["saved_ms"]["family_bootstrap_95"][0]>noise and primary["leave_one_out"][0]>0,
                ref_matches=sum(sum(r["matched_ref"]) for r in rows),dense_first=sum(sum(r["dense_first"]) for r in rows),
                dense_continuation=sum(sum(r["dense_greedy"]) for r in rows),max_ref_error=max(r["max_ref_error"] for r in rows))


def targets(out,lock):
    history=hashes(out/"probe-input-sha256")
    check=hashes(out/"reveal-input-sha256")
    assert check.keys()==history.keys() and all(check[k]==v for k,v in history.items() if k!="probe.json.gz")
    assert check["probe.json.gz"]==lock["reveal_input"]
    assert digest(out/"h100-targets.npz")==hashes(out/"reveal-output-sha256")["h100-targets.npz"]
    curve,_=calibration()
    rows=[]
    donors=defaultdict(list)
    with np.load(out/"h100-targets.npz") as dst, np.load(out/"h100-priors.npz") as prior:
        assert set(dst.files)=={r["task"]+"/"+phase+w for r in lock["rows"] for phase in ("prior","target") for w in "AB"}
        for r in lock["rows"]:
            counts=[]
            for i,w in enumerate("AB"):
                key=r["task"]+"/prior"+w
                assert np.array_equal(prior[key],dst[key])
                a=prior[key]>lock["tau"]
                b=dst[r["task"]+"/target"+w]>lock["tau"]
                assert a.shape==b.shape==(r["eligible"],)
                failed=int(b.sum())
                counts.append(1024-r["eligible"]+failed)
                donors["exact" if r["matches"][i] else "changed"].append(
                    dict(count_error=abs(failed-int(a.sum())),flag_differences=int(np.count_nonzero(a!=b)),n=len(a)))
            rows.append(dict(task=r["task"],choices=r["choices"],active=counts,ms=[curve[k] for k in counts],
                             exact_matches=sum(r["matches"]),matches=r["matches"],failed_prior=r["failed"]))
    metrics={k:dict(donors=len(v),identical_masks=sum(x["flag_differences"]==0 for x in v),
                    differing_flags=sum(x["flag_differences"] for x in v),all_flags=sum(x["n"] for x in v),
                    count_mae=mean(x["count_error"] for x in v),median_count_error=median(x["count_error"] for x in v))
             for k,v in donors.items()}
    projected={}
    for n in range(3):
        sub=[r for r in rows if r["exact_matches"]==n]
        if not sub:
            continue
        projected[str(n)]=dict(tasks=len(sub),comparisons={k:contrast(sub,"metadata",k) for k in sub[0]["choices"] if k!="metadata"})
    return dict(donors=metrics,rows=rows,projected_by_stratum=projected,all_exact_match=metrics["exact"]["differing_flags"]==0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("replication","exact"))
    p.add_argument("--export-batch",action="store_true")
    arg=p.parse_args()
    out,work=(REP,RW) if arg.study=="replication" else (NEW,NW)
    lock=locked(out)
    result=dict(lock=digest(out/"lock.json"),sample=len(lock["rows"]),joint=sum(r["joint"] for r in lock["rows"]),
                joint_switches=sum(r["joint"] and r["choices"]["carry"]!=r["choices"]["metadata"] for r in lock["rows"]),
                selected=len(lock["selected"]),switches=lock["overrides"],qualifies=lock["qualifies"])
    if arg.export_batch:
        src=work/"batch1"
        export((src/"job").read_text().strip(),base=src,output=out/"batch1-evidence.json.gz")
    if lock["qualifies"]:
        result["timing"]=timed(out,lock)
    if out==NEW:
        result["mechanism"]=targets(out,lock)
    save_check(out/"summary.json",result)
    print({k:v for k,v in result.items() if k not in ("timing","mechanism")})
    if "timing" in result:
        print("primary",result["timing"]["vs_metadata"][lock["candidate"]],"A/A",result["timing"]["aa_ms"])
    if "mechanism" in result:
        print("donor masks",result["mechanism"]["donors"])
