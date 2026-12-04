"""Validate matched H100 evidence and aggregate mirrored contrasts by independent source task."""
import argparse
from statistics import mean

from analysis.kv_causal_tool_report import audit, export
from analysis.kv_causal_tools import read_gzip
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_matched_tool_state import MODES, OUT, WORK, digest, read
from analysis.kv_paired_report import timing


def batch_rows(b, lock):
    name=b["name"].split(".")[0]
    ev=read_gzip(OUT/(name+"-evidence.json.gz"))
    checksums={n:v for v,n in (s.split() for s in ev["input_sha256"])}
    reference=(OUT.parent/"fresh_time_routing"/"batch1-input-sha256").read_text().splitlines()
    assert all(checksums[n]==v for v,n in map(str.split,reference) if n!="cases.json.gz")
    assert checksums["cases.json.gz"]==b["sha"] and ev["job"]["tau"]==lock["tau"] and "H100" in ev["job"]["gpu"]
    assert set(ev["cases"])=={str(i) for i in range(len(b["tasks"])+1)}
    assert ev["complete"]==dict(requests=len(b["tasks"])+1,fixture_passed=True)
    assert audit(ev["cases"]["0"]["checks"])
    choices={r["task"]:r for r in lock["rows"]}
    controls={(c["task"],c["worker"]) for c in ev["prior_controls"] if c["equal_flags"]}
    assert controls=={(t,w) for t in b["tasks"] if choices[t]["condition"]=="changed_B" for w in "AB"}
    assert len(controls)==len(ev["prior_controls"])
    out=[]
    for i,task in enumerate(b["tasks"],1):
        raw=ev["cases"][str(i)]
        c=raw["checks"]
        r=choices[task]
        assert c["request"]==task and c["group"]==r["condition"] and audit(c,r["eligible"])
        ch=r["choices"]
        t=timing(raw["times"],ch["metadata"],ch["history"])
        suffix=timing(raw["times"],ch["suffix"],ch["history"])
        ms=[t["service_A_ms"],t["service_B_ms"]]
        out.append(dict(task=task,family=r["family"],condition=r["condition"],changed=r["changed"],
                        choices=ch,job=ev["job"]["job"],eligible=r["eligible"],service_ms=ms,
                        active=[len(c["workers"][w]["active"]) for w in "AB"],
                        max_logit_error=max(c["workers"][w]["max_logit_error"] for w in "AB"),
                        matched_ref_greedy=[c["workers"][w]["greedy_match"] for w in "AB"],
                        matched_dense_greedy=[c["workers"][w]["greedy_matches_dense"] for w in "AB"],
                        matched_dense_first=[c["workers"][w]["first_matches_dense"] for w in "AB"],
                        aa_ms=t["aa_median_absolute_ms"],oracle_ms=t["crossfit_oracle_saved_ms"],
                        suffix_oracle_ms=suffix["crossfit_oracle_saved_ms"],
                        saved_ms={k:ms[ch["metadata"]]-ms[v] for k,v in ch.items()}))
    return out


def summarize():
    lock=read(OUT/"lock.json")
    assert digest(OUT/"cohort.json")==lock["cohort"] and digest(OUT/"protocol.md")==lock["protocol"]
    assert digest(OUT/"priors.npz")==lock["priors"]
    rows=[r for b in lock["batches"] for r in batch_rows(b,lock)]
    assert [r["task"] for r in rows]==[r["task"] for r in lock["rows"]]
    families=[]
    for family in sorted({r["family"] for r in rows}):
        by={r["condition"]:r for r in rows if r["family"]==family}
        assert set(by)==set(MODES) and len(rows)==5*len({r["family"] for r in rows})
        x,y=by["changed_A"],by["changed_B"]
        assert x["active"]==y["active"][::-1]
        for mode in ("stable","exact"):
            assert by[mode]["active"][0]==by[mode]["active"][1]
        exact=by["exact"]
        assert min(exact["active"])==1024-exact["eligible"]
        gaps=[x["service_ms"][0]-x["service_ms"][1], y["service_ms"][1]-y["service_ms"][0]]
        families.append(dict(family=family,eligible=x["eligible"],active_changed=x["active"][0],active_stable=x["active"][1],
                             two_changed_minus_stable_ms=gaps,changed_minus_stable_ms=mean(gaps),
                             same_direction=gaps[0]*gaps[1]>0,oracle_ms=mean(r["oracle_ms"] for r in (x,y)),
                             suffix_oracle_ms=mean(r["suffix_oracle_ms"] for r in (x,y)),
                             aa_ms=mean(r["aa_ms"] for r in (x,y)),
                             saved_ms={k:mean(r["saved_ms"][k] for r in (x,y)) for k in x["choices"]}))
    def family_metric(k):
        vals=[f[k] for f in families]
        return dict(**paired(vals),loo_min=min((sum(vals)-v)/(len(vals)-1) for v in vals))
    primary=family_metric("oracle_ms")
    aa=mean(f["aa_ms"] for f in families)
    controls={}
    for mode in MODES:
        arm=[r for r in rows if r["condition"]==mode]
        controls[mode]=dict(n=len(arm),oracle_ms=paired([r["oracle_ms"] for r in arm]),
                            aa_ms=mean(r["aa_ms"] for r in arm),
                            abs_gap_ms=mean(abs(r["service_ms"][0]-r["service_ms"][1]) for r in arm),
                            signed_changed_minus_stable_ms=mean(r["service_ms"]["AB".index(r["changed"])]
                                -r["service_ms"][1-"AB".index(r["changed"])] for r in arm) if arm[0]["changed"] else None)
    return dict(lock=digest(OUT/"lock.json"),rows=rows,families=families,primary=primary,
                aa_ms=aa,changed_minus_stable_ms=family_metric("changed_minus_stable_ms"),
                same_direction=sum(f["same_direction"] for f in families),suffix_oracle=family_metric("suffix_oracle_ms"),
                headroom_gate=bool(len(families)>=4 and primary["family_bootstrap_95"][0]>aa and primary["loo_min"]>0),
                long_saved_ms={k:paired([f["saved_ms"][k] for f in families]) for k in families[0]["saved_ms"]},
                conditions=controls,ref_greedy=sum(sum(r["matched_ref_greedy"]) for r in rows),
                dense_greedy=sum(sum(r["matched_dense_greedy"]) for r in rows),
                dense_first=sum(sum(r["matched_dense_first"]) for r in rows),
                max_logit_error=max(r["max_logit_error"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch",type=int)
    args=p.parse_args()
    if args.batch:
        name=f"batch{args.batch}"
        src=WORK/name
        export((src/"job").read_text().strip(),base=src,output=OUT/(name+"-evidence.json.gz"))
        lock=read(OUT/"lock.json")
        print("verified",len(batch_rows(lock["batches"][args.batch-1],lock)),"timings")
    else:
        result=summarize()
        dest=OUT/"summary.json"
        if dest.exists():
            assert result==read(dest)
        else:
            write(dest,result)
        print({k:v for k,v in result.items() if k not in ("rows","conditions","families")})
