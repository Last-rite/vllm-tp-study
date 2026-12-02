"""Freeze the standalone bitmap-content experiment and audit its paired H100 service."""
import argparse
from pathlib import Path
from statistics import mean,median

import numpy as np

from analysis.kv_history_report import paired
from analysis.kv_fresh_inputs import timed_case
from analysis.kv_causal_tools import save_gzip
from analysis.kv_replication_results import hashes, locked, targets
from analysis.kv_replication_series import ROOT,NEW,NW,read,digest,save_check,read_gzip

OUT=ROOT/"verified_mask_replay"
WORK=Path("../kv-mask-replay-work")


def freeze():
    lock=locked(NEW)
    assert targets(NEW,lock)["all_exact_match"]
    by={e["task"]:e for e in read_gzip(NW/"episodes.json.gz")}
    excluded=set(lock["selected"])
    repos,units=set(),set()
    cases=[]
    manifest=[]
    with np.load(NEW/"h100-priors.npz") as prior:
        for stratum in (1,2):
            selected=0
            for r in lock["rows"]:
                if r["task"] in excluded or sum(r["matches"])!=stratum or r["repo"] in repos or r["unit"] in units:
                    continue
                choice=r["choices"]["exact"]
                w="AB"[choice if r["matches"][choice] else r["matches"].index(True)]
                e=by[r["task"]]
                assert e["views"]["Z"]==e["views"][w+"2"]
                past=timed_case(dict(e,views={**e["views"],"Z":e["views"][w+"2"]}),w)
                case=timed_case(e,w)
                past["request"]=e["task"]+"/historical"
                bitmap=np.packbits(prior[e["task"]+"/prior"+w]>lock["tau"],bitorder="little").tobytes()
                cases.append(dict(worker=w,past=past,case=case,hex=bitmap.hex()))
                manifest.append(dict(task=e["task"],repo=e["repo"],unit=e["unit"],stratum=stratum,worker=w,bytes=len(bitmap)))
                repos.add(r["repo"])
                units.add(r["unit"])
                selected+=1
                if selected==4:
                    break
    save_gzip(WORK/"cases.json.gz",dict(tau=lock["tau"],records=cases))
    return dict(protocol=digest(OUT/"protocol.md"),history=lock["scores"],cohort=digest(NEW/"lock.json"),
                input=digest(WORK/"cases.json.gz"),cases=manifest)


def summarize():
    lock=read(OUT/"lock.json")
    raw=read(OUT/"mask-results.json")
    assert hashes(OUT/"output-sha256")["mask-results.json"]==digest(OUT/"mask-results.json")
    manifest=hashes(OUT/"input-sha256")
    ref=hashes(NEW/"batch1-input-sha256")
    assert manifest["cases.json.gz"]==lock["input"] and all(manifest[k]==v for k,v in ref.items()
                if k.startswith("model/") or k in ("kv_packed_prefill.py","kv_executor.py","kv_paired_run.py"))
    for name in ("kv_mask_replay.py","kv_replay_key.py"):
        assert manifest[name]==digest(Path("harness")/name)
    assert lock["history"]==digest(NEW/"h100-priors.npz") and lock["cohort"]==digest(NEW/"lock.json")
    assert raw["complete"] and "H100" in raw["gpu"] and lock["protocol"]==digest(OUT/"protocol.md")
    rows=[]
    for r,c in zip(raw["rows"],lock["cases"],strict=True):
        assert r["checks_passed"] and (r["task"],r["worker"],r["bytes"],r["layers"])==(c["task"],c["worker"],c["bytes"],36)
        ss={(v["rep"],v["pair"],v["slot"]):v["ms"] for v in r["samples"]}
        assert len(ss)==len(r["samples"])==32 and all(v>0 for v in ss.values())
        a,b=([ss[i,"NR",s] for i in range(8)] for s in (0,1))
        noise=median(abs(ss[i,"NN",0]-ss[i,"NN",1]) for i in range(8))
        rows.append(dict(task=r["task"],stratum=c["stratum"],bytes=r["bytes"],normal_ms=mean(a),replay_ms=mean(b),
                         gain_ms=mean(a)-mean(b),aa_ms=noise))
    values=[r["gain_ms"] for r in rows]
    p=paired(values)
    noise=mean(r["aa_ms"] for r in rows)
    loo=min((sum(values)-v)/(len(values)-1) for v in values)
    return dict(lock=digest(OUT/"lock.json"),rows=rows,mean_saved=p,aa_ms=noise,loo_min=loo,
                normal_ms=mean(r["normal_ms"] for r in rows),replay_ms=mean(r["replay_ms"] for r in rows),
                passes=p["family_bootstrap_95"][0]>noise and loo>0)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("freeze","report"))
    s=p.parse_args().stage
    result=freeze() if s=="freeze" else summarize()
    save_check(OUT/("lock.json" if s=="freeze" else "summary.json"),result)
    print(result["cases"] if s=="freeze" else result["mean_saved"])
