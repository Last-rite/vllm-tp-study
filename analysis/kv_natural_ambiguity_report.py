"""Audit the H100-only screen from committed evidence, without loading any target outcome."""
import argparse
from statistics import median

import numpy as np

from analysis.kv_natural_ambiguity import EARLY, MATCHED, OUT, WORK, digest, read, read_gzip, save_check


def exact_prior_audit():
    cohort=read(OUT/"cohort.json")
    assert digest(WORK/"episodes.json.gz")==cohort["episodes"]
    rows=[]
    for e in read_gzip(WORK/"episodes.json.gz"):
        v=e["views"]
        assert all(v["Z"]["tokens"]!=v[k]["tokens"] for k in "AB")
        rows.append(dict(task=e["task"],matches=[k for k in ("A2","B2") if v["Z"]["tokens"]==v[k]["tokens"]]))
    return dict(cohort=digest(OUT/"cohort.json"),rows=rows)


def summarize():
    cohort=read(OUT/"cohort.json")
    lock=read(OUT/"h100-lock.json")
    exact=read(OUT/"exact-prior.json")
    assert cohort["protocol"]==digest(OUT/"protocol.md") and exact["cohort"]==lock["cohort"]==digest(OUT/"cohort.json")
    assert lock["score_source"]=="h100" and lock["scores"]==digest(OUT/"h100-priors.npz")
    def hashes(d):
        return {name:sha for sha,name in (s.split() for s in (d/"probe-input-sha256").read_text().splitlines())}
    manifest=hashes(OUT)
    same=hashes(MATCHED)
    assert set(manifest)==set(same) and manifest["probe.json.gz"]==cohort["probe"]
    assert all(manifest[k]==same[k] for k in same if k!="probe.json.gz")
    assert (OUT/"probe-output-sha256").read_text().split()==[lock["scores"],"h100-priors.npz"]
    rows=lock["rows"]
    tau=read(EARLY/"input-manifest.json")["fit"]["tau"]
    assert [r["task"] for r in rows]==[r["task"] for r in cohort["roster"]]==[r["task"] for r in exact["rows"]]
    with np.load(OUT/"h100-priors.npz") as scores:
        assert set(scores.files)=={r["task"]+"/prior"+w for r in rows for w in "AB"}
        for r,c in zip(rows,cohort["roster"],strict=True):
            assert r["failed"]==[int((scores[r["task"]+"/prior"+w]>tau).sum()) for w in "AB"]
            assert r["joint"]==(10*abs(r["failed"][0]-r["failed"][1])>=r["eligible"])
            assert np.allclose(r["forecasts"]["metadata"],c["metadata_ms"],rtol=0,atol=1e-10)
            assert abs(c["suffix"][0]-c["suffix"][1])<=16 and abs(np.diff(c["metadata_ms"])[0])<=.5
    switches=[r["task"] for r in rows if r["joint"] and r["choices"]["carry"]!=r["choices"]["metadata"]]
    cases=[r for r in rows if r["joint"]]
    selected=[r for r in cases if r["task"] in lock["selected"]]
    assert len({r["repo"] for r in selected})==len({r["unit"] for r in selected})==len(selected)
    assert lock["overrides"]==sum(r["task"] in switches for r in selected)
    assert lock["qualifies"]==(len(selected)>=6 and lock["overrides"]>=4)
    index={r["task"]:r for r in cohort["roster"]}
    matches={r["task"]:r["matches"] for r in exact["rows"]}
    def stats(items):
        return dict(tasks=len(items),newer_lower_prior=sum(r["failed"][1]<r["failed"][0] for r in items),
                    chooses_newer={k:sum(r["choices"][k]==1 for r in items) for k in ("metadata","suffix","carry","history")},
                    exact_past_prompt=sum(bool(matches[r["task"]]) for r in items),
                    median_age_positions=[median(index[r["task"]]["positions"][4]-index[r["task"]]["positions"][j] for r in items)
                                          for j in (2,3)] if items else [])
    changed=[r for r in cases if r["task"] in switches]
    return dict(lock=digest(OUT/"h100-lock.json"),funnel=cohort["funnel"],sample=stats(rows),joint=stats(cases),
                overrides=stats(changed),changed_tasks=switches,timing_eligible=lock["qualifies"],
                evidence="Historical verifier flags and locked choices only")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exact-input-audit",action="store_true")
    if p.parse_args().exact_input_audit:
        save_check(OUT/"exact-prior.json",exact_prior_audit())
    result=summarize()
    save_check(OUT/"summary.json",result)
    print({k:result[k] for k in ("sample","joint","overrides","timing_eligible")})
