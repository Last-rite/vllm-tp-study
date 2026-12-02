"""Audit the chronological SWE experiment from portable, content-free execution evidence."""
import argparse
import hashlib
import json
from statistics import mean, median

import numpy as np
from scipy.stats import spearmanr

from analysis.kv_causal_tools import OUT, WORK, read_gzip, save_gzip
from analysis.kv_context_overlap import write
from analysis.kv_history_report import paired
from analysis.kv_paired_report import read, timing


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(job, base=None, output=None):
    base = WORK/f"run-{job}" if base is None else base
    src = base/"out"
    inventory = dict(line.split(maxsplit=1)[::-1] for line in (base/"output-sha256").read_text().splitlines())
    assert set(inventory) == {p.name for p in src.glob("*.json")}
    for name, sha in inventory.items():
        assert digest(src/name) == sha
    obj = dict(job=read(src/"job.json"), prior_controls=read(src/"prior-controls.json"),
               complete=read(src/"complete.json") if (src/"complete.json").exists() else None,
               input_sha256=(base/"checksums").read_text().splitlines(), output_sha256=inventory, cases={})
    assert obj["job"]["job"] == job
    for f in src.glob("checks-*.json"):
        i = int(f.stem.split("-")[1])
        c = read(f)
        c.pop("dense_answer")
        for v in c["workers"].values():
            actual, ref = v.pop("greedy_ids"), v.pop("reference_ids")
            assert v["greedy_match"] == (actual == ref) and v["first_token_match"] == (actual[0]==ref[0])
            v.pop("answer")
            v.pop("reference_answer")
        obj["cases"][i] = dict(checks=c, times=read(src/f"times-{i}.json") if (src/f"times-{i}.json").exists() else None,
                               profile=read(src/f"profile-{i}.json") if (src/f"profile-{i}.json").exists() else None)
    save_gzip(OUT/f"evidence-{job}.json.gz" if output is None else output,obj)


def audit(c, eligible=None):
    assert set(c["workers"]) == set("AB") and c["anchors_ok"]
    tol = c["tolerance"]
    assert tol == max(c["dense_padding_errors"])
    passed = max(c["all_fresh_error"], c["identical_donor_error"]) <= tol
    for w, d in c["workers"].items():
        active, n = d["active"], d["length"]
        assert n-1 in active and active == sorted(set(active))
        if eligible is None:
            assert active == {"A":[2,7],"B":[1,2,5,7]}[w]
        else:
            assert set(range(n-32,n)).issubset(active) and n-eligible <= len(active)
            assert all(0 <= t < n for t in active)
        assert all(d["observed_shapes"][f"{j}/{k}"] == (n if j<5 else len(active))
                   for j in range(36) for k in ("q","mlp"))
        assert all(v["future_max"] == 0 for v in d["key_checks"].values())
        passed = passed and d["ok"] and d["first_token_match"] and d["gate_flags_match"] and d["max_logit_error"] <= tol
    assert bool(c["passed"]) == bool(passed)
    return bool(passed)


def compute():
    lock = read(OUT/"input-manifest.json")
    interruption = read(OUT/"continuation.json")
    ev = [read_gzip(p) for p in sorted(OUT.glob("evidence-*.json.gz"))]
    assert len(ev) == 2 and ev[0]["job"]["job"] == interruption["first_job"]
    ranges = [interruption["completed_indices"], interruption["resume_indices"]]
    assert ranges[0] + ranges[1] == list(range(1,len(lock["roster"])+1))
    def shas(e):
        return {name:sha for sha,name in (line.split() for line in e["input_sha256"])}
    a, b = map(shas,ev)
    assert a.pop("cases.json.gz") == interruption["source"] == lock["inputs"]
    assert b.pop("cases.json.gz") == interruption["remaining"] and a == b
    assert ev[0]["complete"] is None and ev[1]["complete"] == dict(requests=1+len(ranges[1]), fixture_passed=True)
    assert ev[0]["prior_controls"] == ev[1]["prior_controls"]
    assert all(c["equal_flags"] for c in ev[0]["prior_controls"])
    repeated = ev[0]["cases"][str(ranges[1][0])]
    assert repeated["times"] is None and repeated["checks"] == ev[1]["cases"]["1"]["checks"]
    tasks = []
    for e, indices in zip(ev,ranges,strict=True):
        assert e["job"]["tau"] == lock["fit"]["tau"]
        assert audit(e["cases"]["0"]["checks"])
        for i, index in enumerate(indices,1):
            case = e["cases"][str(i)]
            choice = lock["roster"][index-1]
            c = case["checks"]
            assert c["request"] == choice["request"] and c["group"] == choice["group"]
            ok = audit(c, choice["eligible"])
            row = dict(task=c["request"],passed=ok,eligible=choice["eligible"],close=choice["close"],
                       metadata=choice["metadata"],history=choice["history"])
            tasks.append(row)
            assert (case["times"] is not None) == ok
            if not ok:
                continue
            row.update(timing(case["times"],choice["metadata"],choice["history"]))
            d = c["workers"]
            active = [len(d[w]["active"]) for w in "AB"]
            m, h = choice["metadata"], choice["history"]
            services = [row["service_A_ms"],row["service_B_ms"]]
            row.update(active=active,rows_saved=active[m]-active[h],length=d["A"]["length"],
                       sparse_ref_greedy=[d[w]["greedy_match"] for w in "AB"],
                       sparse_ref_error=[d[w]["max_logit_error"] for w in "AB"],
                       dense_greedy=[d[w]["greedy_matches_dense"] for w in "AB"],
                       dense_first=[d[w]["first_matches_dense"] for w in "AB"],
                       row_oracle_ms=services[int(active[1]<active[0])] if active[0]!=active[1] else services[m])
    assert len({r["task"] for r in tasks}) == len(lock["roster"])
    timed = [r for r in tasks if r["passed"]]
    changed = [r for r in timed if r["metadata"]!=r["history"]]
    gains = [r["history_saved_ms"] for r in timed]
    row_gap = np.array([r["active"][0]-r["active"][1] for r in timed])
    time_gap = np.array([r["service_A_ms"]-r["service_B_ms"] for r in timed])
    nz = row_gap!=0
    cohorts = {}
    for name, members in (("all",timed),("changed",changed)):
        if not members:
            continue
        cohorts[name] = dict(n=len(members),metadata_ms=mean(r["metadata_ms"] for r in members),
                             history_ms=mean(r["history_ms"] for r in members),
                             saved_ms=paired([r["history_saved_ms"] for r in members]),
                             saved_rows=paired([r["rows_saved"] for r in members]))
    summary = dict(attempted=len(tasks),timed=len(timed),close=sum(r["close"] for r in tasks),
                   changed=len(changed),wins=sum(r["history_saved_ms"]>0 for r in changed),
                   losses=sum(r["history_saved_ms"]<0 for r in changed),cohorts=cohorts,
                   leave_one_out_range_ms=[float(fn([(sum(gains)-g)/(len(gains)-1) for g in gains])) for fn in (min,max)],
                   mean_of_per_request_aa_median_abs_ms=mean(r["aa_median_absolute_ms"] for r in timed),
                   aa_signed_ms=mean(r["aa_signed_ms"] for r in timed),
                   crossfit_timing_oracle_vs_meta_ms=paired([r["crossfit_oracle_saved_ms"] for r in timed]),
                   hindsight_fewer_rows_vs_meta_ms=paired([r["metadata_ms"]-r["row_oracle_ms"] for r in timed]),
                   row_gap_vs_time_gap_spearman=float(spearmanr(row_gap,time_gap).statistic),
                   unequal_row_requests=int(nz.sum()),fewer_rows_faster=int((row_gap[nz]*time_gap[nz]>0).sum()),
                   median_abs_donor_gap_ms=median(map(abs,time_gap)),
                   ref_greedy_matches=sum(sum(r["sparse_ref_greedy"]) for r in timed),
                   max_ref_logit_error=max(max(r["sparse_ref_error"]) for r in timed),
                   dense_agreement={arm:{kind:sum(r[kind][r[arm]] for r in timed) for kind in ("dense_first","dense_greedy")}
                                   for arm in ("metadata","history")})
    return dict(summary=summary,tasks=tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-job")
    args = p.parse_args()
    if args.export_job:
        export(args.export_job)
    else:
        report = compute()
        write(OUT/"summary.json",report)
        print(json.dumps(report["summary"],indent=2))
