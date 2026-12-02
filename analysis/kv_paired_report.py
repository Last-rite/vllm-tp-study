"""Audit the E2/E3 shard and evaluate only predeclared passing cases."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

from analysis.kv_context_overlap import write

OUT = Path("results/kv/paired_executor")


def read(path):
    return json.loads(path.read_text())


def timing(rows, meta, hist):
    blocks = {}
    assert len(rows) == 32
    for row in rows:
        key = row["pair"], row["rep"], row["slot"]
        assert key not in blocks and row["ms"] > 0
        assert row["donor"] == (row["slot"] if row["pair"] == "AB" else "A")
        blocks[key] = row["ms"]
    ms = [[blocks["AB", i, w] for w in "AB"] for i in range(8)]
    aa = [blocks["AA", i, "A"] - blocks["AA", i, "B"] for i in range(8)]
    regret = []
    for train, test in ((ms[:4], ms[4:]), (ms[4:], ms[:4])):
        winner = int(sum(a-b for a, b in train) > 0)
        regret.extend(pair[meta]-pair[winner] for pair in test)
    return dict(service_A_ms=mean(p[0] for p in ms), service_B_ms=mean(p[1] for p in ms),
                history_saved_ms=mean(p[meta]-p[hist] for p in ms), crossfit_oracle_saved_ms=mean(regret),
                aa_signed_ms=mean(aa), aa_median_absolute_ms=median(map(abs, aa)))


def summarize(run):
    manifest = read(run.parent/"input-manifest.json")["roster"]
    completed = read(run/"complete.json")
    assert completed["requests"] == 1+len(manifest)
    rows = []
    groups = defaultdict(list)
    for i in range(completed["requests"]):
        c = read(run/f"checks-{i}.json")
        r = {"request":c["request"], "group":c["group"], "tolerance":max(c["dense_padding_errors"]),
             "all_fresh_error":c["all_fresh_error"], "identical_donor_error":c["identical_donor_error"]}
        assert r["tolerance"] == c["tolerance"]
        passed = c["anchors_ok"] and max(r["all_fresh_error"], r["identical_donor_error"]) <= r["tolerance"]
        for w, d in c["workers"].items():
            active = d["active"]
            r[w] = {"active":len(active), "error":d["max_logit_error"], "first_match":d["first_token_match"],
                    "greedy_match":d["greedy_match"], "gate_match":d["gate_flags_match"]}
            assert active == sorted(set(active)) and active[-1] == d["length"]-1
            assert all(d["observed_shapes"][f"{j}/{k}"] == (d["length"] if j<5 else len(active))
                       for j in range(36) for k in ("q","mlp"))
            assert all(v["future_max"] == 0 for v in d["key_checks"].values())
            passed = passed and d["first_token_match"] and d["gate_flags_match"] and d["max_logit_error"] <= r["tolerance"]
            if i == 0:
                assert active == ({"A":[2,7],"B":[1,2,5,7]}[w])
            if "quality" in d:
                r[w]["qa"] = d["quality"]
        assert bool(c["passed"]) == bool(passed)
        r["passed"] = passed
        if i == 0:
            assert completed["fixture_passed"] == passed
        else:
            meta = manifest[i-1]
            assert (r["request"], r["group"]) == (meta["request"], meta["group"])
            r.update(metadata=meta["metadata"], history=meta["history"], dense_qa=c["dense_quality"])
        path = run/f"times-{i}.json"
        assert path.exists() == bool(i and passed and completed["fixture_passed"])
        if path.exists():
            r["timing"] = timing(read(path), r["metadata"], r["history"])
            groups[r["group"]].append(r["timing"])
        rows.append(r)
    result = {group:{k:mean(r[k] for r in members) for k in members[0]} for group,members in groups.items()}
    return dict(job=read(run/"job.json"), rows=rows, timed_group_means=result)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    args=p.parse_args()
    report=summarize(args.run)
    write(args.run.parent/"summary.json",report)
    for row in report["rows"]:
        print(row["group"],row["request"],"pass",row["passed"],"tolerance",row["tolerance"],
              "errors",row["A"]["error"],row["B"]["error"],"timing",row.get("timing"))
