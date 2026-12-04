"""Retail results (docs/KV_RETAIL_PROTOCOL.md): prefill saved per request over all 1,598 first-trial
requests (inclusion probability 1; arrivals without a donor differ by exactly 0), task-cluster
bootstrap over the 115 tasks, splits by tool and scope, the static product-type list removed, and
64-token output agreement of every verified action with native ordinary prefill.

  python3 -m analysis.kv_retail_report
"""
import gzip
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from analysis.kv_cache_residency import read
from analysis.kv_overnight_screen import atomic_json

PUB = Path("results/kv/retail")
RAW = PUB / "raw"
REQUESTS, TASKS = 1598, 115
SERVICE = {"retail-0": "balanced", "service-v2-0": "balanced", "service-v2-1": "sticky", "service-v2-2": "sticky"}
ANSWER = ("answer-0", "answer-1", "answer-2", "answer-3")
PAIRS = (("D0", "A_plus"), ("A_star", "A_plus"), ("A_plus", "B"), ("G", "B"), ("F", "B"), ("D0", "B"))


def main():
    panel = read(PUB / "panel.json")["rows"]
    act = {(r["frame"], r["id"]): r for r in panel}
    index = {f: {x["i"]: x["id"] for x in read(Path("../kv-four-arm-work/retail") / f / "frame.json")}
             for f in ("balanced", "sticky")}
    ms = defaultdict(lambda: defaultdict(list))
    quality = defaultdict(list)
    for job, frame in SERVICE.items():
        for c in (0, 1):
            for r in read(RAW / f"{job}-card-{c}.json")["rows"]:
                k = (frame, index[frame][r["i"]])
                for a, v in r["ms"].items():
                    ms[k][int(a)] += v
                if c == 0:
                    quality[frame] += [dict(q, id=k[1]) for q in r["quality"].values()]
    assert set(ms) == set(act)

    def t(k, arm):
        return st.mean(ms[k][act[k]["actions"][arm]])

    def estimate(frame, keep):
        keys = [k for k in act if k[0] == frame and keep(act[k])]
        out = {}
        for a, b in PAIRS:
            by_task = defaultdict(float)
            for k in keys:
                by_task[act[k]["task"]] += t(k, a) - t(k, b)
            tasks = list(range(TASKS))
            rng = random.Random(f"{frame}/{a}/{b}")
            boot = sorted(sum(by_task.get(rng.choice(tasks), 0.0) for _ in tasks) / REQUESTS for _ in range(2000))
            out[f"{a}->{b}"] = dict(differing=sum(act[k]["actions"][a] != act[k]["actions"][b] for k in keys),
                                    saved_ms_per_request=sum(by_task.values()) / REQUESTS,
                                    ci95=[boot[50], boot[1949]],
                                    saved_ms_per_donor_arrival=st.mean([t(k, a) - t(k, b) for k in keys]) if keys else None)
        return dict(donor_arrivals=len(keys), tasks=len({act[k]["task"] for k in keys}), pairs=out)

    result = {}
    for frame in ("balanced", "sticky"):
        result[frame] = dict(
            all=estimate(frame, lambda r: True),
            without_static_list=estimate(frame, lambda r: r["tool"] != "list_all_product_types"),
            product_details=estimate(frame, lambda r: r["tool"] == "get_product_details"),
            static_list=estimate(frame, lambda r: r["tool"] == "list_all_product_types"),
            task_scope=estimate(frame, lambda r: r["scope"] == "task"),
            verifier=dict(accepted_of_512=dict(median=st.median(q["accepted"] for q in quality[frame]),
                                               max=max(q["accepted"] for q in quality[frame])),
                          forced_fresh_passed=[sum(q["forced_fresh"] is True for q in quality[frame]),
                                               sum(q["forced_fresh"] is not None for q in quality[frame])],
                          first_token_same=[sum(q["same"] for q in quality[frame]), len(quality[frame])]))
    agree = defaultdict(lambda: [0, 0, 0])
    for job in ANSWER:
        with gzip.open(Path("../kv-four-arm-work/retail/jobs") / f"{job}.json.gz", "rt") as f:
            tasks = json.load(f)["tasks"]
        frame = tasks[0]["frame"]
        choices = {t["i"]: t["choices"] for t in tasks}
        for c in (0, 1):
            for r in read(RAW / f"{job}-card-{c}.json")["rows"]:
                base = r["outputs"][str(choices[r["i"]]["D0"])]["ids"]
                for a, o in r["outputs"].items():
                    if int(a) % 2:
                        agree[frame][0] += 1
                        agree[frame][1] += o["ids"][:1] == base[:1]
                        agree[frame][2] += o["ids"] == base
    for frame, (n, first, full) in agree.items():
        result[frame]["verified_vs_native_ordinary_64_tokens"] = dict(actions=n, first_token_same=first,
                                                                      all_64_same=full)
    result["su"] = round(sum(read(f)["su"] for f in RAW.glob("*-allocation.json")), 3)
    atomic_json(PUB / "results.json", result)
    print(json.dumps({f: {k: v for k, v in result[f]["all"]["pairs"].items()} for f in ("balanced", "sticky")}, indent=1))
    print(json.dumps({f: result[f]["verified_vs_native_ordinary_64_tokens"] for f in ("balanced", "sticky")}))


if __name__ == "__main__":
    main()
