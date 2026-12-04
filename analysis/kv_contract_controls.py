"""Prepare or audit the follow-up to the strict, same-prefix precision control."""

from collections import Counter, defaultdict
from statistics import mean
import sys

from analysis.kv_cache_residency import digest, read
from analysis.kv_contract_four_arm import PUB, load, packet
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows


def checked_rows():
    panel = read(PUB / "service-panel.json")
    cards = sorted(read(PUB / "service-raw.json")["cards"], key=lambda c: c["rank"])
    return panel, list(zip(panel["tasks"], *(c["rows"] for c in cards), strict=True))


def prepare():
    _, observations = checked_rows()
    tasks = [
        t
        for t, a, _ in observations
        if any(v["forced_fresh"] is False for v in a["quality"].values())
    ]
    assert len(tasks) == 1
    seal = PUB / "control-panel.json"
    keep(
        seal,
        dict(
            tasks=tasks,
            service=digest(PUB / "service-raw.json"),
            purpose="Repeat failed forced-fresh control twice at each prefix on one H100; diagnostic only.",
        ),
    )
    rows, ids = load()
    packet("control", tasks, seal, rows, ids)


def summarize():
    panel, observations = checked_rows()
    [incident] = read(PUB / "control-panel.json")["tasks"]
    n = incident["n"]
    frame = private_rows(PUB / "request-index.json.gz")
    pools = defaultdict(list)
    population = {
        g.split("/")[1]: h
        for g, (h, _) in panel["strata"].items()
        if int(g.split("/")[0]) == n
    }
    removed = Counter()
    for t, a, b in observations:
        if t["n"] != n:
            continue
        if t["i"] == incident["i"]:
            removed[t["group"]] += 1
            continue
        pools[t["group"]].append(
            {
                k: mean(a["ms"][str(v)] + b["ms"][str(v)])
                for k, v in t["choices"].items()
            }
        )
    count = sum(population.values()) - sum(removed.values())
    effects = {}
    for a, b in [("A_star", "C"), ("A_plus", "B"), ("B", "C")]:
        effects[f"{a}_to_{b}"] = sum(
            (population[g] - removed[g]) / count * mean(r[a] - r[b] for r in rs)
            for g, rs in pools.items()
        )
    keep(
        PUB / "control-sensitivity.json",
        dict(
            excluded_id=frame[incident["i"]]["id"],
            remaining_arrivals=count,
            saved_ms=effects,
        ),
    )
    raw = read(PUB / "control-raw.json")["cards"][0]["rows"]
    assert len(raw) == 1 and raw[0]["i"] == incident["i"] and raw[0]["n"] == n
    splits = raw[0]["splits"]
    assert {r["prefix"] for r in splits} == set(incident["pre"])
    costs = {
        m: read(PUB / (m + "-cost.json"))["su"] for m in ("past", "service", "control")
    }
    keep(
        PUB / "control-summary.json",
        dict(
            strict_max_cache_error=max(max(r["cache"].values()) for r in splits),
            prefill_logit_max_by_prefix={
                str(p): [r["logit_max"][0] for r in splits if r["prefix"] == p]
                for p in incident["pre"]
            },
            greedy_matches=sum(sum(r["greedy_equal"]) for r in splits),
            greedy_comparisons=sum(len(r["greedy_equal"]) for r in splits),
            total_estimated_su=sum(costs.values()),
            stage_estimated_su=costs,
            source=digest(PUB / "control-raw.json"),
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "summarize": summarize}[sys.argv[1]]()
