"""Check the second-card repeat against the sealed full-card timings and total actual cost."""

from collections import defaultdict
from statistics import mean, median
from analysis.kv_docqa_inputs import PUB
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep


def main():
    full = read(PUB / "service-raw.json")["cards"][0]
    other = read(PUB / "replicate-raw.json")["cards"][0]
    choices = read(PUB / "replicate-panel.json")["tasks"]
    assert (
        digest(PUB / "replicate-raw.json") == read(PUB / "replicate-cost.json")["raw"]
    )
    assert [(r["i"], r["n"]) for r in other["rows"]] == [
        (t["i"], t["n"]) for t in choices
    ]
    index = {(r["i"], r["n"]): r for r in full["rows"]}
    groups = defaultdict(list)
    ctrl = []
    for t, r in zip(choices, other["rows"], strict=True):
        x = index[t["i"], t["n"]]
        a = t["choices"]
        for m in r["quality"].values():
            ctrl.append(m["forced_fresh"])
        u, v = ("B", "C") if a["B"] != a["C"] else ("A_plus", "B")
        delta = [
            median(device["ms"][str(a[u])]) - median(device["ms"][str(a[v])])
            for device in (x, r)
        ]
        groups[f"{t['n']}/{u}_to_{v}"].append(delta)
    summary = {
        k: dict(
            n=len(d),
            card_mean_saved_ms=[mean(row[j] for row in d) for j in (0, 1)],
            faster=[sum(row[j] > 0 for row in d) for j in (0, 1)],
            sign_agreement=sum((a > 0) == (b > 0) for a, b in d),
        )
        for k, d in groups.items()
    }
    spent = {
        k: read(PUB / (k + "-cost.json")) for k in ["past", "service", "replicate"]
    }
    used = sum(v["su"] for v in spent.values())
    assert used <= 20
    keep(
        PUB / "replication.json",
        dict(
            devices=[full["uuid"], other["uuid"]],
            different_devices=full["uuid"] != other["uuid"],
            groups=summary,
            forced_fresh=[sum(v is True for v in ctrl), len(ctrl)],
            costs=spent,
            total_su=used,
            remaining_su=20 - used,
        ),
    )


if __name__ == "__main__":
    main()
