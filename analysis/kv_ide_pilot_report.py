"""Validate both H100 measurements and summarize the sealed IDE switch panel."""

from collections import Counter, defaultdict
from statistics import mean, median
from math import isfinite
from pathlib import Path
import numpy as np

from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep

OUT = Path("results/kv/ide_gpu_pilot")
SCREEN = Path("results/kv/ide_screen")


def summarize(rows):
    return dict(
        n=len(rows),
        wins=sum(r["saved_ms"] > 0 for r in rows),
        wins_both_cards=sum(min(r["by_card_ms"]) > 0 for r in rows),
        losses_both_cards=sum(max(r["by_card_ms"]) < 0 for r in rows),
        baseline_mean_ms=mean(r["local_ms"] for r in rows),
        joint_mean_ms=mean(r["joint_ms"] for r in rows),
        ordinary_mean_ms=mean(r["ordinary_ms"] for r in rows),
        mean_saved_ms=mean(r["saved_ms"] for r in rows),
        median_saved_ms=median(r["saved_ms"] for r in rows),
        card_mean_saved_ms=[mean(r["by_card_ms"][w] for r in rows) for w in range(2)],
        worker_mapping_mean_saved_ms=[
            mean(r["by_mapping_ms"][w] for r in rows) for w in range(2)
        ],
        selected_mean_accepted=mean(r["joint_rows"] for r in rows),
        selected_median_accepted=median(r["joint_rows"] for r in rows),
        alternate_mean_accepted=mean(
            r["local_rows"] for r in rows if r["local_rows"] is not None
        )
        if any(r["local_rows"] is not None for r in rows)
        else None,
        selected_matches_ordinary=sum(r["joint_top_ordinary"] for r in rows),
        baseline_matches_ordinary=sum(r["local_top_ordinary"] for r in rows),
        joint_matches_baseline=sum(r["same_top"] for r in rows),
    )


def main():
    p = read(OUT / "panel.json")
    cards = read(OUT / "raw.json")["cards"]
    assert (
        digest(Path("docs/KV_IDE_GPU_PILOT.md")) == p["protocol"]
        and digest(SCREEN / "switches-affinity.json") == p["switches"]
    )
    assert all(
        [r["id"] for r in c["rows"]] == [t["id"] for t in p["tasks"]] for c in cards
    )
    assert len(cards) == 2 and {c["rank"] for c in cards} == {0, 1}
    groups = defaultdict(list)
    controls = []
    card_mismatches = Counter()
    for t, *record in zip(p["tasks"], *(c["rows"] for c in cards), strict=True):
        local, joint = [
            str(t[k]) if t[k] % 2 else "ordinary" for k in ("local", "joint")
        ]
        paths = {"ordinary", local, joint}
        for c in record:
            assert set(c["ms"]) == paths == set(c["top"])
            assert all(
                len(ts) == p["rounds"] and all(isfinite(v) and v > 0 for v in ts)
                for ts in c["ms"].values()
            )
            assert set(c["accepted"]) == paths - {"ordinary"} and all(
                0 <= k <= 512 for k in c["accepted"].values()
            )
            if paths != {"ordinary"}:
                ctrl = c["control"]
                assert ctrl is not None
                controls.append(ctrl)
        for k in ("accepted", "top"):
            card_mismatches[k] += record[0][k] != record[1][k]

        def times(a):
            return [median(c["ms"][a]) for c in record]

        past, new, ord_ms = times(local), times(joint), times("ordinary")
        gains = [a - b for a, b in zip(past, new)]
        mappings = [
            past[(t["local"] // 2) ^ swap] - new[(t["joint"] // 2) ^ swap]
            for swap in range(2)
        ]
        assert abs(mean(gains) - mean(mappings)) < 1e-8

        def eq(a, b):
            return all(c["top"][a] == c["top"][b] for c in record)

        def accepted(path):
            return (
                mean(c["accepted"][path] for c in record)
                if path != "ordinary"
                else None
            )

        r = dict(
            id=t["id"],
            group=t["group"],
            saved_ms=mean(gains),
            by_card_ms=gains,
            by_mapping_ms=mappings,
            local_ms=mean(past),
            joint_ms=mean(new),
            ordinary_ms=mean(ord_ms),
            local_rows=accepted(local),
            joint_rows=accepted(joint),
            same_top=eq(local, joint),
            joint_top_ordinary=eq(joint, "ordinary"),
            local_top_ordinary=eq(local, "ordinary"),
        )
        groups[t["group"]].append(r)
    assert (
        all(r["saved_ms"] == 0 for r in groups["agreement"])
        and len(groups["agreement"]) == 20
    )
    first, second = groups["ordinary_to_verify"], groups["verify_to_verify"]
    assert (len(first), len(second)) == (43, 28)
    rows = first + second
    dual_same = [r for r in second if r["joint_rows"] == r["local_rows"]]
    sizes = {
        r["source"]: r["arrivals"]
        for r in read(SCREEN / "discovery.json")["crowd_sessions"]
        if r["arrivals"]
    }
    sums = Counter()
    for r in rows:
        sums[r["id"].split("/")[0]] += r["saved_ms"]
    total = sum(sums.values())
    N = sum(sizes.values())
    assert N == p["arrivals"] and len(sums) == 10
    arr = np.array([[v, sums[k]] for k, v in sizes.items()])
    draws = np.random.default_rng(92071).integers(len(arr), size=(10000, len(arr)))
    ci = np.quantile(arr[draws, 1].sum(1) / arr[draws, 0].sum(1), [0.025, 0.975])
    omit = [(total - sums[k]) / (N - sizes[k]) for k in sums]
    fresh = dict(
        checks=len(controls),
        stock_exact=sum(
            c["stock_logit_max"] == c["stock_cache_max"] == 0 for c in controls
        ),
        stock_top_equal=sum(c["stock_top_equal"] for c in controls),
        max_stock_logit=max(c["stock_logit_max"] for c in controls),
        max_stock_cache=max(c["stock_cache_max"] for c in controls),
        reject_exact=sum(
            c["reject_cache_max"] == c["reject_logit_max"] == 0 for c in controls
        ),
        max_reject_logit=max(c["reject_logit_max"] for c in controls),
        max_reject_cache=max(c["reject_cache_max"] for c in controls),
    )
    out = dict(
        panel=digest(OUT / "panel.json"),
        raw=digest(OUT / "raw.json"),
        cost=read(OUT / "cost.json"),
        all_switches=summarize(rows),
        ordinary_to_verify=summarize(first),
        verify_to_verify=summarize(second),
        total_saved_ms=total,
        per_arrival_ms=total / N,
        cluster_interval_ms=ci.tolist(),
        leave_one_switched_recording_out_range_ms=[min(omit), max(omit)],
        dual_more_equal_less=[
            sum(r["joint_rows"] > r["local_rows"] for r in second),
            len(dual_same),
            sum(r["joint_rows"] < r["local_rows"] for r in second),
        ],
        accepted_range=[
            min(r["joint_rows"] for r in rows),
            max(r["joint_rows"] for r in rows),
        ],
        sessions_with_positive_total=sum(x > 0 for x in sums.values()),
        agreements=20,
        card_disagreements=card_mismatches,
        forced_fresh=fresh,
        rows=rows,
    )
    keep(OUT / "analysis.json", out)
    for k in [
        "all_switches",
        "ordinary_to_verify",
        "verify_to_verify",
        "per_arrival_ms",
        "cluster_interval_ms",
        "leave_one_switched_recording_out_range_ms",
        "dual_more_equal_less",
        "accepted_range",
        "forced_fresh",
        "card_disagreements",
        "sessions_with_positive_total",
    ]:
        print(k, out[k])


if __name__ == "__main__":
    main()
