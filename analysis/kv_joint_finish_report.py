"""Separate trace-wide routing decisions from newly measured conditional completion costs."""

import argparse
from collections import Counter
from itertools import product
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_joint_finish import (
    OUT,
    PROTO,
    POPS,
    LOCK,
    ROSTER_TIME,
    GRID,
    choose,
    FIT_MS,
    PAST,
)
from analysis.kv_joint_finish_lock import STAGE


def summarize_rows(rs, g=None):
    c = Counter()
    diff_families = set()
    switch_families = set()
    for r in rs:
        parity = r["ordinal"] % 2
        gap = r["waits"][1] - r["waits"][0] if g is None else g
        meta = choose(gap, r["m"], parity)
        if g is None:
            v = r.get("actual")
        else:
            v = r["grid"][GRID.index(g)] if r["complete"] else None
        if v is None:
            poss = {
                choose(gap, x, parity)
                for x in product(*(d["extremes"] if d else [None] for d in r["ds"]))
            }
            if len(poss) == 1:
                v = [meta, next(iter(poss)), choose(gap, [None, None], parity)]
        c["total"] += 1
        c["complete_histories"] += r["complete"]
        if v is None:
            c["unresolved"] += 1
            continue
        a, b, fresh = v
        assert a == meta
        placement = a // 2 != b // 2
        changed = a != b
        c["resolved"] += 1
        c["different_workers"] += placement
        c["different_actions"] += changed
        c["metadata_verify"] += a % 2
        c["history_verify"] += b % 2
        c["metadata_changes_worker_vs_fresh"] += a // 2 != fresh // 2
        c["history_changes_worker_vs_fresh"] += b // 2 != fresh // 2
        if changed:
            diff_families.add(r["repo"])
        if placement:
            switch_families.add(r["repo"])
    return dict(
        c,
        action_families=sorted(diff_families),
        worker_families=sorted(switch_families),
    )


def decisions():
    frame = private_rows(POPS)
    locked = private_rows(LOCK)
    rs = locked["rows"]
    assert locked["frame"] == digest(POPS)
    out = {}
    for panel in ("natural", "controlled"):
        group = [r for r in rs if r["panel"] == panel]
        out[panel] = dict(
            primary=summarize_rows(group),
            grid={str(g): summarize_rows(group, g) for g in GRID},
            by_topology={
                t: summarize_rows([r for r in group if r["topology"] == t])
                for t in sorted({r["topology"] for r in group})
            },
            repositories=len({r["repo"] for r in group}),
        )
    atomic_json(
        OUT / "exposure.json",
        dict(choices=digest(LOCK), source=frame["stats"], panels=out),
    )
    for p, d in out.items():
        print(p, d["primary"], flush=True)


def price():
    decisions()
    locked = private_rows(LOCK)
    spec = read(ROSTER_TIME)
    assert spec["choices"] == digest(LOCK)
    sel = {r["id"]: r for r in locked["rows"]}
    raw = OUT / (STAGE + "-raw.json")
    ds = read(raw)
    assert ds["design"] == digest(ROSTER_TIME)
    timings = {}
    quality = Counter()
    for e, r in zip(spec["rows"], ds["rows"], strict=True):
        assert e["id"] == r["id"] and e["length"] == r["n"] and r["N"] == 4096
        arms = r["timing"]
        assert set(arms) == {"dense", "anchor", "upper", "anchor_fresh"}
        assert all(
            len(v) == 8 and np.all(np.isfinite(v)) and min(v) > 0 for v in arms.values()
        )
        timings[e["id"]] = r
        quality["donor_pairs"] += 1
        quality["anchor_top1_agrees"] += r["quality"]["anchor"]["same_top"]
        quality["forced_fresh_top1_agrees"] += r["quality"]["anchor_fresh"]["same_top"]
        quality["flags_compared"] += r["n"]
        quality["flag_changes"] += r["flip"]
    results = []
    for selection in spec["requests"]:
        r = sel[selection["id"]]
        donor = [
            timings[fingerprint(d["origin"], r["target"])] if d else None
            for d in r["ds"]
        ]
        dense = np.median([v["timing"]["dense"] for v in donor if v], axis=0)
        ab = [np.array(v["timing"]["anchor"]) if v else None for v in donor]
        output = dict(
            id=r["id"],
            repo=r["repo"],
            panel=r["panel"],
            selection=selection["selection"],
            ordinal=r["ordinal"],
            modeled_waits_ms=r["waits"],
            topology=r["topology"],
            actual_accepted=[
                v["n"] - v["failed"]["anchor"] if v else None for v in donor
            ],
            forecast_saving_ms={"metadata": r["m"], "history": r["h"]},
            dense_median_ms=float(np.median(dense)),
            measured_donor_savings_ms=[
                float(np.median(dense - x)) if x is not None else None for x in ab
            ],
        )

        def calc(g, actions):
            wait = [max(0.0, -g), max(0.0, g)]
            times = {w * 2: dense + wait[w] for w in (0, 1)}
            for w in (0, 1):
                if ab[w] is not None:
                    times[2 * w + 1] = ab[w] + wait[w]
            med = {a: float(np.median(t)) for a, t in times.items()}
            best = min(med, key=lambda a: (med[a], a % 2, a // 2 != r["ordinal"] % 2))
            a, b, f = actions

            def diff(p, q):
                return (times[p] - times[q]).tolist()

            return dict(
                actions=actions,
                oracle=best,
                history_vs_metadata_ms=diff(a, b),
                history_vs_fresh_ms=diff(f, b),
                metadata_vs_fresh_ms=diff(f, a),
                oracle_vs_fresh_ms=diff(f, best),
                oracle_vs_history_ms=diff(b, best),
            )

        output["primary"] = calc(r["waits"][1] - r["waits"][0], r["actual"])
        output["grid"] = {
            str(g): calc(g, act) for g, act in zip(GRID, r["grid"], strict=True)
        }
        results.append(output)

    def aggregate(group, k):
        metrics = (
            "history_vs_metadata_ms",
            "history_vs_fresh_ms",
            "metadata_vs_fresh_ms",
            "oracle_vs_fresh_ms",
            "oracle_vs_history_ms",
        )
        values = {
            m: [
                float(np.median((r["primary"] if k is None else r["grid"][str(k)])[m]))
                for r in group
            ]
            for m in metrics
        }
        summary = {m: float(np.mean(v)) for m, v in values.items()}
        for m in ("history_vs_metadata_ms", "history_vs_fresh_ms"):
            v = values[m]
            families = {r["repo"] for r in group}
            omit = (
                [
                    np.mean(
                        [x for x, r in zip(v, group, strict=True) if r["repo"] != f]
                    )
                    for f in families
                ]
                if len(families) > 1
                else []
            )
            summary[m + "_leave_one_repo_range"] = (
                [float(min(omit)), float(max(omit))] if omit else None
            )
            # Within-input repeated timing noise, conditional on the fixed case roster.
            rng = np.random.default_rng(6823)
            boot = []
            for r in group:
                arr = np.array((r["primary"] if k is None else r["grid"][str(k)])[m])
                boot.append(np.median(arr[rng.integers(8, size=(4000, 8))], axis=1))
            summary[m + "_within_input_95"] = np.quantile(
                np.mean(boot, axis=0), [0.025, 0.975]
            ).tolist()
        return summary

    panels = {}
    for panel in ("controlled", "natural"):
        rr = [r for r in results if r["panel"] == panel]
        panels[panel] = dict(
            requests=len(rr),
            repositories=len({r["repo"] for r in rr}),
            primary=aggregate(rr, None),
            grid={str(g): aggregate(rr, g) for g in GRID},
        )
    out = dict(
        protocol=digest(PROTO),
        decisions=digest(LOCK),
        design=digest(ROSTER_TIME),
        raw=digest(raw),
        quality=dict(quality),
        calibration=digest(FIT_MS),
        accounting={n: read(OUT / (n + "-accounting.json")) for n in (PAST, STAGE)},
        rows=results,
        panels=panels,
    )
    atomic_json(OUT / "completion.json", out)
    for panel, r in panels.items():
        print(panel, r["primary"])
    print("quality", quality)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("decisions", "price"))
    {"decisions": decisions, "price": price}[p.parse_args().action]()
