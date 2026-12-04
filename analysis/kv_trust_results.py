"""Price the precommitted held-out forecasts and decisions, retaining unresolved choices explicitly."""

import argparse
from collections import Counter
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_trust_inputs import OUT
from analysis.kv_trust_screen import (
    FRAME,
    PRIOR,
    COUNT,
    TARGET,
    TIME,
    SERVICE,
    PAST,
    read_measurements,
    GRID,
)
from analysis.kv_trust_choices import LOCK, pair_key
from analysis.kv_joint_finish_breakpoints import observed, cost_difference


def count_stats(rows):
    if not rows:
        return {}
    groups = {r["repo"] for r in rows}
    assert len(groups) == len(rows)
    cols = {
        a: np.array([r["error"][a] for r in rows])
        for a in ("metadata", "history", "gate", "carry")
    }
    rng = np.random.default_rng(642150)
    ix = rng.integers(len(rows), size=(10000, len(rows)))

    def gain(a, b):
        v = cols[a] - cols[b]
        rem = (v.sum() - v) / (len(v) - 1) if len(v) > 1 else []
        return dict(
            mean=float(v.mean()),
            repository_95=np.quantile(v[ix].mean(axis=1), [0.025, 0.975]).tolist(),
            leave_one_out=[float(min(rem)), float(max(rem))] if len(rem) else None,
        )

    sub = {}
    for label in (False, True):
        rs = [r for r in rows if r["trust"] == label]
        if rs:
            deltas = np.array([r["actual"] - r["past"] for r in rs])
            sub[str(label)] = dict(
                n=len(rs),
                avg_signed_change=float(deltas.mean()),
                avg_abs_change=float(abs(deltas).mean()),
                mean_similarity=float(np.mean([r["similarity"] for r in rs])),
                gain_history_over_metadata=float(
                    np.mean(
                        [r["error"]["metadata"] - r["error"]["history"] for r in rs]
                    )
                ),
            )
    # Diagnostic: preserve history-use frequency but assign it without inspecting context.
    trusted = np.asarray([r["trust"] for r in rows])
    rate = trusted.mean()
    fixed = (1 - rate) * cols["metadata"] + rate * cols["history"] - cols["gate"]
    drawrate = trusted[ix].mean(axis=1)
    placebo = (
        (1 - drawrate) * cols["metadata"][ix].mean(axis=1)
        + drawrate * cols["history"][ix].mean(axis=1)
        - cols["gate"][ix].mean(axis=1)
    )
    similarity_control = dict(
        expected_extra_error_if_shuffled=float(fixed.mean()),
        repository_95=np.quantile(placebo, [0.025, 0.975]).tolist(),
    )
    return dict(
        similarity_control=similarity_control,
        n=len(rows),
        trusted=sum(r["trust"] for r in rows),
        errors={a: float(v.mean()) for a, v in cols.items()},
        vs_metadata=gain("metadata", "gate"),
        vs_history=gain("history", "gate"),
        subgroups=sub,
    )


def counts():
    lock = private_rows(LOCK)
    assert read(TARGET)["choices"] == digest(LOCK)
    truth = read_measurements(TARGET, COUNT)
    results = {}
    details = {}
    for name, ids in lock["strata"].items():
        panel = []
        for k in ids:
            r = lock["states"][k]
            v = truth[pair_key(r, r["target"])]
            pred = {a: y * 4096 for a, y in r["pred"].items()}
            pred["gate"] = pred["history" if r["trust"] else "metadata"]
            pred["carry"] = r["past"]
            row = dict(
                r,
                actual=v,
                predicted_rows=pred,
                error={a: abs(y - v) for a, y in pred.items()},
            )
            panel.append(row)
            details[k] = row
        results[name] = count_stats(panel)
    keep = OUT / "count-results.json"
    atomic_json(
        keep,
        dict(
            choices=digest(LOCK),
            counts=digest(OUT / (COUNT + "-raw.json")),
            panels=results,
            rows=details,
            pair_overlaps={
                a + "_" + b: len(set(x) & set(y))
                for a, x in lock["strata"].items()
                for b, y in lock["strata"].items()
                if a < b
            },
        ),
    )
    print(
        {
            a: {
                k: v
                for k, v in r.items()
                if k in ("n", "trusted", "errors", "vs_metadata", "vs_history")
            }
            for a, r in results.items()
        },
        flush=True,
    )


def timing_bank():
    spec = read(SERVICE)
    assert spec["choices"] == digest(LOCK)
    if not spec["rows"]:
        return {}
    raw = read(OUT / (TIME + "-raw.json"))
    assert raw["design"] == digest(SERVICE)
    bank = {}
    for r, x in zip(spec["rows"], raw["rows"], strict=True):
        assert r["id"] == x["id"] and r["length"] == x["n"] and x["N"] == 4096
        assert set(x["timing"]) == {"dense", "anchor", "upper", "anchor_fresh"}
        assert all(
            len(v) == 8 and np.all(np.isfinite(v)) and min(v) > 0
            for v in x["timing"].values()
        )
        bank[x["id"]] = x
    return bank


def identical_rules(ds, left, right):
    def expression(d, arm):
        if arm == "fresh":
            return 0.0
        if arm == "metadata" or (arm == "gate" and not d["trust"]):
            return max(0.0, d["meta"])
        if "hist" in d:
            return max(0.0, d["hist"])
        a, b = sorted(max(0.0, s) for s in d["extremes"])
        return a if a == b else ("history", d["prior"])

    return all(not d or expression(d, left) == expression(d, right) for d in ds)


def report():
    rs = private_rows(LOCK)["rows"]
    bank = timing_bank()
    panels = {}
    pairs = [
        ("metadata", "gate"),
        ("history", "gate"),
        ("fresh", "gate"),
        ("metadata", "history"),
        ("fresh", "metadata"),
        ("fresh", "history"),
    ]
    for name in ["observed", *(str(v) for v in GRID)]:
        table = {}
        for left, right in pairs:
            cnt = Counter()
            prices = []
            by = Counter()
            actions = []
            for r in rs:
                v = r["actions"][name]
                a, b = v[left], v[right]
                if a is None or b is None:
                    if identical_rules(r["ds"], left, right):
                        cnt["resolved"] += 1
                        cnt["same"] += 1
                        cnt["same_by_construction"] += 1
                    else:
                        cnt["unresolved"] += 1
                    continue
                cnt["resolved"] += 1
                if a == b:
                    cnt["same"] += 1
                    continue
                cnt["different"] += 1
                cnt["worker_changes"] += a // 2 != b // 2
                vals = observed(r, bank)
                gap = r["gap"] if name == "observed" else int(name)
                delta = cost_difference(a, b, gap, vals)
                if delta is None:
                    cnt["untimed_changes"] += 1
                    continue
                ms = float(np.median(delta))
                prices.append(ms)
                by[r["repo"]] += ms
                actions.append(
                    dict(
                        id=r["id"],
                        repo=r["repo"],
                        target=r["target"],
                        a=a,
                        b=b,
                        ms=ms,
                        repeat_range=[float(delta.min()), float(delta.max())],
                        gap=gap,
                    )
                )
            assert cnt["resolved"] + cnt["unresolved"] == len(rs)
            key = right + "_over_" + left
            table[key] = dict(
                counts=dict(cnt),
                covered_ms=float(sum(prices)),
                by_repo=dict(by),
                relevant_repositories=len(by),
                contributions=actions,
            )
        panels[name] = table
    rc = {
        s: read(OUT / (s + "-accounting.json"))
        for s in (PAST, COUNT, TIME)
        if (OUT / (s + "-accounting.json")).exists()
    }
    assert all(
        r["state"] == "COMPLETED"
        and r["exit"] == "0:0"
        and r["files"]["raw.json"] == digest(OUT / (s + "-raw.json"))
        for s, r in rc.items()
    )
    exposure = private_rows(FRAME)
    before = len(read(PRIOR)["eligible_repositories"])
    audit = dict(
        independent_repositories=before,
        eligible=len(rs),
        total=exposure["counters"]["arrivals"],
        bootstrap=exposure["counters"]["bootstrap"],
        excluded_repos=exposure["excluded_repos"],
        priors=len(read(PRIOR)["rows"]),
        timed_pairs=len(bank),
        counted_pairs=len(read(TARGET)["rows"]),
        receipts=rc,
        gpu_seconds=sum(r["gpu_seconds"] for r in rc.values()),
        top1_same=sum(v["quality"]["anchor"]["same_top"] for v in bank.values()),
        forced_fresh_same=sum(
            v["quality"]["anchor_fresh"]["same_top"] for v in bank.values()
        ),
        differing_flags=sum(v["flip"] for v in bank.values()),
        compared_flags=sum(v["n"] for v in bank.values()),
    )
    atomic_json(
        OUT / "service-results.json",
        dict(lock=digest(LOCK), roster=digest(SERVICE), panels=panels, audit=audit),
    )
    print(
        "natural original wait",
        [
            (k, v["counts"], round(v["covered_ms"], 3))
            for k, v in panels["observed"].items()
        ],
    )
    print(
        "audit",
        audit["gpu_seconds"],
        "H100-seconds",
        audit["top1_same"],
        "/",
        len(bank),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("counts", "report"))
    {"counts": counts, "report": report}[p.parse_args().action]()
