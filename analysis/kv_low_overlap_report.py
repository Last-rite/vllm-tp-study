"""Audit opportunity coverage, lock-to-measure ordering, and paired original-wait decisions."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish_breakpoints import observed, cost_difference
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_trust_choices import pair_key
from analysis.kv_low_overlap_archive import timed_pairs
from analysis.kv_low_overlap_screen import (
    OUT,
    FRAME,
    PRIOR,
    PAST,
    TIME,
    SERVICE,
    DECISIONS,
    COHORTS,
    LOADS,
)
from analysis.kv_low_overlap_sources import SOURCE, PROTOCOL


def price(row, bank):
    acts = row["actions"]
    matched = []
    for d in row["ds"]:
        if d:
            k = pair_key(d, row["target"])
            if k not in bank:
                return None
            v = bank[k]
            assert v["N"] == 4096 and v["n"] == row["size"] - 32
            assert all(
                len(a) == 8 and np.isfinite(a).all() and min(a) > 0
                for a in v["timing"].values()
            )
            assert 0 <= v["failed"]["anchor"] <= v["n"]
            matched.append(
                dict(
                    key=k,
                    same_next_token=v["quality"]["anchor"]["same_top"],
                    candidate_rows=v["n"],
                    current_failed=v["failed"]["anchor"],
                )
            )
    gains = observed(row, bank)
    out = {}
    for left in ("history", "metadata", "fresh"):
        delta = cost_difference(acts[left], acts["gate"], row["gap"], gains)
        assert delta is not None
        out[left] = dict(
            ms=float(np.median(delta)),
            repeat_range_ms=[float(min(delta)), float(max(delta))],
        )
    return dict(comparisons=out, matched=matched)


def interval_summary(rows):
    distances = [r["distance_rows"] for r in rows if "distance_rows" in r]
    directions = Counter()
    evidence = []
    for r in rows:
        if "distance_rows" not in r:
            continue
        n = r["size"] - 32
        low, high = r["different_counts"]
        d = next(d for d in r["ds"] if d)
        if low == 0 and high == n:
            directions["any_count"] += 1
        else:
            directions["at_or_above" if low else "at_or_below"] += 1
            threshold = low if low else high
            evidence.append(
                (100 * d["past"] / n, 100 * threshold / n, 100 * r["distance_rows"] / n)
            )
    return dict(
        direction=dict(directions),
        median_percent_of_candidate_span=dict(
            zip(
                (
                    "observed_accepted",
                    "disagreement_threshold",
                    "distance_to_disagreement",
                ),
                np.median(evidence, axis=0).tolist(),
                strict=True,
            )
        )
        if evidence
        else None,
        single_donor=sum("different_counts" in r for r in rows),
        measured=len(distances),
        within_32=sum(d <= 32 for d in distances),
        min_median_max_rows=np.quantile(distances, [0, 0.5, 1]).tolist()
        if distances
        else None,
    )


def summarize(rs, n, counts, bank):
    changed = [r for r in rs if r["changed"] is True]
    unknown = sum(r["changed"] is None for r in rs)
    details = []
    family_ms = defaultdict(float)
    for r in changed:
        v = price(r, bank)
        if v:
            family_ms[r["repo"]] += v["comparisons"]["history"]["ms"]
        details.append(
            dict(
                id=r["id"],
                target=r["target"],
                repo=r["repo"],
                tag=r["tag"],
                ordinal=r["ordinal"],
                actions=r["actions"],
                gap_ms=r["gap"],
                price=v,
            )
        )
    complete = unknown == 0 and all(d["price"] is not None for d in details)
    sums = {
        k: sum(d["price"]["comparisons"][k]["ms"] for d in details if d["price"])
        for k in ("history", "metadata", "fresh")
    }
    moves = [
        r for r in changed if r["actions"]["history"] // 2 != r["actions"]["gate"] // 2
    ]
    assert (
        counts["low"] == counts["certified"] + len(rs)
        and counts["eligible"] >= counts["low"]
    )
    return dict(
        **counts,
        potential=len(rs),
        resolved_same=len(rs) - unknown - len(changed),
        unknown=unknown,
        changed=len(changed),
        changed_families=sorted({r["repo"] for r in changed}),
        worker_changes=len(moves),
        priced=sum(d["price"] is not None for d in details),
        changed_stratum_priced_sum_ms=sums,
        complete=complete,
        gate_over_history_us_per_all_arrivals=1000 * sums["history"] / n
        if n and complete
        else None,
        measured_gate_over_history_ms_by_family=dict(family_ms),
        boundary=interval_summary(rs),
        details=details,
    )


def load_membership(rows):
    groups = defaultdict(set)
    for r in rows:
        groups[(r["tag"], r["ordinal"])].add(r["load"])
    return dict(Counter(",".join(str(q) for q in sorted(v)) for v in groups.values()))


def main():
    design = read(SERVICE)
    f = private_rows(FRAME)
    locked = private_rows(DECISIONS)
    assert f["protocol"] == digest(PROTOCOL) and f["sources"] == digest(SOURCE)
    assert design["choices"] == digest(DECISIONS) and locked["frame"] == read(PRIOR)[
        "frame"
    ] == digest(FRAME)
    assert locked["priors"] == digest(PRIOR)
    rows = locked["rows"]
    assert {r["id"] for r in rows} == {r["id"] for r in f["rows"]} and len(rows) == len(
        f["rows"]
    )
    bank = timed_pairs()
    assert set(design["previously_timed"]) <= bank.keys()
    if design["rows"]:
        raw = read(OUT / (TIME + "-raw.json"))
        assert raw["design"] == digest(SERVICE)
        for x, y in zip(design["rows"], raw["rows"], strict=True):
            assert x["id"] == y["id"] and x["length"] == y["n"] and x["id"] not in bank
            bank[x["id"]] = y
    jobs = {}
    for seal, stage in ((PRIOR, PAST), (SERVICE, TIME)):
        if read(seal)["rows"]:
            a = read(OUT / (stage + "-accounting.json"))
            assert a["state"] == "COMPLETED" and a["exit"] == "0:0"
            assert a["files"]["raw.json"] == digest(OUT / (stage + "-raw.json"))
            assert a["files"]["inputs.sha256"] == digest(
                OUT / (stage + "-inputs.sha256")
            )
            jobs[stage] = a
    if read(PRIOR)["rows"]:
        assert locked["prior_raw"] == jobs[PAST]["files"]["raw.json"]
    report = {}
    for load in LOADS:
        agg = sum((Counter(s["counts"][str(load)]) for s in f["segments"]), Counter())
        loadrows = [r for r in rows if r["load"] == load]
        sets = {}
        for group in (*COHORTS, "all"):
            which = COHORTS if group == "all" else [group]
            sub = [r for r in loadrows if r["cohort"] in which]
            counts = {
                k: sum(agg[c + "/" + a] for c in which)
                for k, a in (
                    ("eligible", "eligible"),
                    ("low", "low"),
                    ("certified", "low_certified_equal"),
                )
            }
            assert len(sub) == sum(agg[c + "/possible"] for c in which)
            sets[group] = summarize(
                sub, agg["arrivals"] if group == "all" else None, counts, bank
            )
            for k in ("eligible_families", "low_families"):
                sets[group][k] = len(
                    {
                        v
                        for s in f["segments"]
                        for c in which
                        for v in s[k].get(f"{load}/{c}", [])
                    }
                )
        report[str(load)] = dict(
            arrivals=agg["arrivals"],
            structural=agg["structural"],
            bootstrap=agg["bootstrap"],
            strata=sets,
        )
        a = sets["all"]
        print(
            load,
            agg["arrivals"],
            {
                k: a[k]
                for k in (
                    "eligible",
                    "low",
                    "potential",
                    "changed",
                    "unknown",
                    "priced",
                    "worker_changes",
                    "boundary",
                )
            },
        )
    atomic_json(
        OUT / "results.json",
        dict(
            design=digest(SERVICE),
            locked=digest(DECISIONS),
            jobs=jobs,
            loads=report,
            source_segments=len(f["segments"]),
            potential_load_membership=load_membership(rows),
            changed_load_membership=load_membership([r for r in rows if r["changed"]]),
            unique_potential_arrivals=len({(r["tag"], r["ordinal"]) for r in rows}),
            unique_changed_arrivals=len(
                {(r["tag"], r["ordinal"]) for r in rows if r["changed"]}
            ),
            earlier_counts=len(read(PRIOR)["archived"]),
            new_counts=len(read(PRIOR)["rows"]),
            new_service_pairs=len(design["rows"]),
        ),
    )


if __name__ == "__main__":
    main()
