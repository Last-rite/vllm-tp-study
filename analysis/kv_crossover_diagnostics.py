"""Explain crossover outcomes using a frozen carry-forward comparator and true-count diagnostic."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_crossover_sources import STREAM
from analysis.kv_crossover_screen import FRAME, settings
from analysis.kv_recurrence_score import predictions
from analysis.kv_crossover_measure import LOCK, OUT, PROBE, STAGES, time_case
from analysis.kv_joint_finish import choose, FIT_MS
from analysis.kv_joint_finish_breakpoints import observed, cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, private_rows

PLAN = OUT / "hardware-diagnostics.md"
CARRY = OUT / "carry-choices.json"


def gains_at_counts(counts, fit):
    return [fit["offset"] + fit["slope"] * n / 4096 for n in counts]


def lock():
    data = read(LOCK)
    assert data["priors"] == digest(PROBE)
    fit = read(FIT_MS)
    cases = {}
    for r in data["rows"]:
        counts = [d["past"] for d in r["ds"]]
        estimates = gains_at_counts(counts, fit)
        gap = r["wait"][1] - r["wait"][0]
        cases[r["id"]] = dict(
            past=counts,
            gain_ms=estimates,
            observed=choose(gap, estimates, r["ordinal"] % 2),
            equal=choose(0.0, estimates, r["ordinal"] % 2),
        )
    keep(
        CARRY,
        dict(plan=digest(PLAN), primary=digest(LOCK), fit=digest(FIT_MS), rows=cases),
    )


def census():
    """Tighten full-frame bounds using only these already-measured origin/prior pairs."""
    locked = read(LOCK)
    priors = {}
    for r in locked["rows"]:
        for d in r["ds"]:
            assert priors.setdefault(d["prior"], d["past"]) == d["past"]
    _, _, _, models, cal, fit, _ = settings()
    frame = private_rows(FRAME)["natural"]
    groups = defaultdict(list)
    for r in frame:
        groups[r["tag"]].append(r)
    resolved = []
    for tag, rows in groups.items():
        views = None
        for r in rows:
            options = []
            for d in r["ds"]:
                if d["prior"] not in priors:
                    options.append(d["extremes"])
                    continue
                if views is None:
                    views = private_rows(STREAM / (tag + ".json.gz"))["views"]
                pred = predictions(
                    r,
                    d["origin"],
                    d["last"],
                    r["target"],
                    priors[d["prior"]],
                    views,
                    models,
                    cal,
                )
                clipped = np.clip(pred["history"], 0, (r["size"] - 32) / 4096)
                options.append([float(fit["offset"] + fit["slope"] * clipped)])
            gap = r["wait"][1] - r["wait"][0]
            acts = sorted({choose(gap, g, r["ordinal"] % 2) for g in product(*options)})
            m = choose(gap, [d["meta"] for d in r["ds"]], r["ordinal"] % 2)
            resolved.append(dict(id=r["id"], metadata=m, history_possibilities=acts))
    counts = Counter()
    for x in resolved:
        a, m = x["history_possibilities"], x["metadata"]
        counts["identical_action"] += a == [m]
        counts["different_action"] += m not in a
        counts["ambiguous_action"] += m in a and len(a) > 1
        counts["identical_destination"] += all(i // 2 == m // 2 for i in a)
    assert counts["identical_destination"] + locked[
        "worker_changes_on_full_frame"
    ] == len(frame)
    assert sum(
        counts[k] for k in ("identical_action", "different_action", "ambiguous_action")
    ) == len(frame)
    atomic_json(
        OUT / "full-frame-action-bounds.json",
        dict(
            choices=digest(LOCK),
            frame=digest(FRAME),
            counts=dict(counts),
            rows=resolved,
        ),
    )
    print(dict(counts))


def report():
    carry, primary, outcome = read(CARRY), read(LOCK), read(OUT / "results.json")
    assert carry["primary"] == outcome["decisions"] == digest(LOCK)
    assert carry["fit"] == digest(FIT_MS) and carry["plan"] == digest(PLAN)
    bank = {}
    for name in ("natural", "controlled"):
        stage, seal, _ = STAGES[name]
        if read(seal)["rows"]:
            path = OUT / (stage + "-raw.json")
            assert outcome["receipts"][name]["files"]["raw.json"] == digest(path)
            bank.update({row["id"]: row for row in read(path)["rows"]})
    cases = {r["id"]: r for r in primary["rows"] if time_case(r)}
    fit = read(FIT_MS)
    by = {}
    for group, rows in outcome["rows"].items():
        arm = group.split("/")[1]
        items = []
        sums = defaultdict(float)
        for item in rows:
            x = item["comparison"]
            r = cases[item["id"]]
            g = observed(r, bank, paired_dense=True)
            past = carry["rows"][r["id"]]
            acts = dict(
                x["actions"],
                carry=past[arm],
                best=x["hindsight"],
                current_count=choose(
                    x["gap_ms"],
                    gains_at_counts(x["actual_accepted"], fit),
                    r["ordinal"] % 2,
                ),
            )
            saved = {}
            for key, a in acts.items():
                d = cost_difference(acts["fresh"], a, x["gap_ms"], g)
                saved[key] = float(np.median(d))
                sums[key] += saved[key]
            items.append(
                dict(
                    id=r["id"],
                    repo=r["repo"],
                    favored_worker=r.get("favored_worker"),
                    past=past["past"],
                    current=x["actual_accepted"],
                    predicted_history_ms=[d["hist"] for d in r["ds"]],
                    predicted_metadata_ms=[d["meta"] for d in r["ds"]],
                    predicted_at_current_count_ms=gains_at_counts(
                        x["actual_accepted"], fit
                    ),
                    measured_ms=x["margins_ms"],
                    actions=acts,
                    saving_over_fresh_ms=saved,
                )
            )
        by[group] = dict(totals_ms=dict(sums), cases=items)
    atomic_json(
        OUT / "diagnostics.json",
        dict(carry=digest(CARRY), outcomes=digest(OUT / "results.json"), groups=by),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("lock", "census", "report"))
    {"lock": lock, "census": census, "report": report}[p.parse_args().action]()
