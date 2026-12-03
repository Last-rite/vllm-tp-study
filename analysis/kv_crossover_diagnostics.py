"""Explain crossover outcomes using a frozen carry-forward comparator and true-count diagnostic."""

import argparse
from collections import defaultdict
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_crossover_measure import LOCK, OUT, PROBE, STAGES, time_case
from analysis.kv_joint_finish import choose, FIT_MS
from analysis.kv_joint_finish_breakpoints import observed, cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json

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
    p.add_argument("action", choices=("lock", "report"))
    {"lock": lock, "report": report}[p.parse_args().action]()
