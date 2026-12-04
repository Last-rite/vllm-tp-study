"""Compare workloads using sealed dispatch records and existing H100 timings."""

import json
from pathlib import Path
from statistics import median


RESULTS = Path(__file__).resolve().parents[1] / "results" / "kv"


def load(study, name):
    return json.loads((RESULTS / study / (name + ".json")).read_text())


def opportunities(workers):
    eligible = [pair for pair in workers if any(pair)]
    return {
        "arrivals": len(workers),
        "either_worker_has_donor": len(eligible),
        "dynamo_worker_has_donor": sum(first for first, _ in eligible),
        "alternate_worker_only": sum(not first for first, _ in eligible),
    }


def coding():
    study = "four_arm_scale"
    snapshots = load(study, "snapshots")["rows"]
    decisions = {r["id"]: r["actions"]["B"] for r in load(study, "decisions")["rows"]}
    workers = []
    for r in snapshots:
        w = r["native"]
        workers.append(tuple(r["origins"][j] is not None for j in (w, 1 - w)))
    accepted = []
    for card in load(study, "service-raw")["cards"]:
        counts = {
            r["id"]: r["accepted"][str(decisions[r["id"]])]
            for r in card["rows"]
            if decisions[r["id"]] % 2
        }
        accepted.append(counts)
    assert len(accepted) == 2 and accepted[0] == accepted[1]
    return dict(
        **opportunities(workers),
        B_verified=len(accepted[0]),
        B_median_accepted_rows=median(accepted[0].values()),
    )


def time_components(summary, first, second):
    # T is measured service and G is the measured saving versus ordinary
    # prefill on the selected worker. Both published means use the same strata.
    times = summary["mean_ms"]
    gains = summary["saved_vs_same_worker_ordinary_ms"]
    placement = (times[first] + gains[first][0]) - (times[second] + gains[second][0])
    verification = gains[second][0] - gains[first][0]
    total = summary["comparisons"][second + "_vs_" + first]["saved_ms"]
    assert abs(placement + verification - total) < 1e-8
    return dict(
        ordinary_placement_ms=placement, verification_ms=verification, saved_ms=total
    )


def support():
    study = "docqa_scale"
    frame = load(study, "frame")["rows"]
    upstream = load(study, "upstream")["workers"]
    decisions = load(study, "decisions")["rows"]
    summaries = load(study, "results")["summary"]
    past = {
        (r["i"], r["n"]): r for c in load(study, "past-raw")["cards"] for r in c["rows"]
    }
    out = {}
    for n in (2048, 512):
        workers, prefix_losses, neutral_rows, observed_joint_rows = [], [], [], []
        for e in decisions:
            if e["source"] != "Doc2Dial" or e["n"] != n:
                continue
            i = e["i"]
            f = frame[i]
            w = upstream[i]
            selected = e["choices"]
            assert selected["A_plus"] // 2 == w == selected["A_star"] // 2
            origins = f["sizes"][str(n)]["workers"]
            workers.append(tuple(origins[j][0] is not None for j in (w, 1 - w)))
            if selected["B"] // 2 != w:
                prefix_losses.append(f["pre"][w] - f["pre"][1 - w])
            if (i, n) in past:
                r = past[i, n]
                neutral_rows.append(n - r["failed"])
                if selected["B"] == 2 * r["w"] + 1:
                    observed_joint_rows.append(n - r["failed"])
        summary = summaries[f"Doc2Dial/{n}"]
        out[n] = dict(
            **opportunities(workers),
            switches=len(prefix_losses),
            shorter_prefix=sum(loss > 0 for loss in prefix_losses),
            median_prefix_loss=median(prefix_losses),
            neutral_verified=len(neutral_rows),
            neutral_median_accepted=median(neutral_rows),
            B_verified_on_observed_worker=len(observed_joint_rows),
            B_median_accepted_on_observed_worker=median(observed_joint_rows),
            timing={
                f"{b}_vs_{a}": time_components(summary, a, b)
                for a, b in (("A_plus", "B"), ("B", "C"), ("A_star", "C"))
            },
        )
    return out


if __name__ == "__main__":
    print(json.dumps({"OpenHands_2048": coding(), "Doc2Dial": support()}, indent=2))
