"""Recompute reviewer-facing endpoints from rebuttal/experiments at 1acca42. Run at its root."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
import numpy as np

DATA = Path("results/rebuttal")
OUT = Path(__file__).with_name("timing_checks.json")


def read(p):
    return json.loads(p.read_text())


def main():
    blocks = {}
    for p in sorted((DATA / "e3/raw").glob("m*-*.json")):
        for b in read(p)["blocks"]:
            key = b["seed"], b["load"], b["arm"]
            assert (
                key not in blocks
                and b["requests"] == b["completed"] == len(b["rows"])
                and b["unfinished"] == 0
            )
            blocks[key] = b["rows"]
    loads = {}
    for load in (0.5, 0.75, 0.9):
        seeds = sorted({s for s, ld, arm in blocks if ld == load})
        for arm in ("local", "joint"):
            per_seed = []
            for seed in seeds:
                rows = blocks[seed, load, arm]
                assert [r["rid"] for r in rows] == [
                    r["rid"] for r in blocks[seed, load, "local"]
                ]
                times = np.array([(r["received"] - r["scheduled"]) / 1e6 for r in rows])
                per_seed.append(
                    dict(
                        p50=float(np.percentile(times, 50)),
                        p95=float(np.percentile(times, 95)),
                        p99=float(np.percentile(times, 99)),
                        mean=mean(times),
                        service=mean(
                            (r["worker_end"] - r["worker_start"]) / 1e6 for r in rows
                        ),
                        queue=mean((r["worker_start"] - r["sent"]) / 1e6 for r in rows),
                    )
                )
            loads[f"{load}:{arm}"] = {
                k: mean(x[k] for x in per_seed) for k in per_seed[0]
            }
    transfer = {}
    for label, seeds in [
        ("square1", range(73101, 73105)),
        ("square2", range(73106, 73110)),
    ]:
        ordinary = defaultdict(list)
        verifies = []
        for (s, ld, _), rows in blocks.items():
            if ld != 0.9 or s not in seeds:
                continue
            for r in rows:
                service = (r["worker_end"] - r["worker_start"]) / 1e6
                key = s, r["rid"]
                if r["verified"]:
                    verifies.append((key, r["gains"][r["worker"]], service))
                else:
                    ordinary[key].append(service)
        pairs = [
            (key[1], pred, median(ordinary[key]) - service)
            for key, pred, service in verifies
            if key in ordinary
        ]
        x, y = np.array([t[1:] for t in pairs]).T
        transfer[label] = dict(
            repeated_comparisons=len(pairs),
            unique_requests=len({t[0] for t in pairs}),
            predicted_ms=float(x.mean()),
            observed_service_difference_ms=float(y.mean()),
            pearson_r=float(np.corrcoef(x, y)[0, 1]),
        )
    timed = read(DATA / "e1/numerator-timing.json")["rows"]
    moves = [
        r["comparisons"]["A_plus"]["saving"]
        for r in timed
        if r["stratum"] == "shared_move"
    ]
    assert len(moves) == 24
    delays = {t: sum(g > t for g in moves) for t in (0, 25, 50, 100)}
    retail_dir = Path("results/kv/retail")
    retail = read(retail_dir / "results.json")
    panel = read(retail_dir / "panel.json")["rows"]
    contrasts = {}
    for frame in ("balanced", "sticky"):
        arms = [row["actions"] for row in panel if row["frame"] == frame]
        pairs = retail[frame]["all"]["pairs"]
        saved = {k: v["saved_ms_per_request"] for k, v in pairs.items()}
        contrasts[frame] = dict(
            donors=len(arms),
            guard_vetoes=sum(r["F"] != r["G"] for r in arms),
            different_from_local=sum(r["A_plus"] != r["G"] for r in arms),
            guard_saves_vs_follow_ms=saved["F->B"] - saved["G->B"],
            guard_saves_vs_joint_ms=-saved["G->B"],
            guard_saves_vs_local_ms=saved["A_plus->B"] - saved["G->B"],
        )
    source = read(Path("results/kv/openhands_final/panel.json"))["rows"]
    geometry = {}
    for tag in ("stay", "shared_move"):
        rows = [r for r in source if r["stratum"] == tag]
        lost = [
            r["states"][r["native"]]["prefix"] - r["states"][1 - r["native"]]["prefix"]
            for r in rows
        ]
        geometry[tag] = dict(
            n=len(rows),
            median_forfeit=median(lost),
            zero=lost.count(0),
            native_span_fully_uncovered=sum(
                r["states"][r["native"]]["prefix"] <= r["start"] for r in rows
            ),
        )
    OUT.write_text(
        json.dumps(
            dict(
                loads=loads,
                calibration=transfer,
                openhands_extra_wait_ms=delays,
                retail=contrasts,
                transfer_geometry=geometry,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
