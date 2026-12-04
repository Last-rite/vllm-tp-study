"""Freeze actual joint choices and the matched target timing roster."""

from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import numpy as np
from analysis.kv_joint_finish import (
    OUT,
    POPS,
    FIT_MS,
    PAST,
    PRIOR,
    LOCK,
    ROSTER_TIME,
    GRID,
    choose,
    FIT,
    CAL,
    WORK,
    PRIVATE,
    save_packet,
    submit,
    collect,
)
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM
from analysis.kv_recurrence_score import predictions

STAGE = "joint-finish-service"


def snapshot(row, gap, m, h):
    parity = row["ordinal"] % 2
    return [choose(gap, x, parity) for x in (m, h, [None, None])]


def rank_rows(rows, panel):
    items = []
    for r in rows:
        if r["panel"] != panel or not r["complete"]:
            continue
        grid = [r["actual"]] if panel == "natural" else r["grid"]
        switch = any(a // 2 != b // 2 for a, b, _ in grid)
        mode = any(a != b for a, b, _ in grid)
        group = 0 if switch else (1 if mode else 2)
        pref = max(x for x in r["m"] + r["h"] if x is not None)
        items.append(
            (
                group,
                -pref if group == 2 else 0,
                fingerprint("joint-target-service", r["id"]),
                r,
            )
        )
    selected = []
    seen = set()
    targets = set()
    for group in range(3):
        candidates = sorted((v for v in items if v[0] == group), key=lambda v: v[:3])
        for distinct in (True, False):
            for _, _, _, r in candidates:
                if len(selected) >= 4:
                    return selected
                if r["target"] in targets or (distinct and r["repo"] in seen):
                    continue
                selected.append(
                    dict(r, selection=("worker", "action", "positive-control")[group])
                )
                seen.add(r["repo"])
                targets.add(r["target"])
    return selected


def lock():
    frame = private_rows(POPS)
    fit = read(FIT_MS)
    spec = read(PRIOR)
    past = spec["known"].copy()
    assert digest(POPS) == spec["frame"] and frame["fit"] == digest(FIT_MS)
    priorraw = None
    if spec["rows"]:
        path = OUT / (PAST + "-raw.json")
        d = read(path)
        priorraw = digest(path)
        assert d["design"] == digest(PRIOR)
        for x, y in zip(spec["rows"], d["rows"], strict=True):
            assert (
                x["prior"] == y["id"]
                and x["length"] == y["n"]
                and 0 <= y["failed"] <= y["n"]
            )
            past[y["id"]] = y["failed"]
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    by = defaultdict(list)
    for r in frame["rows"]:
        by[r["panel"], r["tag"]].append(r)
    allrows = []
    for (panel, tag), rs in by.items():
        root = WORK / "natural" if panel == "natural" else STREAM
        views = private_rows(root / (tag + ".json.gz"))["views"]
        cache = {}
        for r in rs:
            m = [d["meta"] if d else None for d in r["ds"]]
            row = dict(
                r, m=m, complete=all(not d or d["prior"] in past for d in r["ds"])
            )
            if row["complete"]:
                h = []
                for d in r["ds"]:
                    if not d:
                        h.append(None)
                        continue
                    key = (d["prior"], r["target"])
                    n = r["size"] - 32
                    if key not in cache:
                        y = predictions(
                            r,
                            d["origin"],
                            d["last"],
                            r["target"],
                            n - past[d["prior"]],
                            views,
                            models,
                            cal,
                        )
                        gain = lambda frac: float(
                            fit["offset"] + fit["slope"] * np.clip(frac, 0, n / 4096)
                        )
                        assert abs(gain(y["metadata"]) - d["meta"]) < 1e-8
                        cache[key] = gain(y["history"])
                    value = cache[key]
                    assert (
                        min(d["extremes"]) - 1e-9 <= value <= max(d["extremes"]) + 1e-9
                    )
                    h.append(value)
                row["h"] = h
                gap = r["waits"][1] - r["waits"][0]
                row["actual"] = snapshot(r, gap, m, h)
                row["grid"] = [snapshot(r, g, m, h) for g in GRID]
                assert row["actual"][0] == r["meta"]
            elif len(r["corners"]) == 1:
                gap = r["waits"][1] - r["waits"][0]
                row["actual"] = [
                    r["meta"],
                    r["corners"][0],
                    choose(gap, [None, None], r["ordinal"] % 2),
                ]
            allrows.append(row)
    atomic_json(
        LOCK,
        dict(frame=digest(POPS), prior=digest(PRIOR), prior_raw=priorraw, rows=allrows),
    )
    selected = rank_rows(allrows, "natural") + rank_rows(allrows, "controlled")
    jobs = {}
    for r in selected:
        for d in r["ds"]:
            if not d:
                continue
            k = fingerprint(d["origin"], r["target"])
            assert [d["origin"], r["target"]] not in fit["timing_pairs"]
            jobs[k] = dict(
                id=k,
                origin=d["origin"],
                target=r["target"],
                length=r["size"] - 32,
                tag=r["tag"],
                panel=r["panel"],
            )
    todo = list(jobs.values())
    keep(
        ROSTER_TIME,
        dict(
            choices=digest(LOCK),
            requests=[{"id": r["id"], "selection": r["selection"]} for r in selected],
            rows=todo,
        ),
    )
    with TemporaryDirectory() as private:
        tmp = Path(private)
        for tag, panel in {(r["tag"], r["panel"]) for r in todo}:
            src = (WORK / "natural" if panel == "natural" else STREAM) / (
                tag + ".json.gz"
            )
            (tmp / src.name).symlink_to(src.resolve())
        save_packet(STAGE, ROSTER_TIME, todo, False, stream=tmp, publication=OUT)
    print(
        "locked natural and controlled",
        len(allrows),
        "unresolved actual",
        sum("actual" not in r for r in allrows),
    )
    for panel in ("natural", "controlled"):
        a = [r for r in allrows if r["panel"] == panel]
        print(
            panel,
            "complete histories",
            sum(r["complete"] for r in a),
            "actual changes",
            Counter(
                (
                    r["actual"][0] // 2 != r["actual"][1] // 2,
                    r["actual"][0] != r["actual"][1],
                )
                for r in a
                if "actual" in r
            ),
            "selected",
            [(r["repo"], r["selection"]) for r in selected if r["panel"] == panel],
        )
    print("service pairs", len(todo))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("lock", "submit", "collect"))
    {
        "lock": lock,
        "submit": lambda: submit(PRIVATE / STAGE, STAGE, 5, publication=OUT),
        "collect": lambda: collect(
            PRIVATE / STAGE, STAGE, ROSTER_TIME, "anchor.json", publication=OUT
        ),
    }[p.parse_args().stage]()
