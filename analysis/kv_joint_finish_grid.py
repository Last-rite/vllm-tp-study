"""Complete the fixed wait grid from historical outcomes unavailable to the first screen."""

import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from analysis.kv_joint_finish import (
    OUT,
    GRID,
    LOCK,
    ROSTER_TIME,
    PRIOR,
    WORK,
    PRIVATE,
    FIT,
    CAL,
    FIT_MS,
    choose,
    predictions,
    collect,
    submit,
    save_packet,
    PAST,
)
from analysis.kv_overnight_screen import private_rows, atomic_json, fingerprint
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep

EXTRA = "joint-finish-grid-prior"
SEAL = OUT / "grid-prior-design.json"
TIME = "joint-finish-grid-time"
TARGET = OUT / "grid-timing-design.json"
GRIDLOCK = OUT / "grid-decisions.json.gz"


def original_past():
    d = read(PRIOR)
    past = d["known"].copy()
    if d["rows"]:
        old = read(OUT / (PAST + "-raw.json"))
        assert old["design"] == digest(PRIOR)
        for x in old["rows"]:
            past[x["id"]] = x["failed"]
    return past


def corners(r, g):
    return sorted(
        {
            choose(g, x, r["ordinal"] % 2)
            for x in product(*(d["extremes"] if d else [None] for d in r["ds"]))
        }
    )


def prepare():
    hist = original_past()
    todo = {}
    obs = 0
    for r in private_rows(LOCK)["rows"]:
        if (
            r["panel"] != "natural"
            or r["complete"]
            or all(len(corners(r, g)) == 1 for g in GRID)
        ):
            continue
        obs += 1
        for d in r["ds"]:
            if d and d["prior"] not in hist:
                todo[d["prior"]] = dict(
                    prior=d["prior"],
                    last=d["last"],
                    origin=d["origin"],
                    tag=r["tag"],
                    length=r["size"] - 32,
                )
    rows = [todo[k] for k in sorted(todo)]
    keep(
        SEAL,
        dict(
            protocol=digest(OUT / "wait-grid-protocol.md"),
            choices=digest(LOCK),
            appearances=obs,
            rows=rows,
        ),
    )
    save_packet(EXTRA, SEAL, rows, True, stream=WORK / "natural", publication=OUT)
    print("supplement", obs, "appearances", len(rows), "missing priors")


def decisions():
    study = read(SEAL)
    hist = original_past()
    if study["rows"]:
        raw = read(OUT / (EXTRA + "-raw.json"))
        assert raw["design"] == digest(SEAL)
        for e, x in zip(study["rows"], raw["rows"], strict=True):
            assert (
                x["id"] == e["prior"]
                and x["n"] == e["length"]
                and 0 <= x["failed"] <= x["n"]
            )
            hist[x["id"]] = x["failed"]
    by = defaultdict(list)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    fit = read(FIT_MS)
    for r in private_rows(LOCK)["rows"]:
        if r["panel"] == "natural":
            by[r["tag"]].append(r)
    rows = []
    changes = []
    for tag, group in by.items():
        views = private_rows(WORK / "natural" / (tag + ".json.gz"))["views"]
        for r in group:
            h = r.get("h")
            if h is None and all(not d or d["prior"] in hist for d in r["ds"]):
                n = r["size"] - 32
                h = [
                    float(
                        fit["offset"]
                        + fit["slope"]
                        * np.clip(
                            predictions(
                                r,
                                d["origin"],
                                d["last"],
                                r["target"],
                                n - hist[d["prior"]],
                                views,
                                models,
                                cal,
                            )["history"],
                            0,
                            n / 4096,
                        )
                    )
                    if d
                    else None
                    for d in r["ds"]
                ]
            out = []
            for j, g in enumerate(GRID):
                if h is None:
                    v = corners(r, g)
                    assert len(v) == 1
                    b = v[0]
                else:
                    b = choose(g, h, r["ordinal"] % 2)
                a = choose(g, r["m"], r["ordinal"] % 2)
                f = choose(g, [None, None], r["ordinal"] % 2)
                if r["complete"]:
                    assert [a, b, f] == r["grid"][j]
                elif len(cs := corners(r, g)) == 1:
                    assert cs[0] == b
                out.append([a, b, f])
            gap = r["waits"][1] - r["waits"][0]
            b = (
                choose(gap, h, r["ordinal"] % 2)
                if h is not None
                else corners(r, gap)[0]
            )
            assert b == r["actual"][1]
            row = dict(r, grid=out, h=h)
            rows.append(row)
            if any(a != b for a, b, _ in out):
                changes.append(row)
    atomic_json(GRIDLOCK, dict(design=digest(SEAL), rows=rows))
    staged = {q["id"] for q in read(ROSTER_TIME)["rows"]}
    new = {}
    families = set()
    covered = set()
    for first in (True, False):
        for r in sorted(
            changes, key=lambda r: fingerprint("complete-grid-outcomes", r["id"])
        ):
            if r["id"] in covered or (first and r["repo"] in families):
                continue
            needed = {fingerprint(d["origin"], r["target"]): d for d in r["ds"] if d}
            missing = set(needed) - staged - set(new)
            if len(new) + len(missing) > 6:
                continue
            for k in sorted(missing):
                new[k] = dict(
                    id=k,
                    origin=needed[k]["origin"],
                    target=r["target"],
                    length=r["size"] - 32,
                    tag=r["tag"],
                    panel="natural",
                )
            families.add(r["repo"])
            covered.add(r["id"])
    cases = [new[k] for k in sorted(new)]
    keep(TARGET, dict(choices=digest(GRIDLOCK), covered=sorted(covered), rows=cases))
    save_packet(TIME, TARGET, cases, False, stream=WORK / "natural", publication=OUT)
    print(
        "all natural gap rows",
        len(rows),
        "any changed",
        len(changes),
        "families",
        len({r["repo"] for r in changes}),
        "new timing pairs",
        len(cases),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage", choices=("prepare", "submit", "collect", "decide", "time", "get-time")
    )
    action = p.parse_args().stage
    funcs = {
        "prepare": prepare,
        "submit": lambda: submit(PRIVATE / EXTRA, EXTRA, 4, publication=OUT),
        "collect": lambda: collect(
            PRIVATE / EXTRA, EXTRA, SEAL, "prior.json", publication=OUT
        ),
        "decide": decisions,
        "time": lambda: (
            submit(PRIVATE / TIME, TIME, 4, publication=OUT)
            if read(TARGET)["rows"]
            else print("All timing pairs covered.")
        ),
        "get-time": lambda: (
            collect(PRIVATE / TIME, TIME, TARGET, "anchor.json", publication=OUT)
            if read(TARGET)["rows"]
            else print("No extra job.")
        ),
    }
    funcs[action]()
