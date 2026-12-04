"""Exhaust the original-wait gate-vs-history residual without modifying primary results."""

import argparse
from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import read, digest
from analysis.kv_trust_choices import choices, LOCK, pair_key
from analysis.kv_trust_inputs import OUT, STREAM
from analysis.kv_trust_screen import (
    PRIVATE,
    save_packet,
    submit,
    collect,
    read_measurements,
)
from analysis.kv_trust_results import identical_rules, timing_bank
from analysis.kv_joint_finish import CAL, FIT, FIT_MS
from analysis.kv_joint_finish_breakpoints import observed, cost_difference
from analysis.kv_recurrence_score import predictions
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_long_agent_external import keep

STAGE = "context-trust-residual-prior"
EXTRA = "context-trust-residual-time"
SEAL = OUT / "residual-prior-design.json"
TSEL = OUT / "residual-service-design.json"
RLOCK = OUT / "residual-choices.json"


def prepare():
    primary = read(OUT / "service-results.json")
    known = private_rows(LOCK)["rows"]
    missing = {}
    ids = []
    for r in known:
        a = r["actions"]["observed"]
        if None not in (a["gate"], a["history"]) or identical_rules(
            r["ds"], "gate", "history"
        ):
            continue
        ids.append(r["id"])
        for d in r["ds"]:
            if d and "hist" not in d:
                missing[d["prior"]] = dict(
                    prior=d["prior"],
                    last=d["last"],
                    origin=d["origin"],
                    length=r["size"] - 32,
                    tag=r["tag"],
                )
    assert (
        len(ids)
        == primary["panels"]["observed"]["gate_over_history"]["counts"]["unresolved"]
        == len(missing)
        == 13
    )
    rows = [missing[k] for k in sorted(missing)]
    keep(
        SEAL,
        dict(
            protocol=digest(OUT / "residual-protocol.md"),
            primary=digest(OUT / "service-results.json"),
            ids=ids,
            rows=rows,
        ),
    )
    save_packet(STAGE, SEAL, rows, True, stream=STREAM, publication=OUT)


def decide():
    src = read(SEAL)
    past = read_measurements(SEAL, STAGE)
    ids = set(src["ids"])
    group = defaultdict(list)
    for r in private_rows(LOCK)["rows"]:
        if r["id"] in ids:
            group[r["tag"]].append(r)
    fit = read(FIT_MS)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    records = []
    for tag, rs in group.items():
        views = private_rows(STREAM / (tag + ".json.gz"))["views"]
        for r in rs:
            for d in r["ds"]:
                if d and "hist" not in d:
                    y = predictions(
                        r,
                        d["origin"],
                        d["last"],
                        r["target"],
                        past[d["prior"]],
                        views,
                        models,
                        cal,
                    )
                    d["hist"] = float(
                        fit["offset"]
                        + fit["slope"]
                        * np.clip(y["history"], 0, (r["size"] - 32) / 4096)
                    )
            a = choices(r["ds"], r["gap"], r["ordinal"] % 2)
            assert (
                None not in a.values()
                and a["gate"] == a["metadata"] == r["actions"]["observed"]["gate"]
            )
            records.append(dict(r, final=a))
    assert len(records) == len(ids)
    keep(
        RLOCK,
        dict(
            design=digest(SEAL), raw=digest(OUT / (STAGE + "-raw.json")), rows=records
        ),
    )
    bank = timing_bank()
    todo = {}
    for r in sorted(records, key=lambda v: v["id"]):
        if r["final"]["gate"] == r["final"]["history"]:
            continue
        for d in r["ds"]:
            if not d:
                continue
            k = pair_key(d, r["target"])
            if k not in bank and len(todo) < 4:
                todo[k] = dict(
                    tag=r["tag"],
                    id=k,
                    origin=d["origin"],
                    target=r["target"],
                    length=r["size"] - 32,
                )
    rows = list(todo.values())
    keep(TSEL, dict(decisions=digest(RLOCK), rows=rows))
    save_packet(EXTRA, TSEL, rows, False, stream=STREAM, publication=OUT)
    print(
        "remaining changes",
        sum(r["final"]["gate"] != r["final"]["history"] for r in records),
        "extra pairs",
        len(rows),
        flush=True,
    )


def report():
    bank = timing_bank()
    s = read(TSEL)
    if s["rows"]:
        raw = read(OUT / (EXTRA + "-raw.json"))
        assert raw["design"] == digest(TSEL)
        for v, r in zip(raw["rows"], s["rows"], strict=True):
            assert v["id"] == r["id"] and v["n"] == r["length"] and v["N"] == 4096
            assert all(
                len(x) == 8 and min(x) > 0 and all(np.isfinite(x))
                for x in v["timing"].values()
            )
            bank[v["id"]] = v
    old = read(OUT / "service-results.json")
    base = old["panels"]["observed"]["gate_over_history"]
    cnt = Counter(base["counts"])
    cnt["unresolved"] = 0
    ms = base["covered_ms"]
    events = []
    for r in read(RLOCK)["rows"]:
        a, b = (r["final"][x] for x in ("history", "gate"))
        cnt["resolved"] += 1
        if a == b:
            cnt["same"] += 1
            continue
        cnt["different"] += 1
        cnt["worker_changes"] += a // 2 != b // 2
        v = cost_difference(a, b, r["gap"], observed(r, bank))
        if v is None:
            cnt["untimed_changes"] += 1
            continue
        gain = float(np.median(v))
        ms += gain
        events.append(
            dict(
                id=r["id"],
                repo=r["repo"],
                ms=gain,
                repeat_range=[float(v.min()), float(v.max())],
            )
        )
    assert (
        cnt["resolved"] == old["audit"]["eligible"]
        and cnt["same"] + cnt["different"] == cnt["resolved"]
    )
    receipts = {
        stage: read(OUT / (stage + "-accounting.json"))
        for stage in (STAGE, EXTRA)
        if (OUT / (stage + "-accounting.json")).exists()
    }
    assert all(
        x["state"] == "COMPLETED"
        and x["exit"] == "0:0"
        and x["files"]["raw.json"] == digest(OUT / (k + "-raw.json"))
        for k, x in receipts.items()
    )
    atomic_json(
        OUT / "residual-results.json",
        dict(
            primary=digest(OUT / "service-results.json"),
            decisions=digest(RLOCK),
            counts=dict(cnt),
            covered_ms=ms,
            additional_changes=events,
            additional_gpu_seconds=sum(x["gpu_seconds"] for x in receipts.values()),
            receipts=receipts,
        ),
    )
    print(
        "complete gate relative to uniform history", dict(cnt), ms, events, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=(
            "prepare",
            "priors",
            "get-priors",
            "decide",
            "time",
            "get-time",
            "report",
        ),
    )
    a = p.parse_args().action
    if a in ("prepare", "decide", "report"):
        {"prepare": prepare, "decide": decide, "report": report}[a]()
    else:
        st, ds, f = (
            (STAGE, SEAL, "prior.json")
            if "priors" in a
            else (EXTRA, TSEL, "anchor.json")
        )
        if read(ds)["rows"]:
            if a.startswith("get-"):
                collect(PRIVATE / st, st, ds, f, publication=OUT)
            else:
                submit(PRIVATE / st, st, 3, publication=OUT)
