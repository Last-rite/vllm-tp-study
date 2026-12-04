"""Measure only the completed priors still missing on the independent all-arrival screen."""

import argparse
from collections import defaultdict
import numpy as np
from analysis.kv_cache_residency import read, digest
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_natural_output_quality import submit, collect
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import (
    PRIVATE,
    OUT as OLD,
    fingerprint,
    private_rows,
)
from analysis.kv_recurrence_inputs import OUT, WORK
from analysis.kv_recurrence_score import CAL, FIT, predictions

STAGE = "independent-recurrence-priors"
SEAL = OUT / "natural-priors-design.json"
PROTOCOL = OUT / "natural-prior-protocol.md"


def frame():
    bounds = read(OUT / "natural-bounds.json")
    path = OUT / "natural-bound-rows.json.gz"
    assert bounds["rows_sha256"] == digest(path)
    return [
        r
        for r in private_rows(path)
        if not r["ordinary"] and r["possible_disagreement"]
    ]


def prior_id(r):
    return fingerprint(r["origin"], r["previous"], r["size"] - 32)


def archived_failed(pairs):
    """Match complete origin/previous hashes and candidate length against verified H100 archives."""
    measured = {}
    proofs = {}

    def record(k, failed):
        if k in measured:
            assert measured[k] == failed
        measured[k] = failed

    for name in ("natural-fresh-mode-history", "natural-recurring-mode-history"):
        design = read(OLD / (name + "-design.json"))
        if not design["rows"]:
            continue
        src = OLD / (name + "-raw.json")
        res = read(src)
        proofs[name] = digest(src)
        assert res["design"] == digest(OLD / (name + "-design.json"))
        for x, y in zip(design["rows"], res["rows"], strict=True):
            k = fingerprint(x["origin"], x["last"], x["length"])
            assert y["id"] == x["prior"] and y["n"] == x["length"]
            if k in pairs:
                record(k, y["failed"])
    for stage, design in [
        ("natural-path", "natural-tool-path"),
        ("natural-persistence", "natural-persistence"),
    ]:
        spec = read(OLD / (design + "-design.json"))
        f = OLD / (stage + "-h100-scores.npz")
        chk = read(OLD / (stage + "-mask-concordance.json"))
        assert chk["source"] == digest(f) and chk["errors"] == 0
        proofs[stage] = chk["source"]
        with np.load(f) as banks:
            for tag in spec["segments"]:
                d = private_rows(STREAM / (tag + ".json.gz"))
                views = d["views"]
                for k, r in pairs.items():
                    o, p, n = r["origin"], r["last"], r["length"]
                    if o not in views or p not in views:
                        continue
                    v = views[o]
                    unit = v["unit"]
                    if (
                        views[p]["unit"] != unit
                        or len(v["tokens"]) - v["start"] - 32 != n
                    ):
                        continue
                    ids = d["units"][unit]
                    bits = banks[tag + "/" + unit][ids.index(p), ids.index(o)]
                    record(
                        k,
                        n - int(np.unpackbits(bits, bitorder="little", count=n).sum()),
                    )
    return measured, proofs


def prepare():
    rows = frame()
    pairs = {}
    for r in rows:
        k = prior_id(r)
        pairs[k] = dict(
            prior=k,
            tag=r["tag"],
            origin=r["origin"],
            last=r["previous"],
            length=r["size"] - 32,
        )
    assert len(pairs) == 136
    measured, proofs = archived_failed(pairs)
    missing = sorted(
        (v for k, v in pairs.items() if k not in measured), key=lambda r: r["prior"]
    )
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            bounds=digest(OUT / "natural-bounds.json"),
            appearing=len(rows),
            eligible=len(pairs),
            known=measured,
            sources=proofs,
            rows=missing,
        ),
    )
    save_packet(STAGE, SEAL, missing, True, stream=WORK / "natural", publication=OUT)
    print(
        "prior-only independent study:",
        len(rows),
        "appearances,",
        len(measured),
        "existing pairs,",
        len(missing),
        "unmeasured",
        flush=True,
    )


def decide():
    study = read(SEAL)
    past = study["known"].copy()
    raw = OUT / (STAGE + "-raw.json")
    if study["rows"]:
        result = read(raw)
        assert result["design"] == digest(SEAL)
        for r, y in zip(study["rows"], result["rows"], strict=True):
            assert (
                r["prior"] == y["id"]
                and r["length"] == y["n"]
                and 0 <= y["failed"] <= y["n"]
            )
            past[r["prior"]] = y["failed"]
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    done = []
    groups = defaultdict(list)
    for r in frame():
        groups[r["tag"]].append(r)
    for tag, rs in groups.items():
        views = private_rows(WORK / "natural" / (tag + ".json.gz"))["views"]
        for r in rs:
            n = r["size"] - 32
            k = prior_id(r)
            v = predictions(
                r,
                r["origin"],
                r["previous"],
                r["target"],
                n - past[k],
                views,
                models,
                cal,
            )
            assert (
                v["metadata"] == r["metadata"]
                and r["lower"] - 1e-12 <= v["history"] <= r["upper"] + 1e-12
            )
            actions = {a: int(x >= 0.2) for a, x in v.items()}
            done.append(dict(r, prior_failed=past[k], predicted=v, choices=actions))
    dif = [r for r in done if r["choices"]["metadata"] != r["choices"]["history"]]
    fam = sorted({r["repo"] for r in dif})
    keep(
        OUT / "natural-prior-choices.json",
        dict(
            seal=digest(SEAL),
            raw=digest(raw) if raw.exists() else None,
            measured_appearances=len(done),
            switches=len(dif),
            switch_families=fam,
            rows=done,
        ),
    )
    print(
        "prospective natural switches", len(dif), "in", len(fam), "families", flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("prepare", "submit", "collect", "decide"))
    mode = p.parse_args().stage
    actions = {
        "prepare": prepare,
        "submit": lambda: submit(PRIVATE / STAGE, STAGE, 6, publication=OUT),
        "collect": lambda: collect(
            PRIVATE / STAGE, STAGE, SEAL, "prior.json", publication=OUT
        ),
        "decide": decide,
    }
    actions[mode]()
