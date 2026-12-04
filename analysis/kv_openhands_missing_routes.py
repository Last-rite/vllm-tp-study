"""Measure the two missing H100 routes in the frozen recorded-wait ablation."""

import argparse

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_natural_output_quality import collect, submit
from analysis.kv_openhands_hardware import gain
from analysis.kv_openhands_history_ablation import (
    CHOICES,
    RESULTS,
    archived_bank,
    price,
)
from analysis.kv_openhands_natural import VIEWS
from analysis.kv_openhands_replication import FRAME, OUT, checked_packet
from analysis.kv_overnight_screen import PRIVATE, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash

STAGE = "openhands-ablation-replay"
SEAL = OUT / (STAGE + "-packet.json")
PROTOCOL = OUT / (STAGE + "-protocol.md")
ROOT = PRIVATE / STAGE
ROUTES = (("iterative__dvc-9395", 1), ("conan-io__conan-12397", 0))
MINUTES = 2
COMPLETED = OUT / (STAGE + "-results.json")


def prepare():
    old = read(RESULTS)
    assert old["choices"] == digest(CHOICES)
    missing = {
        route
        for rows in old["per_issue"]["replay"].values()
        for row in rows
        for route in row["missing_routes"]
    }
    frame = {r["tag"]: r for r in read(FRAME)["rows"][8:]}
    pairs = []
    for tag, worker in ROUTES:
        r = frame[tag]
        donor = r["ds"][worker]
        pairs.append(
            dict(
                tag=tag,
                worker=worker,
                origin=donor["origin"],
                target=r["target"],
                length=donor["length"],
                id=fingerprint(donor["origin"], r["target"]),
            )
        )
    assert len(pairs) == len(missing) == 2 and {p["id"] for p in pairs} == missing
    keep(
        SEAL,
        dict(
            protocol=digest(PROTOCOL),
            choices=digest(CHOICES),
            original_results=digest(RESULTS),
            rows=pairs,
        ),
    )
    save_packet(STAGE, SEAL, pairs, False, stream=VIEWS, publication=OUT)
    original = OUT / "openhands-confirm-focal0-inputs.sha256"
    assert (ROOT / "checksums").read_text().splitlines()[
        1:
    ] == original.read_text().splitlines()[1:]
    packet = private_rows(ROOT / "probe.json.gz")
    assert packet["design"] == digest(SEAL)
    for p, case in zip(pairs, packet["cases"], strict=True):
        o, t = case["origin"], case["target"]
        n = case["length"]
        assert len(o["tokens"]) == len(t["tokens"]) == 4096 and n == p["length"] == 2048
        assert case["id"] == p["id"] and len({p["origin"], p["target"]}) == 2
        assert p["origin"] == token_hash(o["tokens"]) and p["target"] == token_hash(
            t["tokens"]
        )
        assert (
            o["tokens"][o["start"] : o["start"] + n]
            == t["tokens"][t["start"] : t["start"] + n]
        )


def report():
    seal, choices, old = read(SEAL), read(CHOICES), read(RESULTS)
    assert seal["protocol"] == digest(PROTOCOL) and seal["original_results"] == digest(
        RESULTS
    )
    assert old["choices"] == seal["choices"] == digest(CHOICES)
    receipt = read(OUT / (STAGE + "-accounting.json"))
    submission = read(OUT / (STAGE + "-submission.json"))
    raw = read(OUT / (STAGE + "-raw.json"))
    assert receipt["job"] == raw["job"] == submission["job"]
    assert receipt["state"] == "COMPLETED" and receipt["exit"] == "0:0"
    assert "gres/gpu=1" in receipt["tres"].split(",") and "H100" in raw["device"]
    assert submission["checksums"] == receipt["files"]["inputs.sha256"]
    extra = checked_packet(STAGE, SEAL, with_timings=True)
    bank = archived_bank()
    assert len(extra) == 2 and extra.keys().isdisjoint(bank)
    bank.update(extra)
    joined = price(choices, bank)
    assert len(choices["rows"]) == 26
    for mode, pairs in joined["per_issue"].items():
        for k, rows in pairs.items():
            for before, after in zip(old["per_issue"][mode][k], rows, strict=True):
                assert all(after[f] == before[f] for f in ("issue", "actions", "kind"))
                if before["saved_ms"] is not None:
                    assert before == after
                if mode == "replay":
                    assert after["saved_ms"] is not None
    summaries = []
    for r in seal["rows"]:
        y = extra[r["id"]]
        paired = gain(y)
        summaries.append(
            dict(
                issue=r["tag"],
                worker=r["worker"],
                id=r["id"],
                dense_median_ms=float(np.median(y["timing"]["dense"])),
                verify_median_ms=float(np.median(y["timing"]["anchor"])),
                paired_saving_ms=float(np.median(paired)),
                paired_repeat_range_ms=[float(min(paired)), float(max(paired))],
                accepted_rows=y["n"] - y["failed"]["anchor"],
                different_reference_mask_rows=y["flip"],
                same_top_as_dense=y["quality"]["anchor"]["same_top"],
            )
        )
    keep(
        COMPLETED,
        dict(
            **joined,
            routes=summaries,
            choices=digest(CHOICES),
            original=digest(RESULTS),
            seal=digest(SEAL),
            receipt=digest(OUT / (STAGE + "-accounting.json")),
            job=receipt["job"],
            device=raw["device"],
            gpu_seconds=receipt["gpu_seconds"],
            estimated_su=receipt["gpu_seconds"] / 72,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "submit", "collect", "report"))
    action = p.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "submit":
        assert read(SEAL)["choices"] == digest(CHOICES)
        submit(ROOT, STAGE, MINUTES, publication=OUT)
    elif action == "collect":
        collect(ROOT, STAGE, SEAL, "anchor.json", publication=OUT)
    else:
        report()
