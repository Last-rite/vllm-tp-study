"""Prospectively test whether both routing policies missed faster verified service."""

import argparse
from collections import defaultdict
import numpy as np
from analysis.kv_cache_residency import read, digest
from analysis.kv_joint_finish import FIT_MS
from analysis.kv_overnight_screen import fingerprint, atomic_json, private_rows
from analysis.kv_low_overlap_sources import OUT, STREAM
from analysis.kv_low_overlap_screen import DECISIONS, collect_or_submit, save_packet
from analysis.kv_long_agent_external import keep
from analysis.kv_trust_choices import pair_key

PROTO = OUT / "fresh-audit-protocol.md"
SEAL = OUT / "fresh-audit-design.json"
STAGE = "low-overlap-fresh-audit"


def prepare():
    candidates = defaultdict(list)
    for r in private_rows(DECISIONS)["rows"]:
        ranks = [i for i, d in enumerate(r["ds"]) if d]
        if r["load"] != 70 or r["cohort"] != "new" or len(ranks) != 1:
            continue
        w = ranks[0]
        d = r["ds"][w]
        assert (
            not d["trust"]
            and r["actions"]["gate"] == r["actions"]["history"] == r["actions"]["fresh"]
        )
        v = max(d["hist"], d["meta"])
        assert v <= 0
        candidates[r["repo"]].append(
            (-v, fingerprint("shared-fresh-audit-target", r["id"]), r, w)
        )
    selected = []
    for repo in sorted(
        candidates, key=lambda k: fingerprint("shared-fresh-audit-family", k)
    )[:16]:
        _, _, r, w = min(candidates[repo], key=lambda y: y[:2])
        d = r["ds"][w]
        selected.append(
            dict(
                id=pair_key(d, r["target"]),
                decision=r["id"],
                origin=d["origin"],
                target=r["target"],
                tag=r["tag"],
                repo=repo,
                length=r["size"] - 32,
                alternatives=len(candidates[repo]),
                ordinal=r["ordinal"],
                forecast_ms=dict(history=d["hist"], gate=d["meta"]),
                prior_accepted=d["past"],
                extra_donor_wait_ms=r["wait"][w] - min(r["wait"]),
            )
        )
    assert (
        len(selected)
        == len({s["id"] for s in selected})
        == len({s["repo"] for s in selected})
    )
    keep(
        SEAL,
        dict(
            protocol=digest(PROTO),
            decisions=digest(DECISIONS),
            candidate_families=len(candidates),
            candidate_appearances=sum(map(len, candidates.values())),
            rows=selected,
        ),
    )
    save_packet(STAGE, SEAL, selected, False, stream=STREAM, publication=OUT)
    print("Sealed", len(selected), "repository representatives")


def report():
    spec = read(SEAL)
    assert spec["protocol"] == digest(PROTO) and spec["decisions"] == digest(DECISIONS)
    raw = read(OUT / (STAGE + "-raw.json"))
    receipt = read(OUT / (STAGE + "-accounting.json"))
    assert (
        raw["design"] == digest(SEAL)
        and raw["job"] == receipt["job"]
        and receipt["state"] == "COMPLETED"
        and receipt["exit"] == "0:0"
    )
    assert receipt["files"]["raw.json"] == digest(
        OUT / (STAGE + "-raw.json")
    ) and receipt["files"]["inputs.sha256"] == digest(OUT / (STAGE + "-inputs.sha256"))
    fit = read(FIT_MS)
    output = []
    for x, y in zip(spec["rows"], raw["rows"], strict=True):
        assert x["id"] == y["id"] and x["length"] == y["n"] and y["N"] == 4096
        assert set(y["timing"]) == {"anchor", "upper", "dense", "anchor_fresh"}
        assert all(
            len(v) == 8 and np.isfinite(v).all() and min(v) > 0
            for v in y["timing"].values()
        )
        assert (
            all(0 <= v <= y["n"] for v in y["failed"].values())
            and 0 <= y["flip"] <= y["n"]
        )
        assert all(len(y["hash"][k]) == 64 for k in ("anchor", "upper"))
        delta = np.array(y["timing"]["dense"]) - y["timing"]["anchor"]
        s = float(np.median(delta))
        accepted = y["n"] - y["failed"]["anchor"]
        oracle_count_ms = fit["offset"] + fit["slope"] * accepted / y["N"]
        output.append(
            dict(
                x,
                service_saving_ms=s,
                range_ms=[float(min(delta)), float(max(delta))],
                median_dense_ms=float(np.median(y["timing"]["dense"])),
                median_verified_ms=float(np.median(y["timing"]["anchor"])),
                completion_saving_ms=s - x["extra_donor_wait_ms"],
                actual_accepted=accepted,
                calibrated_saving_at_actual_count_ms=oracle_count_ms,
                gate_error_ms=x["forecast_ms"]["gate"] - s,
                history_error_ms=x["forecast_ms"]["history"] - s,
                next_token_equal=y["quality"]["anchor"]["same_top"],
                fresh_control_equal=y["quality"]["anchor_fresh"]["same_top"],
                row_flag_disagreements=y["flip"],
            )
        )
    vals = np.array([r["service_saving_ms"] for r in output])
    comps = np.array([r["completion_saving_ms"] for r in output])
    totals = dict(
        positive_service=int((vals > 0).sum()),
        positive_completion=int((comps > 0).sum()),
        verified_faster_every_repeat=sum(r["range_ms"][0] > 0 for r in output),
        fresh_faster_every_repeat=sum(r["range_ms"][1] < 0 for r in output),
        service_min_median_max_ms=np.quantile(vals, [0, 0.5, 1]).tolist(),
        completion_min_median_max_ms=np.quantile(comps, [0, 0.5, 1]).tolist(),
        next_token_equal=sum(r["next_token_equal"] for r in output),
        fresh_control_equal=sum(r["fresh_control_equal"] for r in output),
        prior_and_current_median_accepted=[
            float(np.median([r[k] for r in output]))
            for k in ("prior_accepted", "actual_accepted")
        ],
        mae_service_forecast_ms={
            p: float(np.mean([abs(r[p + "_error_ms"]) for r in output]))
            for p in ("gate", "history")
        },
        break_even_rows_full_prompt=-4096 * fit["offset"] / fit["slope"],
        positive_forecast_with_actual_count=sum(
            r["calibrated_saving_at_actual_count_ms"] > 0 for r in output
        ),
        actual_count_to_time_mae_ms=float(
            np.mean(
                [
                    abs(
                        r["calibrated_saving_at_actual_count_ms"]
                        - r["service_saving_ms"]
                    )
                    for r in output
                ]
            )
        ),
        flag_disagreements=sum(r["row_flag_disagreements"] for r in output),
        candidate_rows=sum(r["length"] for r in output),
    )
    atomic_json(
        OUT / "fresh-audit-results.json",
        dict(
            selection=digest(SEAL),
            service_fit=digest(FIT_MS),
            gpu=raw["device"],
            receipt=receipt,
            totals=totals,
            rows=output,
        ),
    )
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "submit", "collect", "report"])
    v = p.parse_args().action
    if v == "prepare":
        prepare()
    elif v == "report":
        report()
    else:
        collect_or_submit(STAGE, SEAL, "anchor.json", v)
