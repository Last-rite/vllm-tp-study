"""Attribute the measured advantage to placement, execution mode and donor feedback."""

import collections
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_hardware import gain
from analysis.kv_openhands_history_ablation import archived_bank, interval
from analysis.kv_openhands_missing_routes import SEAL as OLD_SEAL, STAGE as OLD_STAGE
from analysis.kv_openhands_replication import checked_packet
from analysis.kv_prior_crossover import CHOICES, ORIGINAL, OUT, PROTOCOL, SEAL, STAGE

PAIRS = (
    ("prior_fixed", "joint"),
    ("prior_prefix", "joint"),
    ("wait_fixed", "joint"),
    ("wait_prefix", "joint"),
    ("chosen_fixed", "joint"),
    ("context", "joint"),
    ("prior_fixed", "context"),
    ("prior_prefix", "prior_fixed"),
    ("prior_fixed", "chosen_fixed"),
)


def arr(row, action, card):
    mode = "anchor" if action % 2 else "dense"
    return np.asarray(row[action // 2]["cards"][card]["timing"][mode])


def analyze():
    design = read(SEAL)
    assert (design["choices"], design["original"], design["protocol"]) == (
        digest(CHOICES),
        digest(ORIGINAL),
        digest(PROTOCOL),
    )
    rawpath = OUT / (STAGE + "-raw.json")
    raw = read(rawpath)
    acct = read(OUT / (STAGE + "-accounting.json"))
    sub = read(OUT / (STAGE + "-submission.json"))
    assert raw["job"] == acct["job"] == sub["job"] and raw["design"] == digest(SEAL)
    assert (acct["state"], acct["exit"]) == (
        "COMPLETED",
        "0:0",
    ) and "gres/gpu=2" in acct["tres"].split(",")
    assert digest(rawpath) == acct["files"]["raw.json"] and sub["checksums"] == digest(
        OUT / (STAGE + "-inputs.sha256")
    )
    assert len(set(raw["uuids"])) == 2 and all(
        "H100" in device for device in raw["devices"]
    )
    assert [r["id"] for r in raw["rows"]] == [r["id"] for r in design["rows"]]
    assert len(raw["rows"]) == len(design["policies"]) * 2 == 52
    old = archived_bank()
    old.update(checked_packet(OLD_STAGE, OLD_SEAL, with_timings=True))
    legacy_mask_diffs, cross_mask_diffs, mask_reference_diffs = [], [], []
    for r in raw["rows"]:
        a, b = r["cards"]
        for c in (a, b):
            assert r["id"] == c["id"] and c["N"] == 4096 and c["n"] == 2048
            assert all(
                len(v) == 8 and np.isfinite(v).all() and min(v) > 0
                for v in c["timing"].values()
            )
            if c["flip"]:
                mask_reference_diffs.append([r["id"], c["flip"]])
        if a["hash"]["anchor"] != b["hash"]["anchor"]:
            cross_mask_diffs.append(r["id"])
        if r["id"] in old and a["hash"]["anchor"] != old[r["id"]]["hash"]["anchor"]:
            legacy_mask_diffs.append(r["id"])
    rows = []
    qualities = collections.defaultdict(list)
    controls = []
    for i, p in enumerate(design["policies"]):
        routes = raw["rows"][2 * i : 2 * i + 2]
        actions = p["actions"]
        qs = {}
        for name, a in actions.items():
            mode = "anchor" if a % 2 else "dense"
            tops = [
                route["quality"][mode]["same_top"] for route in routes[a // 2]["cards"]
            ]
            qualities[name].append(tops)
            qs[name] = tops
        for w in (0, 1):
            rr = routes[w]
            controls.append(
                dict(
                    issue=p["issue"],
                    worker=w,
                    previously_measured=rr["id"] in old,
                    gain_by_card_ms=[float(np.median(gain(c))) for c in rr["cards"]],
                    prior_gain_ms=float(np.median(gain(old[rr["id"]])))
                    if rr["id"] in old
                    else None,
                )
            )
        values = {}
        for before, after in PAIRS:
            a, b = actions[before], actions[after]
            wa, wb = a // 2, b // 2
            same_mode = a % 2 == b % 2
            kind = (
                "same"
                if a == b
                else "mode"
                if wa == wb
                else "worker"
                if same_mode
                else "both"
            )
            wait = p["waits"][wa] - p["waits"][wb]
            maps = []
            halves = []
            for flip in (0, 1):
                x, y = arr(routes, a, wa ^ flip), arr(routes, b, wb ^ flip)
                maps.append(float(np.median(x) - np.median(y)))
                halves.append(
                    [float(np.median(x[h::2]) - np.median(y[h::2])) for h in (0, 1)]
                )
            svc = float(np.mean(maps))
            half = np.mean(halves, axis=0)
            values[before + "_to_" + after] = dict(
                kind=kind,
                wait_ms=wait,
                service_ms=svc,
                total_ms=svc + wait,
                by_mapping_ms=[v + wait for v in maps],
                split_difference_ms=float(half[0] - half[1]),
            )
        rows.append(
            dict(
                issue=p["issue"],
                repo=p["repo"],
                tool=p["tool"],
                actions=actions,
                waits=p["waits"],
                counts=p["counts"],
                comparisons=values,
                quality=qs,
            )
        )
    comparisons = {}
    for name in rows[0]["comparisons"]:
        sliced = [r["comparisons"][name] for r in rows]
        effects = [r["total_ms"] for r in sliced]

        def average(rows, key):
            return float(np.mean([r[key] for r in rows]))

        repos = sorted(set(r["repo"] for r in rows))
        comparisons[name] = dict(
            **interval(effects),
            wait_ms=average(sliced, "wait_ms"),
            service_ms=average(sliced, "service_ms"),
            by_mapping_ms=np.mean(
                [r["by_mapping_ms"] for r in sliced], axis=0
            ).tolist(),
            half_sample_shift_ms=average(sliced, "split_difference_ms"),
            kinds=dict(collections.Counter(r["kind"] for r in sliced)),
            changed=sum(r["kind"] != "same" for r in sliced),
            wins=sum(v > 0 for v in effects),
            losses=sum(v < 0 for v in effects),
            leave_repo_out={
                repo: float(
                    np.mean(
                        [
                            e
                            for e, r in zip(effects, rows, strict=True)
                            if r["repo"] != repo
                        ]
                    )
                )
                for repo in repos
            },
        )
    for i, r in enumerate(rows):
        v = r["comparisons"]
        for first, second in (
            ("prior_fixed_to_chosen_fixed", "chosen_fixed_to_joint"),
            ("prior_fixed_to_context", "context_to_joint"),
        ):
            assert np.isclose(
                v[first]["total_ms"] + v[second]["total_ms"],
                v["prior_fixed_to_joint"]["total_ms"],
            )
    keep(
        OUT / (STAGE + "-results.json"),
        dict(
            design=digest(SEAL),
            accounting=acct,
            repos=len(set(r["repo"] for r in rows)),
            issues=len(rows),
            previous_routes=len(old),
            now_priced_routes=len(controls),
            equal_masks_across_cards=not cross_mask_diffs,
            cross_card_mask_differences=cross_mask_diffs,
            changed_legacy_masks=legacy_mask_diffs,
            reference_mask_disagreements=mask_reference_diffs,
            quality_mismatches={
                p: [sum(not r[i] for r in xs) for i in (0, 1)]
                for p, xs in qualities.items()
            },
            comparisons=comparisons,
            issues_detail=rows,
            route_controls=controls,
        ),
    )


if __name__ == "__main__":
    analyze()
