"""Seal history-only routing choices before pricing both candidate workers on the H100."""

import argparse
from collections import defaultdict
from itertools import product
import numpy as np
from analysis.kv_crossover_sources import OUT, PROTO, STREAM, ROOT
from analysis.kv_crossover_screen import PRIOR, LOCK, FRAME, SELECTED, settings
from analysis.kv_crossover_outcomes import cost_panel, summarize
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import choose
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import private_rows, atomic_json, fingerprint, PRIVATE
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_recurrence_score import predictions
from analysis.kv_trust_choices import choices, pair_key
from analysis.kv_trust_screen import read_measurements

PROBE = OUT / "combined-prior-design.json"
VIEWS = ROOT / "combined-views"
PAST = "crossover-complete-prior"
STAGES = {"prior": (PAST, PROBE, "prior.json")}
for panel in ("natural", "controlled"):
    STAGES[panel] = (
        "crossover-" + panel,
        OUT / (panel + "-service.json"),
        "anchor.json",
    )


def bound_row(r):
    gap = r["wait"][1] - r["wait"][0]
    vals = [
        sorted(
            {
                choose(g, x, r["ordinal"] % 2)
                for x in product(*(d["extremes"] for d in r["ds"]))
            }
        )
        for g in (gap, 0.0)
    ]
    m = [d["meta"] for d in r["ds"]]
    return dict(
        id=r["id"],
        repo=r["repo"],
        panel=r["panel"],
        target=r["target"],
        span=r["size"] - 32,
        gap_ms=gap,
        meta=m,
        metadata_actions=[choose(g, m, r["ordinal"] % 2) for g in (gap, 0.0)],
        conservative_history_actions_at_gap_and_zero=vals,
    )


def bounds():
    spec = read(PRIOR)
    assert spec["frame"] == digest(FRAME)
    full = [bound_row(r) for r in private_rows(FRAME)["natural"]]
    scope = {}
    for i, name in enumerate(("replay_wait", "equal_wait")):
        may_change = [
            r
            for r in full
            if any(
                a != r["metadata_actions"][i]
                for a in r["conservative_history_actions_at_gap_and_zero"][i]
            )
        ]
        may_move = [
            r
            for r in full
            if any(
                a // 2 != r["metadata_actions"][i] // 2
                for a in r["conservative_history_actions_at_gap_and_zero"][i]
            )
        ]
        scope[name] = dict(
            eligible=len(full),
            metadata_verifies=sum(r["metadata_actions"][i] % 2 for r in full),
            possible_incremental_actions=len(may_change),
            possible_incremental_destinations=len(may_move),
            possible_destination_families=len({r["repo"] for r in may_move}),
        )
    cases = [bound_row(r) for r in spec["cases"]]
    atomic_json(
        OUT / "bounds.json",
        dict(seal=digest(PRIOR), cases=cases, natural_complete_bounds=scope),
    )
    print(scope)


def placement_possible(r):
    x = bound_row(r)
    return any(
        a // 2 != x["metadata_actions"][0] // 2
        for a in x["conservative_history_actions_at_gap_and_zero"][0]
    )


def extend():
    spec = read(PRIOR)
    frame = private_rows(FRAME)
    assert spec["frame"] == digest(FRAME)
    candidates = [r for r in frame["natural"] if placement_possible(r)]
    ids = {r["id"] for r in spec["cases"]}
    extra = [dict(r, panel="placement-audit") for r in candidates if r["id"] not in ids]
    cases = spec["cases"] + extra
    pairs = {r["prior"]: r for r in spec["rows"]}
    for r in extra:
        packet = private_rows(STREAM / (r["tag"] + ".json.gz"))
        order = packet["orders"]["8"]
        for d in r["ds"]:
            for ix, h in [
                (d["origin_ix"], d["origin"]),
                (d["prior_ix"], d["last"]),
                (r["ordinal"], r["target"]),
            ]:
                rec = packet["records"][order[ix]]
                assert (
                    rec[3] == h
                    and rec[4] == r["unit"]
                    and rec[0].rsplit("-", 1)[0] == r["repo"]
                )
            assert d["origin_ix"] < d["prior_ix"] < r["ordinal"]
            pairs[d["prior"]] = dict(
                prior=d["prior"],
                origin=d["origin"],
                last=d["last"],
                tag=r["tag"],
                length=r["size"] - 32,
            )
    assert not {r["target"] for r in cases} & {
        h for p in pairs.values() for h in (p["origin"], p["last"])
    }
    for tag in sorted({r["tag"] for r in cases}):
        path = SELECTED / (tag + ".json.gz")
        v = private_rows(path)["views"] if path.exists() else {}
        need = {
            h
            for r in extra
            if r["tag"] == tag
            for d in r["ds"]
            for h in (r["target"], d["origin"], d["last"])
        }
        if need:
            full = private_rows(STREAM / (tag + ".json.gz"))["views"]
            for h in need:
                assert token_hash(full[h]["tokens"]) == h
                v[h] = full[h]
        atomic_json(
            VIEWS / (tag + ".json.gz"), dict(views={h: v[h] for h in sorted(v)})
        )
    keep(
        PROBE,
        dict(
            primary=digest(PRIOR),
            addendum=digest(OUT / "placement-addendum.md"),
            frame=digest(FRAME),
            worker_candidates=[r["id"] for r in candidates],
            cases=cases,
            rows=[pairs[k] for k in sorted(pairs)],
        ),
    )
    save_packet(PAST, PROBE, read(PROBE)["rows"], True, stream=VIEWS, publication=OUT)
    audit_inputs("prior")
    print(
        "Sealed",
        len(pairs),
        "distinct priors with",
        len(extra),
        "supplementary natural arrival.",
    )


def time_case(r):
    return (
        r["panel"] != "placement-audit"
        or r["observed"]["history"] // 2 != r["observed"]["metadata"] // 2
    )


def lock():
    spec = read(PROBE)
    assert spec["primary"] == digest(PRIOR)
    assert spec["frame"] == digest(FRAME)
    counts = read_measurements(PROBE, PAST)
    _, _, _, models, cal, fit, _ = settings()
    cases = spec["cases"]
    for tag in sorted({r["tag"] for r in cases}):
        views = private_rows(VIEWS / (tag + ".json.gz"))["views"]
        for r in (x for x in cases if x["tag"] == tag):
            for d in r["ds"]:
                d["past"] = counts[d["prior"]]
                y = predictions(
                    r,
                    d["origin"],
                    d["last"],
                    r["target"],
                    d["past"],
                    views,
                    models,
                    cal,
                )

                def g(arm):
                    return float(
                        fit["offset"]
                        + fit["slope"] * np.clip(y[arm], 0, (r["size"] - 32) / 4096)
                    )

                assert abs(g("metadata") - d["meta"]) < 1e-8
                d["hist"] = g("history")
                assert (
                    min(d["extremes"]) - 1e-8 <= d["hist"] <= max(d["extremes"]) + 1e-8
                )
            for key, gap in [("observed", r["wait"][1] - r["wait"][0]), ("equal", 0.0)]:
                r[key] = choices(r["ds"], gap, r["ordinal"] % 2)
                assert None not in r[key].values()
    keep(
        LOCK,
        dict(
            priors=digest(PROBE),
            worker_changes_on_full_frame=sum(
                r["observed"]["history"] // 2 != r["observed"]["metadata"] // 2
                for r in cases
                if r["id"] in spec["worker_candidates"]
            ),
            raw=digest(OUT / (PAST + "-raw.json")),
            rows=cases,
        ),
    )
    for name in ("natural", "controlled"):
        jobs = {}
        for r in cases:
            if not time_case(r) or (r["panel"] in ("natural", "placement-audit")) != (
                name == "natural"
            ):
                continue
            ds = sorted(
                r["ds"],
                key=lambda d: fingerprint("crossover-order-v1", r["id"], d["origin"]),
            )
            for d in ds:
                k = pair_key(d, r["target"])
                jobs[k] = dict(
                    id=k,
                    origin=d["origin"],
                    target=r["target"],
                    length=r["size"] - 32,
                    tag=r["tag"],
                )
        stage, seal, _ = STAGES[name]
        rows = list(jobs.values())
        keep(seal, dict(choices=digest(LOCK), rows=rows))
        save_packet(stage, seal, rows, False, stream=VIEWS, publication=OUT)
    print("locked", len(cases), "actions at both queue settings")


def audit_inputs(name):
    stage, seal, _ = STAGES[name]
    d = read(seal)
    if not d["rows"]:
        return
    root = PRIVATE / stage
    p = private_rows(root / "probe.json.gz")
    assert p["design"] == digest(seal)
    assert digest(root / "checksums") == digest(OUT / (stage + "-inputs.sha256"))
    for x, y in zip(d["rows"], p["cases"], strict=True):
        assert set(y) == {"id", "length", "origin", "target"}
        assert (
            y["id"] == x["prior" if name == "prior" else "id"]
            and y["length"] == x["length"]
        )
        h = x["last" if name == "prior" else "target"]
        o, z = y["origin"], y["target"]
        assert token_hash(o["tokens"]) == x["origin"] and token_hash(z["tokens"]) == h
        n = x["length"]
        assert (
            o["tokens"][o["start"] : o["start"] + n]
            == z["tokens"][z["start"] : z["start"] + n]
        )


def report():
    locked = read(LOCK)
    assert locked["priors"] == digest(PROBE)
    bank = {}
    receipts = {}
    for name, (stage, seal, _) in STAGES.items():
        design = read(seal)
        if name != "prior":
            assert design["choices"] == digest(LOCK)
        if not design["rows"]:
            continue
        path = OUT / (stage + "-raw.json")
        a = read(OUT / (stage + "-accounting.json"))
        raw = read(path)
        assert (
            a["state"] == "COMPLETED"
            and a["exit"] == "0:0"
            and a["job"] == raw["job"]
            and raw["design"] == digest(seal)
            and a["files"]["raw.json"] == digest(path)
        )
        assert a["files"]["inputs.sha256"] == digest(OUT / (stage + "-inputs.sha256"))
        receipts[name] = a
        if name == "prior":
            assert locked["raw"] == digest(path)
            continue
        for x, v in zip(design["rows"], raw["rows"], strict=True):
            assert (
                x["id"] == v["id"]
                and v["N"] == 4096
                and v["n"] == x["length"]
                and "H100" in raw["device"]
            )
            assert set(v["timing"]) == {"dense", "anchor", "upper", "anchor_fresh"}
            assert all(
                len(arr) == 8 and min(arr) > 0 and np.isfinite(arr).all()
                for arr in v["timing"].values()
            )
            assert 0 <= v["failed"]["anchor"] <= v["n"] and v["id"] not in bank
            bank[v["id"]] = v
    by = defaultdict(list)
    for r in locked["rows"]:
        if not time_case(r):
            continue
        for arm, gap in (("observed", r["wait"][1] - r["wait"][0]), ("equal", 0.0)):
            v = dict(
                repo=r["repo"],
                id=r["id"],
                panel=r["panel"],
                comparison=cost_panel(r, bank, r[arm], gap),
                common_fresh=cost_panel(r, bank, r[arm], gap, False),
            )
            by[r["panel"] + "/" + arm].append(v)
    groups = {k: summarize(v) for k, v in by.items()}
    common = {
        k: summarize([dict(r, comparison=r["common_fresh"]) for r in v])
        for k, v in by.items()
    }
    atomic_json(
        OUT / "results.json",
        dict(
            protocol=digest(PROTO),
            decisions=digest(LOCK),
            groups=groups,
            common_dense_groups=common,
            rows=dict(by),
            receipts=receipts,
            measured_donor_pairs=len(bank),
            same_next_token=sum(
                x["quality"]["anchor"]["same_top"] for x in bank.values()
            ),
            same_control_token=sum(
                x["quality"]["anchor_fresh"]["same_top"] for x in bank.values()
            ),
        ),
    )
    for k, v in groups.items():
        print(k, v["targets"], v["counts"], v["sum_ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=("bounds", "extend", "lock", "report", "audit", "submit", "collect"),
    )
    p.add_argument("panel", nargs="?", choices=tuple(STAGES))
    args = p.parse_args()
    if args.action in ("bounds", "extend", "lock", "report"):
        {"bounds": bounds, "extend": extend, "lock": lock, "report": report}[
            args.action
        ]()
    else:
        if not args.panel:
            p.error("select prior, natural or controlled")
        if args.action in ("audit", "submit"):
            audit_inputs(args.panel)
        if args.action != "audit":
            collect_or_submit(*STAGES[args.panel], args.action)
