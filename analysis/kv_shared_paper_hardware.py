"""Seal paper-routing decisions using past-only measurements and score paired H100 arms."""

import argparse
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT, CAL, FIT_MS, choose
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_score import predictions
from analysis.kv_shared_papers import FRAME, DESIGN, OUT, STAGE, WORK, PANELS, PROTOCOL
from analysis.kv_trust_inputs import similarity, GATE
from analysis.kv_trust_screen import read_measurements

LOCK = OUT / "development-decisions.json"
GAPS = (-4, 0, 4)


def stage_for(panel):
    return "qasper-dev-" + panel, OUT / (panel + "-service.json")


def actions(gap, parity, estimates, margin):
    acts = {
        arm: choose(gap, [d[arm] if d else None for d in estimates], parity)
        for arm in ("metadata", "history", "gate", "carry")
    }
    fresh = choose(gap, [None, None], parity)
    m = acts["metadata"]
    w = m // 2
    debt = (max(-gap, 0), max(gap, 0))[w]
    marginal = m % 2 == 1 and 0 < estimates[w]["metadata"] - debt <= margin
    acts.update(
        fresh=fresh,
        veto=fresh if marginal and estimates[w]["history"] - debt <= -margin else m,
        metadata_margin=fresh if marginal else m,
    )
    return acts


def predict_donors(r, views, history, models, cal, fit, threshold):
    estimates = []
    for d in r["ds"]:
        if d is None:
            estimates.append(None)
            continue
        n = d["length"]
        past = history[d["prior"]]
        vals = predictions(
            {"size": n + 32},
            d["origin"],
            d["last"],
            r["target"],
            past,
            views,
            models,
            cal,
        )
        est = {
            a: float(fit["offset"] + fit["slope"] * np.clip(v, 0, n / 4096))
            for a, v in vals.items()
        }
        sim = similarity(views[d["last"]], views[r["target"]])
        est.update(
            gate=est["history" if sim >= threshold else "metadata"],
            similarity=sim,
            past=past,
        )
        estimates.append(est)
    return estimates


def lock():
    assert read(DESIGN)["frame"] == digest(FRAME) and read(FRAME)["protocol"] == digest(
        PROTOCOL
    )
    history = read_measurements(DESIGN, STAGE)
    models, cal, fit = read(FIT)["models"], read(CAL)["fits"], read(FIT_MS)
    threshold = read(GATE)["threshold"]
    rows = read(FRAME)["rows"]
    for r in rows:
        views = private_rows(WORK / "views" / (r["tag"] + ".json.gz"))["views"]
        estimates = predict_donors(r, views, history, models, cal, fit, threshold)
        r["estimates"] = estimates
        r["choices"] = {
            str(g): actions(g, r["ordinal"] % 2, estimates, fit["loo_mae_ms"])
            for g in GAPS
        }
    keep(
        LOCK,
        dict(
            prior_measurements=digest(OUT / (STAGE + "-raw.json")),
            frame=digest(FRAME),
            fits={p.name: digest(p) for p in (FIT, CAL, FIT_MS, GATE)},
            rows=rows,
        ),
    )
    for panel in PANELS:
        stage, seal = stage_for(panel)
        pairs = [
            dict(
                tag=r["tag"],
                origin=d["origin"],
                target=r["target"],
                length=r["length"],
                id=fingerprint(d["origin"], r["target"]),
                paper=r["paper"],
                worker=w,
            )
            for r in rows
            if r["panel"] == panel
            for w, d in enumerate(r["ds"])
        ]
        keep(seal, dict(choices=digest(LOCK), rows=pairs))
        save_packet(stage, seal, pairs, False, stream=WORK / "views", publication=OUT)


def bootstrap(xs):
    a = np.array(xs)
    rng = np.random.default_rng(76821)
    indices = rng.integers(0, len(a), size=(10000, len(a)))
    return dict(
        mean=float(a.mean()),
        median=float(np.median(a)),
        paper_bootstrap_95=np.quantile(
            a[indices].mean(axis=1), [0.025, 0.975]
        ).tolist(),
    )


def report():
    rows = read(LOCK)["rows"]
    evaluated = []
    for panel in PANELS:
        stage, seal = stage_for(panel)
        source = OUT / (stage + "-raw.json")
        raw = read(source)
        receipt = read(OUT / (stage + "-accounting.json"))
        assert raw["design"] == digest(seal) and receipt["files"]["raw.json"] == digest(
            source
        )
        assert read(seal)["choices"] == digest(LOCK)
        bank = {}
        for x, y in zip(read(seal)["rows"], raw["rows"], strict=True):
            assert x["id"] == y["id"] and x["length"] == y["n"] and y["N"] == 4096
            assert all(
                len(v) == 8 and np.isfinite(v).all() and min(v) > 0
                for v in y["timing"].values()
            )
            bank[x["id"]] = y
        for r in (r for r in rows if r["panel"] == panel):
            pairs = [bank[fingerprint(d["origin"], r["target"])] for d in r["ds"]]
            gains = [
                np.subtract(y["timing"]["dense"], y["timing"]["anchor"]) for y in pairs
            ]
            med = [float(np.median(g)) for g in gains]
            quality = [y["quality"]["anchor"]["same_top"] for y in pairs]
            item = dict(
                paper=r["paper"],
                panel=panel,
                pairs=med,
                positive_repeats=[int(sum(g > 0)) for g in gains],
                same_top=quality,
                accepted=[y["n"] - y["failed"]["anchor"] for y in pairs],
                gaps={},
            )
            for gap in GAPS:
                a = r["choices"][str(gap)].copy()
                a["oracle"] = choose(gap, med, r["ordinal"] % 2)
                a["quality_oracle"] = choose(
                    gap,
                    [v if q else None for v, q in zip(med, quality)],
                    r["ordinal"] % 2,
                )

                def saved(ref):
                    return {
                        k: float(np.median(cost_difference(a[ref], v, gap, gains)))
                        for k, v in a.items()
                    }

                item["gaps"][str(gap)] = dict(
                    actions=a, vs_meta=saved("metadata"), vs_fresh=saved("fresh")
                )
            evaluated.append(item)
    groups = {}
    for group in (*PANELS, "balanced_all"):
        part = [r for r in evaluated if r["panel"] == group or group == "balanced_all"]
        groups[group] = {}
        for g in map(str, GAPS):
            records = [r["gaps"][g] for r in part]
            groups[group][g] = {
                k: {
                    base: bootstrap([r[base][k] for r in records])
                    for base in ("vs_meta", "vs_fresh")
                }
                for k in records[0]["actions"]
            }
    profitable = sum(
        any(
            q and m > 0 and reps >= 6
            for q, m, reps in zip(r["same_top"], r["pairs"], r["positive_repeats"])
        )
        for r in evaluated
    )
    missed = sum(r["gaps"]["0"]["vs_meta"]["quality_oracle"] > 1 for r in evaluated)
    atomic_json(
        OUT / "development-results.json",
        dict(
            choices=digest(LOCK),
            groups=groups,
            rows=evaluated,
            quality_agreeing_repeatable_profitable_papers=profitable,
            quality_oracle_beats_metadata_by_1ms_papers=missed,
            advance_headroom=profitable >= 3 and missed >= 2,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("lock", "submit", "collect", "report"))
    p.add_argument("panel", choices=("prior", *PANELS), nargs="?")
    args = p.parse_args()
    if args.mode == "lock":
        lock()
    elif args.mode == "report":
        report()
    else:
        if args.panel == "prior":
            stage, seal, out = STAGE, DESIGN, "prior.json"
        elif args.panel in PANELS:
            stage, seal = stage_for(args.panel)
            out = "anchor.json"
        else:
            p.error("select a panel")
        collect_or_submit(stage, seal, out, args.mode)
