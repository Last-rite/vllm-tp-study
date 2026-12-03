"""Measure a paper-weighted sample on the actual cache/queue replay path."""

import argparse
from collections import Counter, defaultdict
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import options, FIT, FIT_MS, CAL
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_recurrence_replay import Cluster, PRIMARY, order_and_clock
from analysis.kv_shared_paper_hardware import actions, predict_donors, GATE, bootstrap
from analysis.kv_shared_papers import corpus, table, view, WORK, OUT, FRAME
from analysis.kv_trust_screen import read_measurements

PROTO = OUT / "replay-sample-protocol.md"
SAMPLE = OUT / "replay-sample.json"
LOCK = OUT / "replay-decisions.json"
VIEWS = WORK / "sample-views"
STAGES = {
    k: ("qasper-replay-" + k, OUT / ("replay-" + k + "-design.json"), out)
    for k, out in [
        ("prior", "prior.json"),
        ("current", "prior.json"),
        ("timing", "anchor.json"),
    ]
}


def prepare():
    sources, _, sep, cue = corpus()
    papers = {p["paper"]: p for p in sources["train"]}
    tracks = table(sources["train"], 4096, "question-first", sep, cue)
    order, ts = order_and_clock(tracks, 16, 10219)
    c = Cluster(PRIMARY)
    by = defaultdict(list)
    for ix, ((i, j), t) in enumerate(zip(order, ts, strict=True)):
        e = tracks[i]["ids"][j]
        ds, wait, pre, _ = options(c, e, ix, t)
        if max(pre) == 0 and any(ds):
            by[e.task].append(
                dict(
                    ordinal=ix,
                    arrival=float(t),
                    gap=wait[1] - wait[0],
                    tag=e.task,
                    target=e.prompt,
                    ds=ds,
                )
            )
        c.dispatch(e, ix, t)
    excluded = {r["paper"] for r in read(FRAME)["rows"]}
    pool = sorted(
        set(by) - excluded, key=lambda tag: fingerprint("paper-replay-family-v1", tag)
    )
    timeds = sorted(
        pool[:96], key=lambda tag: fingerprint("paper-replay-timers-v1", tag)
    )[:12]
    rows, priors = [], []
    for tag in pool[:96]:
        r = min(
            by[tag],
            key=lambda a: fingerprint("paper-replay-arrival-v1", tag, a["ordinal"]),
        )
        p = papers[tag]
        vs = {}
        for j in range(len(p["questions"])):
            v = view(p, j, 4096, "question-first", sep, cue)
            vs[token_hash(v["tokens"])] = v
        atomic_json(VIEWS / (tag + ".json.gz"), dict(views=vs))
        for d in r["ds"]:
            if d is None:
                continue
            assert (
                d["prior_ix"] < r["ordinal"]
                and len({d["origin"], d["last"], r["target"]}) == 3
            )
            d.update(
                tag=tag, prior=fingerprint(d["origin"], d["last"], 3840), length=3840
            )
            priors.append(d)
        rows.append(r)
    assert {d[k] for d in priors for k in ("origin", "last")}.isdisjoint(
        r["target"] for r in rows
    )
    assert len(pool) >= 96 and len(rows) == len(set(r["tag"] for r in rows)) == 96
    keep(
        SAMPLE,
        dict(
            protocol=digest(PROTO),
            reference_census=digest(OUT / "census.json"),
            arrivals=len(order),
            eligible_arrivals=sum(map(len, by.values())),
            eligible_families=len(by),
            eligible_disjoint_families=len(pool),
            timed_papers=timeds,
            rows=rows,
        ),
    )
    stage, seal, _ = STAGES["prior"]
    keep(seal, dict(sample=digest(SAMPLE), rows=priors))
    save_packet(stage, seal, priors, True, stream=VIEWS, publication=OUT)


def lock():
    stage, seal, _ = STAGES["prior"]
    hs = read_measurements(seal, stage)
    cohort = read(SAMPLE)
    fit, cal, model, threshold = (
        read(FIT_MS),
        read(CAL)["fits"],
        read(FIT)["models"],
        read(GATE)["threshold"],
    )
    rows = cohort["rows"]
    curr, timed = [], []
    for r in rows:
        vs = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        estimates = predict_donors(r, vs, hs, model, cal, fit, threshold)
        r["estimates"] = estimates
        r["choices"] = actions(r["gap"], r["ordinal"] % 2, estimates, fit["loo_mae_ms"])
        for w, d in enumerate(r["ds"]):
            if not d:
                continue
            k = fingerprint(d["origin"], r["target"])
            # Use the same device verifier to acquire focal counts in a separate
            # job after choices have been sealed. The prior-packet writer uses 'last'.
            x = dict(
                tag=r["tag"],
                origin=d["origin"],
                last=r["target"],
                target=r["target"],
                prior=k,
                id=k,
                length=3840,
                worker=w,
            )
            curr.append(x)
            if r["tag"] in cohort["timed_papers"]:
                timed.append(x)
    keep(
        LOCK,
        dict(
            sample=digest(SAMPLE),
            history=digest(OUT / (stage + "-raw.json")),
            fits={p.name: digest(p) for p in (FIT, CAL, FIT_MS, GATE)},
            rows=rows,
        ),
    )
    for arm, pairs in [("current", curr), ("timing", timed)]:
        stage, seal, _ = STAGES[arm]
        keep(seal, dict(choices=digest(LOCK), rows=pairs))
        save_packet(stage, seal, pairs, arm == "current", stream=VIEWS, publication=OUT)


def report():
    current, cs, _ = STAGES["current"]
    stage, ts, _ = STAGES["timing"]
    assert all(read(s)["choices"] == digest(LOCK) for s in (cs, ts))
    observed = read_measurements(cs, current)
    raw = read(OUT / (stage + "-raw.json"))
    assert raw["design"] == digest(ts) and read(OUT / (stage + "-accounting.json"))[
        "files"
    ]["raw.json"] == digest(OUT / (stage + "-raw.json"))
    bank = {}
    for a, b in zip(read(ts)["rows"], raw["rows"], strict=True):
        assert a["id"] == b["id"] and b["N"] == 4096 and b["n"] == 3840
        assert all(
            len(v) == 8 and np.isfinite(v).all() and min(v) > 0
            for v in b["timing"].values()
        )
        bank[b["id"]] = b
    errors = defaultdict(list)
    details = []
    action_counts = defaultdict(Counter)
    fit = read(FIT_MS)
    for r in read(LOCK)["rows"]:
        decisions = r["choices"]
        for name, a in decisions.items():
            action_counts[name]["verify"] += a % 2
            action_counts[name]["changed_vs_metadata"] += int(
                a != decisions["metadata"]
            )
        per_donor = defaultdict(list)
        gains = [None, None]
        quality = [None, None]
        for w, d in enumerate(r["ds"]):
            if not d:
                continue
            k = fingerprint(d["origin"], r["target"])
            for arm in ("history", "metadata", "carry"):
                estimate = (
                    (r["estimates"][w][arm] - fit["offset"]) / fit["slope"] * 4096
                )
                per_donor[arm].append(abs(estimate - observed[k]))
            if k in bank:
                b = bank[k]
                gains[w] = np.subtract(b["timing"]["dense"], b["timing"]["anchor"])
                quality[w] = b["quality"]["anchor"]["same_top"]
        for a, vs in per_donor.items():
            errors[a].append(float(np.mean(vs)))
        if any(g is not None for g in gains):
            for w, d in enumerate(r["ds"]):
                assert (d is None) == (gains[w] is None)
            saves = {
                ref: {
                    a: float(
                        np.median(cost_difference(decisions[ref], v, r["gap"], gains))
                    )
                    for a, v in decisions.items()
                }
                for ref in ("metadata", "fresh")
            }
            details.append(
                dict(
                    paper=r["tag"],
                    saves=saves,
                    actual_gap=r["gap"],
                    choices=decisions,
                    same_top=quality,
                    service_gains=[
                        None if g is None else float(np.median(g)) for g in gains
                    ],
                )
            )
    assert len(details) == 12
    summary = {
        ref: {a: bootstrap([r["saves"][ref][a] for r in details]) for a in decisions}
        for ref in ("metadata", "fresh")
    }
    atomic_json(
        OUT / "replay-results.json",
        dict(
            choices=digest(LOCK),
            prior_pairs=len(observed),
            count_mae_paper_weighted={a: bootstrap(v) for a, v in errors.items()},
            history_mae_minus_metadata=bootstrap(
                np.subtract(errors["history"], errors["metadata"])
            ),
            actions=action_counts,
            timing=summary,
            physical=details,
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("prepare", "lock", "report", "submit", "collect"))
    ap.add_argument("stage", choices=STAGES, nargs="?")
    args = ap.parse_args()
    if args.mode in ("submit", "collect"):
        collect_or_submit(*STAGES[args.stage], args.mode)
    else:
        {"prepare": prepare, "lock": lock, "report": report}[args.mode]()
