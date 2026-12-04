"""Prospective worker+mode decisions on real traces and matched two-donor counterfactuals."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import BLOCK, Event, digest, read
from analysis.kv_overnight_screen import (
    OUT as OLD,
    PRIVATE,
    atomic_json,
    private_rows,
    fingerprint,
)
from analysis.kv_long_agent_external import keep
from analysis.kv_recurrence_inputs import OUT as REC, WORK, DESIGN, PACKET, exclusions
from analysis.kv_recurrence_natural import ROSTER
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_recurrence_score import FIT, CAL, Masks, predictions
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_natural_output_quality import submit, collect

OUT = Path("results/kv/joint_finish")
PROTO = OUT / "protocol.md"
FIT_MS = OUT / "millisecond-fit.json"
POPS = OUT / "frames.json.gz"
PAST = "joint-finish-prior"
PRIOR = OUT / "prior-design.json"
LOCK = OUT / "choices.json.gz"
ROSTER_TIME = OUT / "timing-roster.json"
GRID = (-15, -8, -4, -2, -1, 0, 1, 2, 4, 8, 15)
TRAIN = (
    "natural-anchor-service",
    "natural-recurring-mode-target",
    "natural-calibrated-mode",
)


def calibrate():
    points = defaultdict(list)
    sources = {}
    for name in TRAIN:
        file = OLD / (name + "-raw.json")
        seal = OLD / (name + "-design.json")
        r = read(file)
        assert r["design"] == digest(seal)
        sources[name] = digest(file)
        for x, y in zip(read(seal)["rows"], r["rows"], strict=True):
            assert x["id"] == y["id"]
            if y["N"] != 4096:
                continue
            t = y["timing"]
            gain = np.median(np.array(t["dense"]) - np.array(t["anchor"]))
            points[x["origin"], x["target"]].append(
                ((y["n"] - y["failed"]["anchor"]) / 4096, gain)
            )
    xy = np.array([np.mean(v, axis=0) for v in points.values()])

    def fit(x, y):
        return np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), y, rcond=None)[0]

    a, b = fit(*xy.T)
    assert b > 0
    loo = []
    for i, v in enumerate(xy):
        sub = np.delete(xy, i, axis=0)
        offset, slope = fit(*sub.T)
        loo.append(float(v[1] - offset - slope * v[0]))
    spec = dict(
        protocol=digest(PROTO),
        offset=a,
        slope=b,
        break_even=-a / b,
        loo_mae_ms=float(np.mean(np.abs(loo))),
        timing_pairs=[list(k) for k in points],
        examples=xy.tolist(),
        sources=sources,
    )
    keep(FIT_MS, spec)
    return spec


def choose(gap, gains, parity):
    # Workers use the same fresh execution, so a common additive wait cancels.
    waits = (max(0.0, -gap), max(0.0, gap))
    options = [(waits[w], 0, w != parity, w) for w in range(2)]
    options.extend(
        (waits[w] - v, 1, w != parity, w) for w, v in enumerate(gains) if v is not None
    )
    _, verify, _, rank = min(options)
    return 2 * rank + verify


def topology(ds):
    ds = [d for d in ds if d]
    return (
        "single"
        if len(ds) == 1
        else ("distinct" if ds[0]["origin"] != ds[1]["origin"] else "same")
    )


def options(cluster, e, i, arr):
    cluster.publish(arr)
    ds = []
    waits = []
    prefix = []
    residents = []
    for w in cluster.workers:
        waits.append(max(0.0, w.free - arr))
        prefix.append(w.prefix.match(e) * BLOCK)
        ent = w.origins.cache.get(e.span)
        residents.append(ent[0] if ent else None)
        previous = w.previous.get(e.span)
        ok = ent and previous and previous[0] == w.generation[e.span] and previous[4]
        if (
            ok
            and len({ent[0], previous[1], e.prompt}) == 3
            and prefix[-1] <= e.length - e.size
        ):
            assert previous[2] <= arr and previous[3] < i
            ds.append(dict(origin=ent[0], last=previous[1], prior_ix=previous[3]))
        else:
            ds.append(None)
    return ds, waits, prefix, residents


def donor(d, tag, size, z, views, models, cal, fit):
    if not d:
        return None
    n = size - 32

    def value(accepted):
        return predictions(
            {"size": size}, d["origin"], d["last"], z, accepted, views, models, cal
        )

    # Same shape metadata for both extremes. Clamp imported calibrated predictions
    # to the number of candidate rows this worker can actually reuse.
    lo = value(0)
    hi = value(n)
    assert lo["metadata"] == hi["metadata"]

    def gain(frac):
        return float(fit["offset"] + fit["slope"] * np.clip(frac, 0, n / 4096))

    return dict(
        d,
        prior=fingerprint(d["origin"], d["last"], n),
        meta=gain(lo["metadata"]),
        extremes=[gain(lo["history"]), gain(hi["history"])],
    )


def screen_record(panel, tag, repo, i, z, size, ds, waits):
    gap = waits[1] - waits[0]
    meta = choose(gap, [d["meta"] if d else None for d in ds], i % 2)
    corners = product(*(d["extremes"] if d else [None] for d in ds))
    acts = sorted({choose(gap, s, i % 2) for s in corners})
    return dict(
        id=fingerprint(panel, tag, i, z),
        panel=panel,
        tag=tag,
        repo=repo,
        ordinal=i,
        target=z,
        size=size,
        ds=ds,
        waits=waits,
        topology=topology(ds),
        meta=meta,
        corners=acts,
        possible=any(x != meta for x in acts),
    )


def natural(fit, models, cal):
    banned, old = exclusions()
    rows = []
    c = Counter()
    for job in read(ROSTER)["rows"]:
        tag = job["tag"]
        file = WORK / "natural" / (tag + ".json.gz")
        assert digest(file) == read(REC / "natural" / f"{tag}.json")["packet"]
        d = private_rows(file)
        order = d["orders"]["8"]
        rng = np.random.default_rng(10219 + job["shard"])
        gaps = rng.exponential(size=len(order) - 1)
        clock = np.r_[0, np.cumsum(gaps * (100 * (len(order) - 1) / gaps.sum()))]
        cluster = Cluster(PRIMARY)
        cache = {}
        for i, (j, arr) in enumerate(zip(order, clock, strict=True)):
            name, n, blocks, z, unit, size = d["records"][j]
            repo = name.rsplit("-", 1)[0]
            e = Event(name, "natural", n, tuple(blocks), z, unit, size, False)
            ds, wait, prefix, res = options(cluster, e, i, arr)
            step = cluster.dispatch(e, i, arr)
            c["arrivals"] += 1
            c["bootstrap"] += step["bootstrap"]
            c["any_ordinary"] += bool(max(prefix))
            if n != 4096 or not unit or repo in banned or z in old or max(prefix):
                continue
            c["no_prefix_heldout_tool"] += 1
            c["distinct_resident_origins"] += all(res) and res[0] != res[1] or 0
            if not any(ds) or any(
                x and (x["origin"] in old or x["last"] in old) for x in ds
            ):
                continue
            local = []
            for x in ds:
                if not x:
                    local.append(None)
                    continue
                key = (x["origin"], x["last"], z)
                if key not in cache:
                    cache[key] = donor(x, tag, size, z, d["views"], models, cal, fit)
                local.append(dict(cache[key], prior_ix=x["prior_ix"]))
            row = screen_record("natural", tag, repo, i, z, size, local, wait)
            rows.append(row)
            c[row["topology"]] += 1
    expected = read(REC / "natural.json")["counts"]
    assert (
        expected["arrivals"] == c["arrivals"]
        and expected["all_bootstrap"] == c["bootstrap"]
    )
    return rows, dict(c)


def controlled(fit, models, cal):
    design = read(DESIGN)
    assert design["packet"] == digest(PACKET)
    p = private_rows(PACKET)
    banks = Masks(design["tracks"])
    rows = []
    known = {}
    for t in design["tracks"]:
        ids = t["ids"]
        if len(ids) < 5:
            continue
        tag = t["tag"]
        sz = t["size"]
        for i, z in enumerate(ids[4:], 4):
            ds = []
            for w in range(2):
                o, h = ids[w], ids[w + 2]
                v = donor(
                    dict(origin=o, last=h, prior_ix=w + 2),
                    tag,
                    sz,
                    z,
                    p["views"],
                    models,
                    cal,
                    fit,
                )
                ds.append(v)
                known[v["prior"]] = sz - 32 - banks.accepted(t["unit"], o, h)
            r = screen_record("controlled", tag, t["repo"], i, z, sz, ds, [0.0, 0.0])
            assert r["topology"] == "distinct"
            rows.append(r)
    return rows, known


def prepare():
    fit = calibrate()
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    nat, stats = natural(fit, models, cal)
    ctl, past = controlled(fit, models, cal)
    assert len({r["id"] for r in nat + ctl}) == len(nat) + len(ctl)
    eligible = read(REC / "natural-prior-choices.json")
    for r in eligible["rows"]:
        k = fingerprint(r["origin"], r["previous"], r["size"] - 32)
        if k in past:
            assert past[k] == r["prior_failed"]
        past[k] = r["prior_failed"]
    atomic_json(
        POPS,
        dict(protocol=digest(PROTO), fit=digest(FIT_MS), stats=stats, rows=nat + ctl),
    )

    def need(r):
        return {d["prior"] for d in r["ds"] if d and d["prior"] not in past}

    candidates = [r for r in nat if r["possible"] and need(r)]
    selected = set()
    by = defaultdict(list)
    for r in sorted(
        candidates, key=lambda r: fingerprint("joint-natural-prior", r["id"])
    ):
        by[r["repo"]].append(r)
    for j in range(max((len(v) for v in by.values()), default=0)):
        for family in sorted(by, key=lambda s: fingerprint("joint-family", s)):
            if j < len(by[family]) and len(selected | need(by[family][j])) <= 160:
                selected |= need(by[family][j])
    design = {}
    for r in nat:
        for d in r["ds"]:
            if d and d["prior"] in selected:
                design[d["prior"]] = dict(
                    prior=d["prior"],
                    origin=d["origin"],
                    last=d["last"],
                    tag=r["tag"],
                    length=r["size"] - 32,
                )
    rows = [design[k] for k in sorted(design)]
    keep(PRIOR, dict(frame=digest(POPS), known=past, rows=rows))
    save_packet(PAST, PRIOR, rows, True, stream=WORK / "natural", publication=OUT)
    print(
        "service conversion",
        fit["offset"],
        fit["slope"],
        "break-even",
        fit["break_even"],
        "LOO MAE",
        fit["loo_mae_ms"],
    )
    print(
        "natural",
        stats,
        "possible",
        sum(r["possible"] for r in nat),
        "controlled",
        len(ctl),
        "missing priors selected",
        len(rows),
        flush=True,
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("action", choices=("prepare", "submit", "collect"))
    {
        "prepare": prepare,
        "submit": lambda: submit(PRIVATE / PAST, PAST, 6, publication=OUT),
        "collect": lambda: collect(
            PRIVATE / PAST, PAST, PRIOR, "prior.json", publication=OUT
        ),
    }[arg.parse_args().action]()
