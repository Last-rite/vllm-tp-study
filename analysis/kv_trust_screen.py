"""Screen all original arrivals, retain donor provenance, and freeze the historical measurements."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import numpy as np
from analysis.kv_cache_residency import Event, read, digest
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_joint_finish import options, choose, GRID, FIT, CAL, FIT_MS, donor
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint, PRIVATE
from analysis.kv_long_agent_external import keep
from analysis.kv_trust_inputs import (
    OUT,
    STREAM,
    GATE,
    SOURCES,
    exclusions_full,
    similarity,
)
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_natural_output_quality import submit, collect

FRAME = OUT / "frame.json.gz"
PRIOR = OUT / "prior-design.json"
PAST = "context-trust-prior"
COUNT = "context-trust-target-count"
TIME = "context-trust-service"
TARGET = OUT / "target-count-design.json"
SERVICE = OUT / "service-design.json"


def range_actions(ds, gap, parity, arm):
    """A superset if two donor observations happen to be statistically dependent."""
    ranges = []
    for d in ds:
        if d is None:
            ranges.append([None])
        elif arm == "metadata" or (arm == "gate" and not d["trust"]):
            ranges.append([d["meta"]])
        else:
            ranges.append(d["extremes"])
    return sorted({choose(gap, x, parity) for x in product(*ranges)})


def prioritization(rs, salt):
    by = defaultdict(list)
    for r in sorted(rs, key=lambda v: fingerprint(salt, v["id"])):
        by[r["repo"]].append(r)
    for j in range(max((len(v) for v in by.values()), default=0)):
        for family in sorted(by, key=lambda v: fingerprint(salt + "-family", v)):
            if j < len(by[family]):
                yield by[family][j]


def screen():
    jobs = read(SOURCES)["rows"]
    fit = read(FIT_MS)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    gate = read(GATE)
    excluded, old, units = exclusions_full()
    rows = []
    tot = Counter()
    infos = {}
    for job in jobs:
        tag = job["tag"]
        path = STREAM / (tag + ".json.gz")
        info = read(OUT / "segments" / ("natural-tool-segment-" + tag + ".json"))
        assert digest(path) == info["private"] and info["source"] == job["sha"]
        infos[tag] = info["private"]
        d = private_rows(path)
        order = d["orders"]["8"]
        records = d["records"]
        views = d["views"]
        cache = {}
        rng = np.random.default_rng(10219 + job["shard"])
        gaps = rng.exponential(size=len(order) - 1)
        clock = np.r_[0, np.cumsum(gaps * (100 * (len(order) - 1) / gaps.sum()))]
        cl = Cluster(PRIMARY)
        for i, (idx, arrival) in enumerate(zip(order, clock, strict=True)):
            task, N, blocks, z, unit, size = records[idx]
            repo = task.rsplit("-", 1)[0]
            e = Event(task, "natural", N, tuple(blocks), z, unit, size, False)
            ds, wait, prefix, _ = options(cl, e, i, arrival)
            gen = [w.generation.get(unit) for w in cl.workers]
            update = cl.dispatch(e, i, arrival)
            tot["arrivals"] += 1
            tot["bootstrap"] += update["bootstrap"]
            tot["ordinary_hit"] += bool(max(prefix))
            if N != 4096 or not unit or size - 32 < 820 or max(prefix) or not any(ds):
                continue
            tot["before_holdout"] += 1
            if repo in excluded:
                tot["excluded_repository"] += 1
                continue
            if unit in units:
                tot["calibration_unit"] += 1
                continue
            if z in old or any(
                x and (x["origin"] in old or x["last"] in old) for x in ds
            ):
                tot["excluded_hash"] += 1
                continue
            loc = []
            same = True
            for w, x in enumerate(ds):
                if x is None:
                    loc.append(None)
                    continue
                o, h = x["origin"], x["last"]
                original, prev = (records[order[ix]] for ix in (gen[w], x["prior_ix"]))
                assert original[3] == o and prev[3] == h and gen[w] < x["prior_ix"] < i
                if any(y[0].rsplit("-", 1)[0] != repo for y in [original, prev]):
                    same = False
                    break
                key = (o, h, z)
                if key not in cache:
                    val = donor(x, tag, size, z, views, models, cal, fit)
                    s = similarity(views[h], views[z])
                    val.update(
                        sim=s, trust=s >= gate["threshold"], state=fingerprint(o, h, z)
                    )
                    cache[key] = val
                loc.append(dict(cache[key], prior_ix=x["prior_ix"], origin_ix=gen[w]))
            if not same:
                tot["cross_repository"] += 1
                continue
            gap = wait[1] - wait[0]

            def could_change(g):
                available = {
                    a
                    for arm in ("metadata", "history", "gate")
                    for a in range_actions(loc, g, i % 2, arm)
                }
                return len(available) > 1

            r = dict(
                id=fingerprint("context-trust", tag, i, z),
                repo=repo,
                tag=tag,
                ordinal=i,
                target=z,
                size=size,
                unit=unit,
                ds=loc,
                gap=gap,
                possible_actual=could_change(gap),
                possible_grid=any(could_change(g) for g in GRID),
            )
            rows.append(r)
    assert all(r["repo"] not in excluded for r in rows)
    atomic_json(
        FRAME,
        dict(
            gate=digest(GATE),
            sources=digest(SOURCES),
            packets=infos,
            excluded_repos=len(excluded),
            excluded_prompts=len(old),
            excluded_units=len(units),
            counters=dict(tot),
            rows=rows,
        ),
    )
    # Choose one donor-state uniformly by hash within each hashed repository.
    states = defaultdict(dict)
    for r in rows:
        for x in r["ds"]:
            if x:
                states[r["repo"]].setdefault(x["state"], (r, x))
    sampled = []
    for repo in sorted(states, key=lambda k: fingerprint("trust-random-repo", k))[:48]:
        k = min(states[repo], key=lambda s: fingerprint("trust-random-state", s))
        sampled.append(states[repo][k])
    need = {x["prior"] for _, x in sampled}
    for which in ["possible_actual", "possible_grid"]:
        for r in prioritization([r for r in rows if r[which]], "trust-prior-" + which):
            keys = {x["prior"] for x in r["ds"] if x}
            if len(need | keys) <= 200:
                need |= keys
    by = {}
    for r in rows:
        for x in r["ds"]:
            if x and x["prior"] in need:
                by[x["prior"]] = dict(
                    tag=r["tag"],
                    prior=x["prior"],
                    origin=x["origin"],
                    last=x["last"],
                    length=r["size"] - 32,
                )
    planned = [by[k] for k in sorted(by)]
    keep(
        PRIOR,
        dict(
            frame=digest(FRAME),
            eligible_repositories=sorted(states),
            random_states=[x["state"] for _, x in sampled],
            rows=planned,
        ),
    )
    save_packet(PAST, PRIOR, planned, True, stream=STREAM, publication=OUT)
    print(
        "source",
        dict(tot),
        "eligible",
        len(rows),
        "repositories",
        len(states),
        "possible actual/grid",
        sum(r["possible_actual"] for r in rows),
        sum(r["possible_grid"] for r in rows),
        "random states",
        len(sampled),
        "priors",
        len(planned),
        flush=True,
    )


def read_measurements(seal, stage):
    spec = read(seal)
    if not spec["rows"]:
        return {}
    raw = read(seal.parent / (stage + "-raw.json"))
    assert raw["design"] == digest(seal)
    result = {}
    for x, y in zip(spec["rows"], raw["rows"], strict=True):
        assert (
            x["prior"] == y["id"]
            and x["length"] == y["n"]
            and 0 <= y["failed"] <= y["n"]
        )
        result[y["id"]] = y["n"] - y["failed"]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("screen", "submit", "collect"))
    action = p.parse_args().action
    if action == "screen":
        screen()
    elif read(PRIOR)["rows"]:
        if action == "submit":
            submit(PRIVATE / PAST, PAST, 5, publication=OUT)
        else:
            collect(PRIVATE / PAST, PAST, PRIOR, "prior.json", publication=OUT)
