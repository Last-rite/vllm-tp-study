"""Replay a new open-loop load panel and request only potentially informative prior counts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import Event, read, digest
from analysis.kv_joint_finish import options, donor, FIT, CAL, FIT_MS
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint, PRIVATE
from analysis.kv_trust_inputs import GATE, exclusions_full, similarity
from analysis.kv_trust_screen import (
    FRAME as PREVIOUS_FRAME,
    PRIOR as PREVIOUS_PRIOR,
    prioritization,
)
from analysis.kv_trust_choices import choices
from analysis.kv_trust_results import identical_rules
from analysis.kv_natural_output_quality import submit, collect
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_low_overlap_archive import prior_counts
from analysis.kv_low_overlap_sources import OUT, STREAM, SOURCE, PROTOCOL, roster

LOADS = (70, 35, 90)
COHORTS = ("new", "returning")
FRAME = OUT / "frame.json.gz"
PRIOR = OUT / "prior-design.json"
PAST = "low-overlap-opportunity-prior"
TIME = "low-overlap-opportunity-time"
SERVICE = OUT / "service-design.json"
DECISIONS = OUT / "decisions.json.gz"


@lru_cache(maxsize=1)
def setup():
    banned, hashes, units = exclusions_full()
    prev = private_rows(PREVIOUS_FRAME)
    returning = set(read(PREVIOUS_PRIOR)["eligible_repositories"])
    assert returning == {r["repo"] for r in prev["rows"]}
    for r in prev["rows"]:
        hashes.add(r["target"])
        for d in r["ds"]:
            if d:
                hashes.update([d["origin"], d["last"]])
    return (
        banned,
        hashes,
        units,
        returning,
        read(FIT)["models"],
        read(CAL)["fits"],
        read(FIT_MS),
        read(GATE)["threshold"],
    )


def observed_clock(normalized, load):
    # A service lasts 140 ms on each of two workers; the mean interval is 70 / utilization in ms.
    return np.r_[0, np.cumsum(normalized * (7000.0 / load))]


def screen_one(job):
    tag = job["tag"]
    path = STREAM / (tag + ".json.gz")
    spec = read(OUT / "segments" / ("natural-tool-segment-" + tag + ".json"))
    assert digest(path) == spec["private"] and spec["source"] == job["sha"]
    data = private_rows(path)
    order = data["orders"]["8"]
    records = data["records"]
    views = data["views"]
    banned, hashes, units, returning, models, cal, fit, threshold = setup()
    rng = np.random.default_rng(10219 + job["shard"])
    gaps = rng.exponential(size=len(order) - 1)
    gaps /= gaps.mean()
    events = [
        Event(t, "natural", n, tuple(bs), z, u, size, False)
        for t, n, bs, z, u, size in records
    ]
    cache = {}
    rows = []
    counts = {}
    eligible_families = defaultdict(set)
    low_families = defaultdict(set)
    for load in LOADS:
        clock = observed_clock(gaps, load)
        cl = Cluster(PRIMARY)
        cnt = Counter()
        for i, (j, arr) in enumerate(zip(order, clock, strict=True)):
            task, N, _, z, unit, size = records[j]
            repo = task.rsplit("-", 1)[0]
            ev = events[j]
            examine = N == 4096 and unit and size - 32 >= 820
            if examine:
                ds, wait, pref, _ = options(cl, ev, i, arr)
                generations = [w.generation.get(unit) for w in cl.workers]
            update = cl.dispatch(ev, i, arr)
            cnt["arrivals"] += 1
            cnt["bootstrap"] += update["bootstrap"]
            if not examine or max(pref) > 0 or not any(ds):
                continue
            cnt["structural"] += 1
            if (
                repo in banned
                or unit in units
                or z in hashes
                or any(d and (d["last"] in hashes or d["origin"] in hashes) for d in ds)
            ):
                continue
            cohort = "returning" if repo in returning else "new"
            gid = f"{load}/{cohort}"
            both = True
            local = []
            for w, d in enumerate(ds):
                if not d:
                    local.append(None)
                    continue
                o, h = d["origin"], d["last"]
                ix = generations[w]
                last = d["prior_ix"]
                a, p = records[order[ix]], records[order[last]]
                assert (
                    ix < last < i and a[3] == o and p[3] == h and a[4] == p[4] == unit
                )
                if any(jj[0].rsplit("-", 1)[0] != repo for jj in (a, p)):
                    both = False
                    break
                k = (o, h, z)
                if k not in cache:
                    sim = similarity(views[h], views[z])
                    v = donor(d, tag, size, z, views, models, cal, fit)
                    cache[k] = dict(v, sim=sim, trust=sim >= threshold)
                local.append(dict(cache[k], origin_ix=ix, prior_ix=last))
            if not both:
                continue
            eligible_families[gid].add(repo)
            cnt[cohort + "/eligible"] += 1
            if all(not d or d["trust"] for d in local):
                continue
            low_families[gid].add(repo)
            cnt[cohort + "/low"] += 1
            gap = wait[1] - wait[0]
            a = choices(local, gap, i % 2)
            fixed = None not in (a["gate"], a["history"])
            if (fixed and a["gate"] == a["history"]) or identical_rules(
                local, "gate", "history"
            ):
                cnt[cohort + "/low_certified_equal"] += 1
                continue
            cnt[cohort + "/possible"] += 1
            rows.append(
                dict(
                    id=fingerprint("low-overlap", tag, i, z, load),
                    load=load,
                    cohort=cohort,
                    tag=tag,
                    repo=repo,
                    ordinal=i,
                    target=z,
                    size=size,
                    unit=unit,
                    gap=gap,
                    wait=wait,
                    ds=local,
                )
            )
        assert cnt["arrivals"] == spec["arrivals"]
        for c in COHORTS:
            assert (
                cnt[c + "/low"]
                == cnt[c + "/possible"] + cnt[c + "/low_certified_equal"]
            )
        counts[str(load)] = dict(cnt)
    return dict(
        tag=tag,
        packet=spec["private"],
        counts=counts,
        rows=rows,
        eligible_families={k: sorted(v) for k, v in eligible_families.items()},
        low_families={k: sorted(v) for k, v in low_families.items()},
    )


def screen():
    jobs = roster()
    with ProcessPoolExecutor(max_workers=3) as pool:
        segments = list(pool.map(screen_one, jobs))
    rows = [r for x in segments for r in x.pop("rows")]
    assert len(set(r["id"] for r in rows)) == len(rows)
    atomic_json(
        FRAME,
        dict(
            protocol=digest(PROTOCOL),
            sources=digest(SOURCE),
            gate=digest(GATE),
            models=digest(FIT),
            calibration=digest(CAL),
            time_fit=digest(FIT_MS),
            segments=segments,
            rows=rows,
        ),
    )
    all_pairs = {}
    for r in rows:
        for d in r["ds"]:
            if d:
                all_pairs[d["prior"]] = dict(
                    tag=r["tag"],
                    prior=d["prior"],
                    origin=d["origin"],
                    last=d["last"],
                    length=r["size"] - 32,
                )
    archived, proofs = prior_counts(all_pairs)
    need = set()
    for load in LOADS:
        for cohort in COHORTS:
            rs = [r for r in rows if (r["load"], r["cohort"]) == (load, cohort)]
            for r in prioritization(rs, "low-overlap-priors-v1"):
                keys = {d["prior"] for d in r["ds"] if d} - archived.keys()
                if len(need | keys) <= 256:
                    need |= keys
    planned = [all_pairs[k] for k in sorted(need)]
    keep(
        PRIOR,
        dict(
            frame=digest(FRAME),
            rows=planned,
            all_priors=len(all_pairs),
            archived=archived,
            proofs=proofs,
        ),
    )
    save_packet(PAST, PRIOR, planned, True, stream=STREAM, publication=OUT)
    for load in LOADS:
        print(
            load,
            dict(sum((Counter(x["counts"][str(load)]) for x in segments), Counter())),
            flush=True,
        )
    print("potential exposures", len(rows), "prior pairs", len(planned), flush=True)


def collect_or_submit(stage, seal, output, action):
    if not read(seal)["rows"]:
        print("No GPU measurements required for", stage)
        return
    if action == "submit":
        submit(PRIVATE / stage, stage, 5, publication=seal.parent)
    else:
        collect(PRIVATE / stage, stage, seal, output, publication=seal.parent)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("screen", "submit", "collect"))
    a = p.parse_args().action
    if a == "screen":
        screen()
    else:
        collect_or_submit(PAST, PRIOR, "prior.json", a)
