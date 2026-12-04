"""Find natural distinct-donor states and construct paired temporal context controls."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np

from analysis.kv_cache_residency import Event, BLOCK, digest, read
from analysis.kv_crossover_sources import OUT, PROTO, SOURCE, ROOT, STREAM, sources
from analysis.kv_joint_finish import FIT, CAL, FIT_MS, donor, options
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import (
    FRAME as PREV_FRAME,
    setup as previous_setup,
    observed_clock,
)
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_recurrence_replay import Cluster, PRIMARY
from analysis.kv_trust_inputs import GATE, similarity

SELECTED = ROOT / "selected"
FRAME = OUT / "frame.json.gz"
PRIOR = OUT / "prior-design.json"
PAST = "crossover-prior"
LOCK = OUT / "choices.json"


@lru_cache(maxsize=1)
def settings():
    banned, hashes, units, prev, models, cal, fit, threshold = previous_setup()
    f = private_rows(PREV_FRAME)
    banned = (
        banned
        | prev
        | {
            repo
            for s in f["segments"]
            for vs in s["eligible_families"].values()
            for repo in vs
        }
    )
    return banned, hashes, units, models, cal, fit, threshold


def splice(base, origin):
    n = base["start"]
    b = origin["start"]
    assert min(n, b) >= 1024 + BLOCK and base["unit"] == origin["unit"]
    assert base["tokens"][n:] == origin["tokens"][b:]
    tokens = (
        base["tokens"][: n - 1024] + origin["tokens"][b - 1024 : b] + base["tokens"][n:]
    )
    return dict(base, tokens=tokens)


def construction(tag, repo, unit, track, views):
    # The first feasible four distinct prompts in trace order; only the later inputs change.
    blocks = [tuple(views[h]["tokens"][:BLOCK]) for _, h in track]
    for j, (ia, a) in enumerate(track[:-3]):
        for k in range(j + 1, len(track) - 2):
            ib, b = track[k]
            if blocks[k] == blocks[j] or similarity(views[a], views[b]) > 0.25:
                continue
            first = {blocks[j], blocks[k]}
            for t in range(k + 1, len(track) - 1):
                if blocks[t] in first:
                    continue
                ih, h = track[t]
                for v in range(t + 1, len(track)):
                    if blocks[v] in first or blocks[v] == blocks[t]:
                        continue
                    iz, z = track[v]
                    return dict(
                        tag=tag,
                        repo=repo,
                        unit=unit,
                        base=[a, b, h, z],
                        ordinals=[ia, ib, ih, iz],
                        size=len(views[z]["tokens"]) - views[z]["start"],
                    )
    return None


def describe(tag, size, z, views, ds):
    _, _, _, models, cal, fit, threshold = settings()
    vals = []
    for d in ds:
        sim = similarity(views[d["last"]], views[z])
        vals.append(
            dict(
                donor(d, tag, size, z, views, models, cal, fit),
                sim=sim,
                trust=sim >= threshold,
            )
        )
    return vals


def natural_rank(r):
    a, b = [d["meta"] for d in r["ds"]]
    return (
        -int(min(a, b) < 0 < max(a, b)),
        -max(a, b),
        -abs(a - b),
        fingerprint("crossover-natural-rank", r["id"]),
    )


def control_rank(r):
    return (
        -r["size"],
        fingerprint("crossover-control-rank", r["tag"], r["repo"], r["base"]),
    )


def scan(job):
    tag = job["tag"]
    p = STREAM / (tag + ".json.gz")
    rec = read(OUT / "segments" / ("natural-tool-segment-" + tag + ".json"))
    assert rec["source"] == job["sha"] and digest(p) == rec["private"]
    data = private_rows(p)
    order = data["orders"]["8"]
    records = data["records"]
    views = data["views"]
    banned, hashes, units, *_ = settings()
    gaps = np.random.default_rng(10219 + job["shard"]).exponential(size=len(order) - 1)
    clock = observed_clock(gaps / gaps.mean(), 70)
    cluster = Cluster(PRIMARY)
    cnt = Counter()
    rows = []
    tracks = defaultdict(dict)
    for i, (j, arr) in enumerate(zip(order, clock, strict=True)):
        task, N, blocks, z, unit, size = records[j]
        repo = task.rsplit("-", 1)[0]
        ev = Event(task, "natural", N, tuple(blocks), z, unit, size, False)
        cnt["arrivals"] += 1
        examine = N == 4096 and unit and size - 32 >= 820
        if examine:
            cnt["full_length_eligible_span"] += 1
            ds, wait, pref, _ = options(cluster, ev, i, arr)
            origins = [w.generation.get(unit) for w in cluster.workers]
        res = cluster.dispatch(ev, i, arr)
        cnt["bootstrap"] += res["bootstrap"]
        if not examine:
            continue
        if (
            size - 32 >= 1500
            and repo not in banned
            and unit not in units
            and z not in hashes
            and z in views
        ):
            tracks[(repo, unit)].setdefault(z, i)
        if max(pref):
            continue
        cnt["no_prefix"] += 1
        if not all(ds):
            continue
        cnt["two_completed"] += 1
        if ds[0]["origin"] == ds[1]["origin"]:
            continue
        cnt["distinct_completed"] += 1
        if (
            repo in banned
            or unit in units
            or z in hashes
            or any(h in hashes for d in ds for h in (d["last"], d["origin"]))
        ):
            continue
        valid = True
        for d, ix in zip(ds, origins, strict=True):
            d["origin_ix"] = ix
            for ind, h in [(ix, d["origin"]), (d["prior_ix"], d["last"])]:
                t = records[order[ind]]
                assert t[3] == h and t[4] == unit
                valid &= t[0].rsplit("-", 1)[0] == repo
            assert ix < d["prior_ix"] < i
        if valid:
            xx = describe(tag, size, z, views, ds)
            rows.append(
                dict(
                    id=fingerprint("crossover-natural", tag, i, z),
                    tag=tag,
                    repo=repo,
                    unit=unit,
                    panel="natural",
                    size=size,
                    ordinal=i,
                    target=z,
                    wait=wait,
                    ds=xx,
                )
            )
    cnt["heldout"] = len(rows)
    controls = []
    for (repo, u), group in tracks.items():
        if len(group) >= 4:
            r = construction(tag, repo, u, [(v, h) for h, v in group.items()], views)
            if r:
                controls.append(r)
    return dict(
        tag=tag, source=rec["private"], counts=dict(cnt), rows=rows, controls=controls
    )


def build_control(spec, views):
    tag, repo = spec["tag"], spec["repo"]
    a, b, h, z = spec["base"]
    ia, ib, ih, iz = spec["ordinals"]
    keys = [a, b]
    indices = [ia, ib]
    fav = int(fingerprint("crossover-favored", repo, a, b), 16) % 2
    assignment = int(fingerprint("crossover-worker", repo, a, b), 16) % 2

    def add(base, src):
        v = splice(views[base], views[src])
        key = token_hash(v["tokens"])
        views[key] = v
        return key

    past = add(h, keys[fav])
    focal = [add(z, keys[i]) for i in (fav, 1 - fav)]
    assert len(set([a, b, past, *focal])) == 5 and ia < ib < ih < iz
    ds = [
        dict(origin=keys[i], last=past, origin_ix=indices[i], prior_ix=ih)
        for i in (assignment, 1 - assignment)
    ]
    rs = []
    for name, q in zip(("stable", "switched"), focal, strict=True):
        assert all(
            views[q]["tokens"][:BLOCK] != views[v]["tokens"][:BLOCK]
            for v in (a, b, past)
        )
        rs.append(
            dict(
                id=fingerprint("crossover", name, tag, repo, q),
                tag=tag,
                repo=repo,
                unit=spec["unit"],
                size=spec["size"],
                panel=name,
                target=q,
                ordinal=iz,
                wait=[0.0, 0.0],
                favored_worker=fav ^ assignment,
                ds=describe(tag, spec["size"], q, views, ds),
            )
        )
    return rs


def run():
    jobs = sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(scan, jobs))
    natural = [r for s in parts for r in s.pop("rows")]
    controls = [r for s in parts for r in s.pop("controls")]
    atomic_json(
        FRAME,
        dict(
            protocol=digest(PROTO),
            sources=digest(SOURCE),
            models=digest(FIT),
            cal=digest(CAL),
            service=digest(FIT_MS),
            gate=digest(GATE),
            segments=parts,
            natural=natural,
            controls=controls,
        ),
    )

    def top(candidates, rank, n):
        winners = {}
        for r in sorted(candidates, key=rank):
            winners.setdefault(r["repo"], r)
        return list(winners.values())[:n]

    nat = top(natural, natural_rank, 8)
    used = {r["repo"] for r in nat}
    ctl = top([r for r in controls if r["repo"] not in used], control_rank, 6)
    selected = nat.copy()
    for tag in sorted({r["tag"] for r in nat + ctl}):
        views = private_rows(STREAM / (tag + ".json.gz"))["views"]
        for x in ctl:
            if x["tag"] == tag:
                selected.extend(build_control(x, views))
        wanted = {
            h
            for r in selected
            if r["tag"] == tag
            for d in r["ds"]
            for h in (r["target"], d["origin"], d["last"])
        }
        for h in wanted:
            assert token_hash(views[h]["tokens"]) == h
        atomic_json(
            SELECTED / (tag + ".json.gz"),
            dict(views={h: views[h] for h in sorted(wanted)}),
        )
    pairs = {}
    for r in selected:
        for d in r["ds"]:
            pairs[d["prior"]] = dict(
                tag=r["tag"],
                origin=d["origin"],
                last=d["last"],
                length=r["size"] - 32,
                prior=d["prior"],
            )
    keep(
        PRIOR,
        dict(
            frame=digest(FRAME),
            cases=selected,
            control_templates=ctl,
            rows=[pairs[k] for k in sorted(pairs)],
            natural_eligible=len(natural),
            natural_families=len({r["repo"] for r in natural}),
            control_units=len(controls),
            control_families=len({r["repo"] for r in controls}),
            counts=dict(sum((Counter(x["counts"]) for x in parts), Counter())),
        ),
    )
    save_packet(
        PAST, PRIOR, read(PRIOR)["rows"], True, stream=SELECTED, publication=OUT
    )
    print(
        "natural arrivals and filters",
        read(PRIOR)["counts"],
        "families",
        read(PRIOR)["natural_families"],
        "control families",
        read(PRIOR)["control_families"],
        "panel",
        dict(Counter(r["panel"] for r in selected)),
        "prior pairs",
        len(pairs),
        flush=True,
    )


if __name__ == "__main__":
    run()
