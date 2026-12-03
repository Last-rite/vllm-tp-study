"""Replay matched input mixtures with two worker-local caches and completion-visible observations."""

from collections import Counter
import heapq

import numpy as np

from analysis.kv_cache_residency import BLOCK, Event, Origins, PrefixCache, digest, read
from analysis.kv_overnight_screen import atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import DESIGN, N, OUT, PACKET

RATES = (0, 10, 25, 50, 75, 100)
SEEDS = (10219, 23509, 37991, 48809, 52361, 62507, 74903, 85667)
WIDTHS = (1, 4, 16)
WINDOW_MS = 140.0
PRIMARY = "cache_aware"


class Worker:
    def __init__(self):
        self.free = 0.0
        self.prefix = PrefixCache(32768)
        self.origins = Origins(32768)
        self.generation = {}
        self.previous = {}


class Cluster:
    def __init__(self, reference, record_history=True):
        self.workers = [Worker(), Worker()]
        self.done = []
        self.reference = reference
        self.record_history = record_history

    def publish(self, arrival):
        while self.done and self.done[0][0] <= arrival:
            when, ix, rank, e, observed = self.done[0]
            heapq.heappop(self.done)
            w = self.workers[rank]
            if observed is None:
                w.prefix.dense_completion(e)
                is_new = e.span is not None and e.span not in w.origins.cache
                w.origins.admit(e)
                if is_new:
                    w.generation[e.span] = ix
            else:
                origin, generation, full = observed
                entry = w.origins.cache.get(e.span)
                if entry and entry[0] == origin and w.generation[e.span] == generation:
                    w.origins.verify(e)
                    w.previous[e.span] = (generation, e.prompt, when, ix, full)

    def dispatch(self, e, ix, arr):
        self.publish(arr)
        local = []
        for rank, w in enumerate(self.workers):
            p = w.prefix.match(e) * BLOCK
            orig = w.origins.cache.get(e.span)
            debt = max(0.0, w.free - arr)
            credit = max(
                WINDOW_MS * p / e.length,
                20.0 if orig and p <= e.length - e.size else 0.0,
            )
            key = (
                debt - (credit if self.reference == PRIMARY else 0.0),
                -p,
                -int(bool(orig)),
                int(rank != ix % 2),
            )
            local.append((key, p, orig))
        rank = min(range(2), key=lambda j: local[j][0])
        w = self.workers[rank]
        _, p, orig = local[rank]
        observed = None
        prior = None
        if orig and orig[0] != e.prompt and p < e.length - 32:
            generation = w.generation[e.span]
            old = w.previous.get(e.span)
            full = p <= e.length - e.size
            if full and old and old[0] == generation and old[4] and old[1] != e.prompt:
                assert old[2] <= arr and old[3] < ix
                prior = (orig[0], old[1], old[2], old[3])
            if self.record_history:
                observed = (orig[0], generation, full)
        finish = max(arr, w.free) + WINDOW_MS
        w.free = finish
        heapq.heappush(self.done, (finish, ix, rank, e, observed))
        return dict(
            prefix=p,
            best_prefix=max(x[1] for x in local),
            rank=rank,
            prior=prior,
            resident=bool(orig),
            bootstrap=bool(observed and observed[2] and prior is None),
            origin=orig[0] if orig else None,
        )


def order_and_clock(tracks, width, seed):
    ordered = sorted(
        range(len(tracks)),
        key=lambda i: fingerprint("recurrence-interleave", seed, tracks[i]["unit"]),
    )
    order = []
    for left in range(0, len(ordered), width):
        group = ordered[left : left + width]
        for j in range(max(len(tracks[i]["ids"]) for i in group)):
            order.extend((i, j) for i in group if j < len(tracks[i]["ids"]))
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(size=len(order) - 1)
    times = np.r_[0, np.cumsum(gaps * (100 * (len(order) - 1) / gaps.sum()))]
    assert len(order) == sum(len(t["ids"]) for t in tracks)
    return order, times


def mixture(tracks, seed, rate):
    ids = [h for t in tracks for h in t["ids"][2:]]
    if rate in ("all-fresh", "all-exact"):
        return dict.fromkeys(ids, rate[4:])
    order = sorted(ids, key=lambda h: fingerprint("recurrence-control-kind", seed, h))
    bins = [
        sorted(order[i::2], key=lambda h: fingerprint("recurrence-dose", seed, h))
        for i in (0, 1)
    ]
    base = {h: ("exact", "fresh")[i] for i, hs in enumerate(bins) for h in hs}
    ranked = []
    for j in range(len(bins[0])):
        ranked.extend(hs[j] for hs in bins if j < len(hs))
    n = int(len(ids) * rate / 100 + 0.5)
    for h in ranked[:n]:
        base[h] = "changed"
    return base


def event_table(d):
    out = {}
    for t in d["tracks"]:
        for j, h in enumerate(t["ids"]):
            alternatives = [h] if j < 2 else list(t["targets"][j - 2].values())
            for a in alternatives:
                r = d["events"][a]
                out[a] = Event(
                    t["repo"],
                    "controlled",
                    N,
                    tuple(r["blocks"]),
                    a,
                    r["unit"],
                    r["size"],
                    j >= 2,
                )
    return out


def run(d, events, width, seed, rates, record_history=True):
    tracks = d["tracks"]
    order, ts = order_and_clock(tracks, width, seed)
    clock = fingerprint(ts.round(8).tolist(), order)
    result = []
    for rate in rates:
        assignment = mixture(tracks, seed, rate)
        for reference in (PRIMARY, "shortest_queue"):
            cluster = Cluster(reference, record_history)
            counts = Counter()
            opportunities = []
            repo_counts = {}
            for ix, ((i, j), arr) in enumerate(zip(order, ts, strict=True)):
                t = tracks[i]
                slot = t["ids"][j]
                kind = "setup" if j < 2 else assignment[slot]
                h = slot if j < 2 else t["targets"][j - 2][kind]
                e = events[h]
                v = cluster.dispatch(e, ix, float(arr))
                counts["all"] += 1
                counts[kind] += 1
                counts["all_bootstrap"] += v["bootstrap"]
                if j < 2:
                    continue
                counts["focal"] += 1
                counts["ordinary_hit"] += int(v["prefix"] > 0)
                if kind == "exact":
                    counts["ordinary_4064"] += int(v["prefix"] >= 4064)
                counts["bootstrap"] += v["bootstrap"]
                counts["resident_" + kind] += v["resident"]
                if v["prior"]:
                    o, p, when, prev_ix = v["prior"]
                    assert kind == "changed" and o != p and len({o, p, slot}) == 3
                    opportunities.append(
                        [i, o, p, slot, ix, prev_ix, v["prefix"], v["best_prefix"]]
                    )
                    repo_counts[t["repo"]] = repo_counts.get(t["repo"], 0) + 1
            counts["prior"] = len(opportunities)
            result.append(
                dict(
                    seed=seed,
                    width=width,
                    rate=rate,
                    reference=reference,
                    clock=clock,
                    counts=dict(counts),
                    opportunities=opportunities,
                    per_repo=repo_counts,
                )
            )
    return result


def replay():
    design = read(DESIGN)
    assert digest(PACKET) == design["packet"]
    d = private_rows(PACKET)
    events = event_table(d)
    rates = (*RATES, "all-fresh", "all-exact")
    cold = run(d, events, 4, SEEDS[0], [100], record_history=False)
    assert all(
        r["counts"]["prior"] == 0 and r["counts"]["all_bootstrap"] == 0 for r in cold
    )
    atomic_json(OUT / "cold-history.json", cold)
    for width in WIDTHS:
        for seed in SEEDS:
            res = run(d, events, width, seed, rates)
            assert len({r["clock"] for r in res}) == 1
            for r in res:
                m = mixture(d["tracks"], seed, r["rate"])
                assert sum(v == "changed" for v in m.values()) == r["counts"].get(
                    "changed", 0
                )
                assert r["counts"]["all"] == design["setup"] + design["focal"]
                if r["rate"] in (0, "all-exact", "all-fresh"):
                    assert r["counts"]["prior"] == 0
            atomic_json(
                OUT / "paths" / f"{width}-{seed}.json.gz",
                dict(design=digest(DESIGN), cells=res),
            )
        print("finished width", width, flush=True)


if __name__ == "__main__":
    replay()
