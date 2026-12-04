"""Event-time prefix and tool-interior accounting on append-only and cropped agent loops."""

from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
import heapq
import numpy as np
from analysis.kv_cache_residency import BLOCK, Event, PrefixCache, digest, read
from analysis.kv_openhands_inputs import load, OUT, SOURCE
from analysis.kv_overnight_screen import atomic_json, fingerprint

NROWS = (1024, 2048, 3072)
SPECS = [(n, pos) for n in NROWS for pos in ("first", "last")]
PATHS = ((1, 1), (1, 4), (4, 1), (4, 2))


def key(b):
    return blake2b(b, digest_size=16).digest()


@dataclass
class Turn:
    e: Event
    completion: Event
    units: tuple
    scaffold: int
    predecessor: int


def blocks(data, index):
    out = []
    parent = 0
    for i in range(0, len(data) - BLOCK * 4 + 1, BLOCK * 4):
        k = (parent, data[i : i + BLOCK * 4])
        if k not in index:
            index[k] = len(index) + 1
        parent = index[k]
        out.append(parent)
    return tuple(out)


def make_turns(issue, m, ids, layout, index, *, specs=SPECS):
    blob = ids.tobytes()
    full = blocks(blob, index) if layout == "append" else None
    turns = []
    prev_stop = 0
    for j, (end, done, lo, hi) in enumerate(m["turns"]):
        a = 0 if layout == "append" else max(0, end - 4096)
        blk = full if layout == "append" else blocks(blob[4 * a : 4 * done], index)

        def event(stop):
            return Event(
                issue,
                "recorded",
                stop - a,
                blk[: (stop - a) // BLOCK],
                (m["id"], j),
                None,
                0,
                True,
            )

        units = []
        for n, pos in specs:
            start = lo if pos == "first" else hi - 32 - n
            if lo < 0 or hi - lo < n + 32 or start < a or start + n > end - 32:
                units.append(None)
                continue
            u = (issue, key(blob[4 * start : 4 * (start + n)]))
            # Identical content under an identical preceding prompt is one donor state.
            ctx = key(blob[4 * a : 4 * start])
            units.append((u, ctx, start - a))
        turns.append(
            Turn(
                event(end),
                event(done),
                tuple(units),
                max(0, m["system"] - a),
                prev_stop if a == 0 and j else 0,
            )
        )
        prev_stop = done
    return turns


class Sidecar:
    def __init__(self, n):
        self.n = n
        self.slots = 32768 // n
        self.workers = [OrderedDict(), OrderedDict()]
        self.seen = defaultdict(dict)
        self.count = Counter()
        self.dual_issues = set()
        self.any_issues = set()

    def inspect(self, span, pre, rank, idx, run):
        if span is None:
            return None
        u, ctx, start = span
        c = self.count
        c["candidate"] += 1
        seen = self.seen.get(u, {})
        if seen:
            c["prior_text"] += 1
            if any(h != ctx for h in seen):
                c["prior_distinct_context"] += 1
            if any(h != ctx and any(r != run for r in rs) for h, rs in seen.items()):
                c["prior_other_rollout_context"] += 1
        c["prefix_uncovered"] += max(pre) <= start
        c["prefix_partial"] += start < max(pre) < start + self.n
        c["prefix_covers"] += max(pre) >= start + self.n
        viable = []
        for w in self.workers:
            ent = w.get(u)
            viable.append(
                ent[0]
                if ent and ent[1] is not None and len({ctx, ent[0], ent[1]}) == 3
                else None
            )
        if max(pre) <= start:
            if any(viable):
                c["ready"] += 1
                self.any_issues.add(u[0])
            if all(viable) and viable[0] != viable[1]:
                c["dual"] += 1
                self.dual_issues.add(u[0])
        entry = self.workers[rank].get(u)
        can_verify = entry and entry[0] != ctx and pre[rank] <= start
        if can_verify:
            c["new_observation"] += 1
            c["bootstrap"] += entry[1] is None
        return (u, ctx, entry[2] if can_verify else None, idx, run)

    def finish(self, ob, rank):
        if ob is None:
            return
        u, ctx, gen, idx, run = ob
        self.seen[u].setdefault(ctx, set()).add(run)
        bank = self.workers[rank]
        if gen is not None:
            if u in bank and bank[u][2] == gen:
                bank[u][1] = ctx
                bank[u][3] = idx
                bank.move_to_end(u)
        elif u not in bank:
            bank[u] = [ctx, None, idx, None]
            if len(bank) > self.slots:
                bank.popitem(last=False)
        else:
            bank.move_to_end(u)


def simulate(group, fan, ignore_prefix=False, observe=None, *, specs=SPECS, placement=None):
    ready = []
    done = []
    serial = 0
    for issue, runs in group:
        for slot in range(min(fan, len(runs))):
            stream = [(run, t) for run, turns in runs[slot::fan] for t in turns]
            if stream:
                offset = int(fingerprint("openhands-start", issue, slot)[:5], 16) % 37
                heapq.heappush(ready, (offset, serial, 0, stream))
                serial += 1
    free = [0, 0]
    cache = [PrefixCache(32768), PrefixCache(32768)]
    arms = [Sidecar(n) for n, pos in specs]
    counts = Counter()
    fractions = []
    ix = 0
    while ready:
        now, order, k, stream = heapq.heappop(ready)
        while done and done[0][0] <= now:
            _, _, rank, t, obs = heapq.heappop(done)
            cache[rank].dense_completion(t.completion)
            for arm, ob in zip(arms, obs):
                arm.finish(ob, rank)
        run, t = stream[k]
        e = t.e
        pre = [BLOCK * c.match(e) for c in cache]
        if placement is None:
            rank = min(
                range(2),
                key=lambda w: (
                    max(0, free[w] - now) - 140 * pre[w] / e.length,
                    -pre[w],
                    w != ix % 2,
                ),
            )
        else:
            rank = placement(free, now)
        p = pre[rank]
        counts.update(
            arrivals=1,
            prompt_tokens=e.length,
            prefix_tokens=p,
            any_prefix=int(p > 0),
            beyond_scaffold=max(0, p - t.scaffold),
            at_least_half=int(2 * p >= e.length),
            within_4k=int(e.length <= 4096),
            over_32k=int(e.length > 32768),
            full_previous_completion=int(
                t.predecessor > 0 and p >= t.predecessor // BLOCK * BLOCK
            ),
        )
        fractions.append(p / e.length)
        if observe is not None:
            observe(run, t, pre, rank, free, now, arms, ix)
        obs = [
            a.inspect(s, [0, 0] if ignore_prefix else pre, rank, ix, run)
            for a, s in zip(arms, t.units)
        ]
        finish = max(free[rank], now) + 140
        free[rank] = finish
        heapq.heappush(done, (finish, ix, rank, t, obs))
        if k + 1 < len(stream):
            think = 20 + int(fingerprint("openhands-think", run, k)[:5], 16) % 61
            heapq.heappush(ready, (finish + think, order, k + 1, stream))
        ix += 1
    return counts, fractions, [(a.count, a.any_issues, a.dual_issues) for a in arms]


def chunk(job):
    group, layout = job
    index = {}
    g = [
        (
            issue,
            [
                (m["record"], make_turns(issue, m, ids, layout, index))
                for m, ids in load(issue)
            ],
        )
        for issue in group
    ]
    rows = []
    for width, fan in PATHS:
        for sub in [g] if width == 4 else [[elem] for elem in g]:
            for off in (False, True) if (width, fan) == (4, 2) else (False,):
                rows.append((width, fan, off, *simulate(sub, fan, off)))
    return rows


def replay():
    src = read(SOURCE)
    situations = []
    for layout in ("append", "tail4k"):
        agg = {}
        tasks = src["issues"]
        jobs = [(tasks[i : i + 4], layout) for i in range(0, len(tasks), 4)]
        with ProcessPoolExecutor(max_workers=3) as pool:
            for group in pool.map(chunk, jobs):
                for width, fan, off, counts, fracs, spec in group:
                    a = agg.setdefault(
                        (width, fan, off),
                        (Counter(), [], [(Counter(), set(), set()) for s in SPECS]),
                    )
                    a[0].update(counts)
                    a[1].extend(fracs)
                    for recv, (c, p, d) in zip(a[2], spec):
                        recv[0].update(c)
                        recv[1].update(p)
                        recv[2].update(d)
        for (width, fan, off), (c, fracs, spec) in agg.items():
            assert c["arrivals"] == src["selected_calls"]
            situations.append(
                dict(
                    layout=layout,
                    issues_in_flight=width,
                    attempt_slots_per_issue=fan,
                    ignore_ordinary_for_sidecar=off,
                    counts=dict(c),
                    median_prefix_fraction=float(np.median(fracs)),
                    candidates={
                        f"{n}-{pos}": dict(
                            counts=dict(ct),
                            ready_issue_count=len(p),
                            dual_issue_count=len(d),
                        )
                        for (n, pos), (ct, p, d) in zip(SPECS, spec)
                    },
                )
            )
        print("finished", layout, flush=True)
    atomic_json(OUT / "replay.json", dict(source=digest(SOURCE), rows=situations))


if __name__ == "__main__":
    replay()
