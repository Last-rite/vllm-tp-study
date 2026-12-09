"""Scale the original neutral closed-loop clock and count visible OpenHands donors."""

from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
from trace_input import groups, requests
from analysis.kv_cache_residency import PrefixCache
from analysis.kv_openhands_replay import Sidecar
from analysis.kv_overnight_screen import fingerprint
from analysis.kv_sibling_opportunities import least_requests
from replay_evidence import HERE, archived, excluded


def make_clock(runs_by_issue, workers, fan):
    ready, rows = [], []
    for issue, runs in runs_by_issue:
        for slot in range(min(fan, len(runs))):
            stream = [
                (record, turn)
                for record, count in runs[slot::fan]
                for turn in range(count)
            ]
            offset = int(fingerprint("openhands-start", issue, slot)[:5], 16) % 37
            heapq.heappush(ready, (offset, len(ready), 0, issue, stream))
    free = [0] * workers
    while ready:
        now, serial, k, issue, stream = heapq.heappop(ready)
        record, turn = stream[k]
        w = least_requests(free, now)
        finish = max(free[w], now) + 140
        free[w] = finish
        rows.append((record, turn, issue, w, now, finish))
        if k + 1 < len(stream):
            think = 20 + int(fingerprint("openhands-think", record, k)[:5], 16) % 61
            heapq.heappush(ready, (finish + think, serial, k + 1, issue, stream))
    return rows


def run_group(job):
    baseline_events = job["clock"]
    runs_by_issue = job["runs"]
    admitted = requests(job)
    result = {}
    for workers, fan in ((2, 2), (4, 2), (8, 2), (2, 4), (4, 4), (8, 4)):
        clock = make_clock(runs_by_issue, workers, fan)
        original_clock = (workers, fan) == (2, 2)
        if original_clock:
            assert clock == [
                tuple(r[k] for k in ("record", "turn", "issue", "w", "t", "done"))
                for r in baseline_events
            ]
        for size in sorted({32768, 65536 // workers}):
            counts = Counter()
            caches = [PrefixCache(size) for _ in range(workers)]
            bank = Sidecar(2048)
            bank.workers = [OrderedDict() for _ in range(workers)]
            bank.slots = size // 2048
            pending = []
            for i, (rec, turn, issue, w, now, finish) in enumerate(clock):
                while pending and pending[0][0] <= now:
                    _, _, dw, ev, ob = heapq.heappop(pending)
                    caches[dw].dense_completion(ev)
                    bank.finish(ob, dw)
                if (rec, turn) not in admitted:
                    continue
                ev, span = admitted[rec, turn]
                p = [16 * c.match(ev) for c in caches]
                candidates = []
                if span:
                    u, ctx, start = span
                    for j in range(workers):
                        item = bank.workers[j].get(u)
                        if item and item[0] != ctx and p[j] <= start:
                            candidates.append(j)
                if issue not in excluded:
                    counts["admitted"] += 1
                    counts["prompt_tokens"] += ev.length
                    counts["prefix_tokens"] += max(p)
                    counts["any_donor"] += bool(candidates)
                    counts["two_or_more_donors"] += len(candidates) >= 2
                    counts[f"writer_{w}_tokens"] += ev.length
                    if candidates:
                        ties = [j for j in range(workers) if p[j] == max(p)]
                        remote = sum(any(v != j for v in candidates) for j in ties)
                        counts["remote_expected"] += remote / len(ties)
                        moves = sum(
                            j not in candidates
                            and p[j] - max(p[v] for v in candidates) < 2048
                            for j in ties
                        )
                        counts["guard_moves_expected"] += moves / len(ties)
                    if original_clock:
                        row = archived.get((rec, turn))
                        assert bool(row) == bool(candidates)
                        if row:
                            assert p == row["prefixes"] and candidates == [
                                j for j, d in enumerate(row["donors"]) if d
                            ]
                            native = row["native"]
                            counts["remote_archived"] += any(
                                v != native for v in candidates
                            )
                            counts["guard_moves_archived"] += (
                                native not in candidates
                                and p[native] - max(p[v] for v in candidates) < 2048
                            )
                # Same completion-visible donor update as the original sidecar. Its inspect()
                # also computes unused two-worker diagnostics. Pass an explicit observation
                # to finish() so those diagnostics do not impose a two-worker assumption.
                ob = None
                if span:
                    u, ctx, start = span
                    item = bank.workers[w].get(u)
                    generation = item[2] if w in candidates else None
                    ob = (u, ctx, generation, i, rec)
                heapq.heappush(pending, (finish, i, w, ev, ob))
            result[(workers, fan, size)] = counts
    return result


def main():
    counts = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for result in pool.map(run_group, groups(), chunksize=2):
            for setting, part in result.items():
                counts[setting].update(part)
    primary = counts[2, 2, 32768]
    assert (
        primary["any_donor"],
        primary["remote_archived"],
        primary["guard_moves_archived"],
    ) == (310, 196, 144)
    assert primary["prefix_tokens"] == 180680832 and primary["two_or_more_donors"] == 32
    rows = []
    for (workers, fan, size), c in sorted(counts.items()):
        assert c["admitted"] == 41148 and c["prompt_tokens"] == 213899113
        rows.append(
            dict(
                replicas=workers,
                streams_per_issue=fan,
                prefix_tokens_per_worker=size,
                interior_tokens_per_worker=size,
                **dict(c),
            )
        )
    (HERE / "replica_sensitivity.json").write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(
            *(
                r[k]
                for k in (
                    "replicas",
                    "streams_per_issue",
                    "prefix_tokens_per_worker",
                    "any_donor",
                    "two_or_more_donors",
                    "remote_expected",
                    "guard_moves_expected",
                )
            )
        )


if __name__ == "__main__":
    main()
